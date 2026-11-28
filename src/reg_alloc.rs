//! Scoped/named virtual register allocator (`--alloc-regs`) and helper-scope register collision checker
//! (`scoped-reg-collision`).

use std::collections::{BTreeMap, BTreeSet};

use crate::cfg::{compute_cfg_liveness, is_ptx_special_reg, strip_vec_lane};
use crate::ir::{parse_ptx_int, FastHashMap, KernelIr};
use crate::parser::ParseError;
use crate::report::json_escape;
use crate::rules::{ArchContext, Finding, Rule, Severity};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RegClass {
  Pred,
  B16,
  F16,
  Int32,
  F32,
  Int64,
  F64,
  B128,
}

impl RegClass {
  fn from_ptx_type(ty: &str) -> Option<Self> {
    match ty {
      ".pred" => Some(Self::Pred),
      ".b8" | ".u8" | ".s8" | ".b16" | ".u16" | ".s16" | ".bf16" => Some(Self::B16),
      ".f16" => Some(Self::F16),
      ".b32" | ".u32" | ".s32" | ".f16x2" | ".bf16x2" | ".u16x2" | ".s16x2" => Some(Self::Int32),
      ".f32" => Some(Self::F32),
      ".b64" | ".u64" | ".s64" => Some(Self::Int64),
      ".f64" => Some(Self::F64),
      ".b128" => Some(Self::B128),
      _ => None,
    }
  }

  fn ptx_decl_type(self) -> &'static str {
    match self {
      Self::Pred => ".pred",
      Self::B16 => ".b16",
      Self::F16 => ".f16",
      Self::Int32 => ".b32",
      Self::F32 => ".f32",
      Self::Int64 => ".b64",
      Self::F64 => ".f64",
      Self::B128 => ".b128",
    }
  }

  fn base_prefix(self) -> &'static str {
    match self {
      Self::Pred => "p",
      Self::B16 => "h",
      Self::F16 => "fh",
      Self::Int32 => "r",
      Self::F32 => "f",
      Self::Int64 => "rd",
      Self::F64 => "fd",
      Self::B128 => "rq",
    }
  }

  fn slots_32b(self) -> u32 {
    match self {
      Self::Pred => 0,
      Self::B16 | Self::F16 | Self::Int32 | Self::F32 => 1,
      Self::Int64 | Self::F64 => 2,
      Self::B128 => 4,
    }
  }
}

#[derive(Debug, Clone)]
pub struct RegMapping {
  pub orig_name: String,
  pub scope_id: usize,
  pub allocated_name: String,
  pub reg_class: String,
}

#[derive(Debug, Clone)]
pub struct KernelAllocSummary {
  pub kernel: String,
  pub before_vregs: u32,
  pub after_vregs: u32,
  pub saved_vregs: u32,
  pub mappings: Vec<RegMapping>,
}

#[derive(Debug, Clone)]
pub struct RegAllocReport {
  pub output_ptx: String,
  pub kernels: Vec<KernelAllocSummary>,
}

impl RegAllocReport {
  pub fn to_json(&self) -> String {
    let mut s = String::from("{");
    s.push_str(&format!("\"output_ptx\":{},\"kernels\":[", json_escape(&self.output_ptx)));
    for (i, k) in self.kernels.iter().enumerate() {
      if i > 0 {
        s.push(',');
      }
      s.push_str(&format!(
        "{{\"kernel\":{},\"before_vregs\":{},\"after_vregs\":{},\"saved_vregs\":{},\"mappings\":[",
        json_escape(&k.kernel),
        k.before_vregs,
        k.after_vregs,
        k.saved_vregs
      ));
      for (j, m) in k.mappings.iter().enumerate() {
        if j > 0 {
          s.push(',');
        }
        s.push_str(&format!(
          "{{\"orig_name\":{},\"scope_id\":{},\"allocated_name\":{},\"reg_class\":{}}}",
          json_escape(&m.orig_name),
          m.scope_id,
          json_escape(&m.allocated_name),
          json_escape(&m.reg_class)
        ));
      }
      s.push_str("]}");
    }
    s.push_str("]}");
    s
  }
}

#[derive(Debug)]
struct ScannedRegDecl {
  span_start: usize,
  span_end: usize,
  scope_id: usize,
  /// `Some(class)` for allocatable `.reg` declarations; `None` for kept `.reg` (vector/unsupported)
  /// or non-register symbol declarations (`.shared`/`.local`/`.param`/`.const`/`.global`) that shadow outer regs.
  class: Option<RegClass>,
  exact_names: Vec<String>,
  param_decls: Vec<(String, u32)>,
}

#[derive(Debug)]
struct ScannedRegRef {
  start: usize,
  end: usize,
  scope_id: usize,
  raw: String,
}

#[derive(Debug)]
struct ScannedKernel {
  body_open_after: usize,
  scope_parents: Vec<Option<usize>>,
  decls: Vec<ScannedRegDecl>,
  kept_names: BTreeSet<String>,
  header_reg_params: Vec<(String, u32)>,
  kept_vregs: u32,
  refs: Vec<ScannedRegRef>,
}

fn is_ident_start(b: u8) -> bool {
  b.is_ascii_alphabetic() || matches!(b, b'_' | b'.' | b'$' | b'%')
}

fn is_ident_cont(b: u8) -> bool {
  b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'$' | b'%')
}

#[derive(Debug, Clone, Copy)]
enum SpanTok<'a> {
  Ident(&'a str, usize, usize, usize),
  Number(&'a str, usize),
  Punct(u8, usize, usize),
}

impl<'a> SpanTok<'a> {
  fn line(self) -> usize {
    match self {
      Self::Ident(_, _, _, l) | Self::Number(_, l) | Self::Punct(_, _, l) => l,
    }
  }
}

fn scan_span_tokens(src: &str) -> Vec<SpanTok<'_>> {
  let bytes = src.as_bytes();
  let len = bytes.len();
  let mut i = 0usize;
  let mut line = 1usize;
  let mut out = Vec::with_capacity(len / 5);
  while i < len {
    let b = bytes[i];
    if b == b'\n' {
      line += 1;
      i += 1;
      continue;
    }
    if b.is_ascii_whitespace() {
      i += 1;
      continue;
    }
    if b == b'#' {
      i += 1;
      while i < len && bytes[i] != b'\n' {
        i += 1;
      }
      continue;
    }
    if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
      i += 2;
      while i < len && bytes[i] != b'\n' {
        i += 1;
      }
      continue;
    }
    if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
      i += 2;
      while i + 1 < len && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
        if bytes[i] == b'\n' {
          line += 1;
        }
        i += 1;
      }
      i = (i + 2).min(len);
      continue;
    }
    if b == b'"' {
      i += 1;
      while i < len {
        if bytes[i] == b'\\' && i + 1 < len {
          if bytes[i + 1] == b'\n' {
            line += 1;
          }
          i += 2;
        } else if bytes[i] == b'"' {
          i += 1;
          break;
        } else {
          if bytes[i] == b'\n' {
            line += 1;
          }
          i += 1;
        }
      }
      continue;
    }
    if b.is_ascii_digit() {
      let start = i;
      i += 1;
      while i < len && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'.' | b'_')) {
        i += 1;
      }
      out.push(SpanTok::Number(&src[start..i], line));
      continue;
    }
    if is_ident_start(b) {
      let start = i;
      i += 1;
      while i < len {
        if is_ident_cont(bytes[i]) {
          i += 1;
        } else if bytes[i] == b':' && i + 1 < len && bytes[i + 1] == b':' {
          i += 2;
        } else {
          break;
        }
      }
      out.push(SpanTok::Ident(&src[start..i], start, i, line));
      continue;
    }
    out.push(SpanTok::Punct(b, i + 1, line));
    i += 1;
  }
  out
}

/// Scan all kernel bodies (`.entry` / `.func` with `{ ... }`) in source order matching `parse_ptx`.
fn scan_kernels(src: &str) -> Vec<ScannedKernel> {
  let toks = scan_span_tokens(src);
  let mut kernels = Vec::new();
  let mut i = 0usize;
  let n = toks.len();

  while i < n {
    let is_entry_or_func = matches!(toks[i], SpanTok::Ident(".entry" | ".func", _, _, _));
    if !is_entry_or_func {
      i += 1;
      continue;
    }
    i += 1;
    let mut paren_depth = 0usize;
    let mut header_reg_params: Vec<(String, u32)> = Vec::new();
    while i < n {
      match toks[i] {
        SpanTok::Punct(b'(', _, _) => {
          paren_depth += 1;
          i += 1;
        }
        SpanTok::Punct(b')', _, _) => {
          paren_depth = paren_depth.saturating_sub(1);
          i += 1;
        }
        SpanTok::Ident(s, _, _, _) if paren_depth > 0 && (s == ".reg" || s.starts_with(".reg.")) => {
          let mut class: Option<RegClass> = None;
          let mut vec_mult = 1u32;
          if let Some(rest) = s.strip_prefix(".reg.") {
            for part in rest.split('.') {
              if matches!(part, "v2" | "v4" | "v8") {
                vec_mult = part[1..].parse().unwrap_or(1);
              } else if let Some(c) = RegClass::from_ptx_type(&format!(".{part}")) {
                class = Some(c);
              }
            }
          }
          i += 1;
          while i < n && !matches!(toks[i], SpanTok::Punct(b',' | b')', _, _)) {
            if let SpanTok::Ident(t, _, _, _) = toks[i] {
              if t.starts_with('.') {
                for part in t.trim_start_matches('.').split('.') {
                  if matches!(part, "v2" | "v4" | "v8") {
                    vec_mult = part[1..].parse().unwrap_or(1);
                  } else if let Some(c) = RegClass::from_ptx_type(&format!(".{part}")) {
                    class = Some(c);
                  }
                }
              } else {
                let slots = class.map_or(1, RegClass::slots_32b).saturating_mul(vec_mult);
                header_reg_params.push((t.to_string(), slots));
              }
            }
            i += 1;
          }
        }
        SpanTok::Punct(b';', _, _) if paren_depth == 0 => {
          i += 1;
          break;
        }
        SpanTok::Punct(b'{', end, _) if paren_depth == 0 => {
          let body_open_after = end;
          i += 1;
          let mut scope_parents: Vec<Option<usize>> = vec![None];
          let mut scope_stack: Vec<(usize, bool)> = vec![(0, true)];
          let mut decls = Vec::new();
          let mut kept_names: BTreeSet<String> = BTreeSet::new();
          let mut kept_vregs = 0u32;
          let mut refs = Vec::new();
          let mut brace_depth = 1usize;
          let mut at_stmt_start = true;
          let mut cur_opcode: Option<&str> = None;
          let mut seen_comma_in_stmt = false;

          while i < n && brace_depth > 0 {
            let cur_scope = scope_stack.last().map_or(0, |&(sc, _)| sc);
            match toks[i] {
              SpanTok::Punct(b'{', _, _) => {
                brace_depth += 1;
                if at_stmt_start {
                  let new_scope = scope_parents.len();
                  scope_parents.push(Some(cur_scope));
                  scope_stack.push((new_scope, true));
                } else {
                  scope_stack.push((cur_scope, false));
                }
                i += 1;
              }
              SpanTok::Punct(b'}', _, _) => {
                brace_depth -= 1;
                let was_scope_brace = scope_stack.pop().is_some_and(|(_, is_sc)| is_sc);
                if was_scope_brace {
                  at_stmt_start = true;
                  cur_opcode = None;
                  seen_comma_in_stmt = false;
                }
                i += 1;
              }
              SpanTok::Punct(b';' | b':', _, _) => {
                at_stmt_start = true;
                cur_opcode = None;
                seen_comma_in_stmt = false;
                i += 1;
              }
              SpanTok::Punct(b',', _, _) => {
                seen_comma_in_stmt = true;
                at_stmt_start = false;
                i += 1;
              }
              // Line-oriented debug directives have no trailing `;` and preserve `at_stmt_start`.
              SpanTok::Ident(".loc" | ".file", _, _, dir_line) if at_stmt_start => {
                while i < n && toks[i].line() == dir_line {
                  i += 1;
                }
              }
              // Non-register directives whose parens may contain `.reg` (e.g. `.callprototype`).
              SpanTok::Ident(
                ".callprototype" | ".calltargets" | ".branchtargets" | ".pragma",
                _,
                _,
                _,
              ) if at_stmt_start => {
                i += 1;
                while i < n {
                  let done = matches!(toks[i], SpanTok::Punct(b';', _, _));
                  i += 1;
                  if done {
                    break;
                  }
                }
                at_stmt_start = true;
                cur_opcode = None;
                seen_comma_in_stmt = false;
              }
              // Memory/param declarations inside the kernel body: skip rewriting and record names as non-reg shadows.
              SpanTok::Ident(s, _, _, _)
                if at_stmt_start
                  && matches!(
                    s.strip_prefix('.').and_then(|r| r.split('.').next()),
                    Some("shared" | "local" | "param" | "const" | "global" | "extern" | "visible")
                  ) =>
              {
                i += 1;
                let mut shadow_names = Vec::new();
                let mut bracket_depth = 0usize;
                let mut saw_eq = false;
                while i < n {
                  match toks[i] {
                    SpanTok::Punct(b';', _, _) => {
                      i += 1;
                      break;
                    }
                    SpanTok::Punct(b'[', _, _) => {
                      bracket_depth += 1;
                      i += 1;
                    }
                    SpanTok::Punct(b']', _, _) => {
                      bracket_depth = bracket_depth.saturating_sub(1);
                      i += 1;
                    }
                    SpanTok::Punct(b'=', _, _) => {
                      saw_eq = true;
                      i += 1;
                    }
                    SpanTok::Punct(b',', _, _) if bracket_depth == 0 => {
                      saw_eq = false;
                      i += 1;
                    }
                    SpanTok::Ident(t, _, _, _) if bracket_depth == 0 && !saw_eq && !t.starts_with('.') => {
                      shadow_names.push(t.to_string());
                      i += 1;
                    }
                    _ => i += 1,
                  }
                }
                if !shadow_names.is_empty() {
                  for name in &shadow_names {
                    kept_names.insert(name.clone());
                  }
                  decls.push(ScannedRegDecl {
                    span_start: 0,
                    span_end: 0,
                    scope_id: cur_scope,
                    class: None,
                    exact_names: shadow_names,
                    param_decls: Vec::new(),
                  });
                }
                at_stmt_start = true;
                cur_opcode = None;
                seen_comma_in_stmt = false;
              }
              SpanTok::Ident(s, reg_start, _, _)
                if at_stmt_start && (s == ".reg" || s.starts_with(".reg.")) =>
              {
                let mut class: Option<RegClass> = None;
                let mut vec_mult = 1u32;
                let mut unsupported = false;
                if let Some(rest) = s.strip_prefix(".reg.") {
                  for part in rest.split('.') {
                    let dotted = format!(".{part}");
                    if matches!(part, "v2" | "v4" | "v8") {
                      vec_mult = part[1..].parse().unwrap_or(1);
                      unsupported = true;
                    } else if let Some(c) = RegClass::from_ptx_type(&dotted) {
                      class = Some(c);
                    }
                  }
                }
                i += 1;
                let mut exact_names = Vec::new();
                let mut param_decls = Vec::new();
                let mut span_end = reg_start;
                while i < n {
                  match toks[i] {
                    SpanTok::Punct(b';', end, _) => {
                      span_end = end;
                      i += 1;
                      break;
                    }
                    SpanTok::Ident(t, _, _, _) if t.starts_with('.') => {
                      for part in t.trim_start_matches('.').split('.') {
                        let dotted = format!(".{part}");
                        if matches!(part, "v2" | "v4" | "v8") {
                          vec_mult = part[1..].parse().unwrap_or(1);
                          unsupported = true;
                        } else if let Some(c) = RegClass::from_ptx_type(&dotted) {
                          class = Some(c);
                        }
                      }
                      i += 1;
                    }
                    SpanTok::Ident(t, _, _, _) => {
                      if i + 3 < n
                        && matches!(toks[i + 1], SpanTok::Punct(b'<', _, _))
                        && matches!(toks[i + 3], SpanTok::Punct(b'>', _, _))
                      {
                        if let SpanTok::Number(num_s, _) = toks[i + 2] {
                          if let Some(cnt) = parse_ptx_int(num_s).and_then(|v| u32::try_from(v).ok()) {
                            param_decls.push((t.to_string(), cnt));
                            i += 4;
                            continue;
                          }
                        }
                      }
                      exact_names.push(t.to_string());
                      i += 1;
                    }
                    _ => i += 1,
                  }
                }
                at_stmt_start = true;
                cur_opcode = None;
                seen_comma_in_stmt = false;
                let has_any = !exact_names.is_empty() || !param_decls.is_empty();
                if let Some(c) = class.filter(|_| !unsupported && has_any) {
                  decls.push(ScannedRegDecl {
                    span_start: reg_start,
                    span_end,
                    scope_id: cur_scope,
                    class: Some(c),
                    exact_names,
                    param_decls,
                  });
                } else if has_any {
                  let slots = class.map_or(1, RegClass::slots_32b).saturating_mul(vec_mult);
                  for name in &exact_names {
                    kept_vregs = kept_vregs.saturating_add(slots);
                    kept_names.insert(name.clone());
                  }
                  for (pfx, cnt) in &param_decls {
                    kept_vregs = kept_vregs.saturating_add(cnt.saturating_mul(slots));
                    kept_names.insert(pfx.clone());
                  }
                  decls.push(ScannedRegDecl {
                    span_start: reg_start,
                    span_end,
                    scope_id: cur_scope,
                    class: None,
                    exact_names,
                    param_decls,
                  });
                }
              }
              SpanTok::Ident(s, start, end, _) => {
                // Skip labels (`L_foo:`), dotted directives, opcodes, and branch targets.
                let is_label = i + 1 < n && matches!(toks[i + 1], SpanTok::Punct(b':', _, _));
                let is_pred_tok = i > 0
                  && (matches!(toks[i - 1], SpanTok::Punct(b'@', _, _))
                    || (i >= 2
                      && matches!(toks[i - 1], SpanTok::Punct(b'!', _, _))
                      && matches!(toks[i - 2], SpanTok::Punct(b'@', _, _))));
                if !is_label && !s.starts_with('.') {
                  if !is_pred_tok && cur_opcode.is_none() {
                    cur_opcode = Some(s.split('.').next().unwrap_or(s));
                  } else {
                    let is_bra_target = matches!(cur_opcode, Some("bra"))
                      || (matches!(cur_opcode, Some("brx")) && seen_comma_in_stmt);
                    if !is_bra_target {
                      refs.push(ScannedRegRef { start, end, scope_id: cur_scope, raw: s.to_string() });
                    }
                  }
                }
                at_stmt_start = false;
                i += 1;
              }
              _ => {
                at_stmt_start = false;
                i += 1;
              }
            }
          }
          kernels.push(ScannedKernel {
            body_open_after,
            scope_parents,
            decls,
            kept_names,
            header_reg_params,
            kept_vregs,
            refs,
          });
          break;
        }
        _ => i += 1,
      }
    }
  }
  kernels
}

struct ScannedDeclIndex<'a> {
  exact: crate::ir::FastHashMap<(usize, &'a str), Option<RegClass>>,
  param: crate::ir::FastHashMap<(usize, &'a str), (u32, Option<RegClass>)>,
}

impl<'a> ScannedDeclIndex<'a> {
  fn build(decls: &'a [ScannedRegDecl]) -> Self {
    let mut exact = crate::ir::FastHashMap::default();
    let mut param = crate::ir::FastHashMap::default();
    for d in decls {
      for n in &d.exact_names {
        exact.entry((d.scope_id, n.as_str())).or_insert(d.class);
      }
      for (p, cnt) in &d.param_decls {
        param.entry((d.scope_id, p.as_str())).or_insert((*cnt, d.class));
      }
    }
    Self { exact, param }
  }

  fn resolve(&self, scope_parents: &[Option<usize>], mut scope_id: usize, canon: &str) -> Option<(usize, RegClass)> {
    let first_digit = canon.bytes().rposition(|b| !b.is_ascii_digit()).map_or(canon.len(), |i| i + 1);
    loop {
      if let Some(&cls) = self.exact.get(&(scope_id, canon)) {
        return cls.map(|c| (scope_id, c));
      }
      if first_digit < canon.len() {
        for cut in first_digit..canon.len() {
          let suffix = &canon[cut..];
          if suffix.len() > 1 && suffix.as_bytes()[0] == b'0' {
            continue;
          }
          if let Ok(idx) = suffix.parse::<u32>() {
            let prefix = &canon[..cut];
            if let Some(&(cnt, cls)) = self.param.get(&(scope_id, prefix)) {
              if idx < cnt {
                return cls.map(|c| (scope_id, c));
              }
            }
          }
        }
      }
      match scope_parents.get(scope_id).copied().flatten() {
        Some(parent) => scope_id = parent,
        None => return None,
      }
    }
  }
}

fn pick_safe_prefix(cls: RegClass, reserved: &BTreeSet<String>) -> String {
  let mut underscores = 1usize;
  loop {
    let pfx = format!("%{}{}", "_".repeat(underscores), cls.base_prefix());
    let collides = reserved.iter().any(|r| {
      r == &pfx
        || r
          .strip_prefix(&pfx)
          .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
    });
    if !collides {
      return pfx;
    }
    underscores += 1;
  }
}

/// Graph-color named/scoped virtual registers per PTX type class and rewrite into compact pools.
pub fn allocate_registers(src: &str) -> Result<RegAllocReport, ParseError> {
  let module = crate::parser::parse_ptx_no_liveness(src)?;
  let scanned = scan_kernels(src);
  if scanned.len() != module.kernels.len() {
    return Err(ParseError {
      line: 0,
      message: format!(
        "register allocator scanner/parser mismatch ({} vs {} kernels)",
        scanned.len(),
        module.kernels.len()
      ),
    });
  }

  let mut edits: Vec<(usize, usize, String)> = Vec::new();
  let mut summaries: Vec<KernelAllocSummary> = Vec::with_capacity(module.kernels.len());

  for (kernel, sk) in module.kernels.iter().zip(scanned.iter()) {
    let before_vregs = kernel.regs.virtual_32bit_slots();
    if sk.decls.is_empty() || kernel.instructions.is_empty() {
      summaries.push(KernelAllocSummary {
        kernel: kernel.name.to_string(),
        before_vregs,
        after_vregs: before_vregs,
        saved_vregs: 0,
        mappings: Vec::new(),
      });
      continue;
    }

    let liv = compute_cfg_liveness(
      &kernel.instructions,
      &kernel.inst_scopes,
      &kernel.blocks,
      &kernel.rpo,
      &kernel.scoped_regs,
      &kernel.entry_defined_regs,
      true,
    );
    let entry_set: BTreeSet<&str> = kernel.entry_defined_regs.iter().copied().collect();

    let decl_idx = ScannedDeclIndex::build(&sk.decls);
    // Map each liveness reg id -> `(decl_scope, name, RegClass)` for registers declared in body `.reg`.
    let mut id_meta: Vec<Option<(usize, String, RegClass)>> = vec![None; liv.num_regs];
    for (id, &(sc, name)) in liv.id_names.iter().enumerate() {
      if sc == 0 && entry_set.contains(name) {
        continue;
      }
      if let Some((dsc, cls)) = decl_idx.resolve(&sk.scope_parents, sc, name) {
        if dsc == 0 && entry_set.contains(name) {
          continue;
        }
        id_meta[id] = Some((dsc, name.to_string(), cls));
      }
    }

    // Build per-class interference adjacency via O(N * L) def-vs-live edges (plus entry/live-in cliques).
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); liv.num_regs];
    let add_edges_from = |d: usize, bits: &[u64], adj: &mut [Vec<usize>]| {
      let Some((_, _, cls_d)) = id_meta[d] else {
        return;
      };
      for (w, &word) in bits.iter().enumerate() {
        let mut x = word;
        while x != 0 {
          let tz = x.trailing_zeros() as usize;
          let other = w * 64 + tz;
          if other != d && id_meta[other].as_ref().is_some_and(|m| m.2 == cls_d) {
            adj[d].push(other);
            adj[other].push(d);
          }
          x &= x - 1;
        }
      }
    };

    // Any two registers simultaneously live at kernel entry interfere (covers uninitialized reads).
    if liv.num_regs > 0 {
      if let Some(&entry_bid) = kernel.rpo.first() {
        let erow = entry_bid * liv.words;
        let entry_bits = &liv.live_in[erow..erow + liv.words];
        for (w, &word) in entry_bits.iter().enumerate() {
          let mut x = word;
          while x != 0 {
            let id = w * 64 + x.trailing_zeros() as usize;
            if let Some((_, _, cls_d)) = id_meta[id] {
              let mut rem = x & (x - 1);
              while rem != 0 {
                let other = w * 64 + rem.trailing_zeros() as usize;
                if id_meta[other].as_ref().is_some_and(|m| m.2 == cls_d) {
                  adj[id].push(other);
                  adj[other].push(id);
                }
                rem &= rem - 1;
              }
              for (w2, &word2) in entry_bits.iter().enumerate().skip(w + 1) {
                let mut y = word2;
                while y != 0 {
                  let other = w2 * 64 + y.trailing_zeros() as usize;
                  if id_meta[other].as_ref().is_some_and(|m| m.2 == cls_d) {
                    adj[id].push(other);
                    adj[other].push(id);
                  }
                  y &= y - 1;
                }
              }
            }
            x &= x - 1;
          }
        }
      }

      let mut cur = vec![0u64; liv.words];
      let mut newly_added: Vec<usize> = Vec::new();
      for (bid, b) in kernel.blocks.iter().enumerate() {
        let row = bid * liv.words;
        cur.copy_from_slice(&liv.live_out[row..row + liv.words]);
        for idx in b.inst_range.clone().rev() {
          let dr = liv.def_offs[idx] as usize..liv.def_offs[idx + 1] as usize;
          newly_added.clear();
          for &packed in &liv.def_data[dr.clone()] {
            let d = (packed >> 1) as usize;
            let (w, bit) = (d / 64, 1u64 << (d % 64));
            if (cur[w] & bit) == 0 {
              cur[w] |= bit;
              newly_added.push(d);
            }
          }
          for &packed in &liv.def_data[dr.clone()] {
            add_edges_from((packed >> 1) as usize, &cur, &mut adj);
          }
          for &packed in &liv.def_data[dr] {
            if (packed & 1) != 0 {
              let d = (packed >> 1) as usize;
              cur[d / 64] &= !(1u64 << (d % 64));
            }
          }
          for &d in &newly_added {
            cur[d / 64] &= !(1u64 << (d % 64));
          }
          for &u in &liv.use_data[liv.use_offs[idx] as usize..liv.use_offs[idx + 1] as usize] {
            let u = u as usize;
            let (w, bit) = (u / 64, 1u64 << (u % 64));
            if (cur[w] & bit) == 0 {
              cur[w] |= bit;
              add_edges_from(u, &cur, &mut adj);
            }
          }
        }
      }
      for nbrs in &mut adj {
        nbrs.sort_unstable();
        nbrs.dedup();
      }
    }

    // Greedy graph coloring per class (highest interference degree first, tie-break by name).
    let mut nodes: Vec<usize> = (0..liv.num_regs).filter(|&id| id_meta[id].is_some()).collect();
    nodes.sort_by(|&a, &b| {
      adj[b]
        .len()
        .cmp(&adj[a].len())
        .then_with(|| id_meta[a].as_ref().unwrap().1.cmp(&id_meta[b].as_ref().unwrap().1))
        .then_with(|| id_meta[a].as_ref().unwrap().0.cmp(&id_meta[b].as_ref().unwrap().0))
    });

    let mut color_of: Vec<Option<u32>> = vec![None; liv.num_regs];
    let mut class_counts: BTreeMap<RegClass, u32> = BTreeMap::new();
    for id in nodes {
      let cls = id_meta[id].as_ref().unwrap().2;
      let mut used = BTreeSet::new();
      for &nb in &adj[id] {
        if let Some(c) = color_of[nb] {
          used.insert(c);
        }
      }
      let mut c = 0u32;
      while used.contains(&c) {
        c += 1;
      }
      color_of[id] = Some(c);
      let entry = class_counts.entry(cls).or_insert(0);
      *entry = (*entry).max(c + 1);
    }

    // Choose non-colliding pool prefixes against `.func` input/return params and any kept decls.
    let mut reserved: BTreeSet<String> = sk.kept_names.clone();
    for &p in &kernel.entry_defined_regs {
      reserved.insert(p.to_string());
    }
    for (p, _) in &sk.header_reg_params {
      reserved.insert(p.clone());
    }
    let class_prefixes: BTreeMap<RegClass, String> = class_counts
      .keys()
      .map(|&cls| (cls, pick_safe_prefix(cls, &reserved)))
      .collect();

    let mut rename_map: BTreeMap<(usize, String), String> = BTreeMap::new();
    let mut mappings: Vec<RegMapping> = Vec::new();
    for (id, meta) in id_meta.iter().enumerate() {
      let Some((sc, name, cls)) = meta else {
        continue;
      };
      let c = color_of[id].unwrap_or(0);
      let alloc_name = format!("{}{}", class_prefixes[cls], c);
      rename_map.insert((*sc, name.clone()), alloc_name.clone());
      mappings.push(RegMapping {
        orig_name: name.clone(),
        scope_id: *sc,
        allocated_name: alloc_name,
        reg_class: cls.ptx_decl_type().to_string(),
      });
    }
    mappings.sort_by(|a, b| a.scope_id.cmp(&b.scope_id).then_with(|| a.orig_name.cmp(&b.orig_name)));

    let mut decl_block = String::new();
    let mut after_vregs = sk.kept_vregs;
    for &p in &kernel.entry_defined_regs {
      let slots = kernel.reg_decls.resolve(&kernel.scope_parents, 0, p).map_or(1, |(_, s, _)| s);
      after_vregs = after_vregs.saturating_add(slots);
    }
    for (p, slots) in &sk.header_reg_params {
      if !entry_set.contains(p.as_str()) {
        after_vregs = after_vregs.saturating_add(*slots);
      }
    }
    for (&cls, &cnt) in &class_counts {
      after_vregs = after_vregs.saturating_add(cnt.saturating_mul(cls.slots_32b()));
      decl_block.push_str(&format!("\n  .reg {} {}<{}>;", cls.ptx_decl_type(), class_prefixes[&cls], cnt));
    }

    if !decl_block.is_empty() {
      edits.push((sk.body_open_after, sk.body_open_after, decl_block));
    }
    for d in &sk.decls {
      if d.class.is_some() {
        edits.push((d.span_start, d.span_end, String::new()));
      }
    }

    for rref in &sk.refs {
      let canon = strip_vec_lane(&rref.raw);
      if is_ptx_special_reg(canon) {
        continue;
      }
      if let Some((dsc, _)) = decl_idx.resolve(&sk.scope_parents, rref.scope_id, canon) {
        if dsc == 0 && entry_set.contains(canon) {
          continue;
        }
        if let Some(new_base) = rename_map.get(&(dsc, canon.to_string())) {
          let suffix = &rref.raw[canon.len()..];
          edits.push((rref.start, rref.end, format!("{new_base}{suffix}")));
        }
      }
    }

    summaries.push(KernelAllocSummary {
      kernel: kernel.name.to_string(),
      before_vregs,
      after_vregs,
      saved_vregs: before_vregs.saturating_sub(after_vregs),
      mappings,
    });
  }

  edits.sort_by_key(|(s, e, _)| (*s, *e));
  let mut out = String::with_capacity(src.len());
  let mut cursor = 0usize;
  for (start, end, repl) in edits {
    if start < cursor {
      continue;
    }
    out.push_str(&src[cursor..start]);
    out.push_str(&repl);
    cursor = end;
  }
  out.push_str(&src[cursor..]);

  Ok(RegAllocReport { output_ptx: out, kernels: summaries })
}

/// Built-in correctness rule verifying `// @helper <name> [out:%r0,...]` ... `// @endhelper` regions
/// never overwrite an outer register that remains live along any CFG edge exiting the helper.
pub struct ScopedRegCollisionRule;

impl Rule for ScopedRegCollisionRule {
  fn id(&self) -> &str {
    "scoped-reg-collision"
  }
  fn summary(&self) -> &str {
    "Rejects inline `// @helper` blocks that overwrite a live outer register not listed in `out:`"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    if kernel.helper_scopes.is_empty() || kernel.instructions.is_empty() {
      return Vec::new();
    }
    let liv = compute_cfg_liveness(
      &kernel.instructions,
      &kernel.inst_scopes,
      &kernel.blocks,
      &kernel.rpo,
      &kernel.scoped_regs,
      &kernel.entry_defined_regs,
      true,
    );
    if liv.num_regs == 0 {
      return Vec::new();
    }

    // Identify mid-block helper-exit instructions so we only snapshot `cur` at boundary points.
    let mut need_snap = vec![false; kernel.instructions.len()];
    for h in &kernel.helper_scopes {
      let in_h = |idx: usize| {
        let ln = kernel.instructions[idx].line;
        ln >= h.start_line && ln <= h.end_line
      };
      for b in &kernel.blocks {
        let end = b.inst_range.end;
        for idx in b.inst_range.clone() {
          if idx + 1 < end && in_h(idx) && !in_h(idx + 1) {
            need_snap[idx] = true;
          }
        }
      }
    }
    let mut inst_live_after: FastHashMap<usize, Vec<u64>> = FastHashMap::default();
    let mut cur = vec![0u64; liv.words];
    for (bid, b) in kernel.blocks.iter().enumerate() {
      if !b.inst_range.clone().any(|idx| need_snap[idx]) {
        continue;
      }
      let row = bid * liv.words;
      cur.copy_from_slice(&liv.live_out[row..row + liv.words]);
      for idx in b.inst_range.clone().rev() {
        if need_snap[idx] {
          inst_live_after.insert(idx, cur.clone());
        }
        let dr = liv.def_offs[idx] as usize..liv.def_offs[idx + 1] as usize;
        for &packed in &liv.def_data[dr] {
          if (packed & 1) != 0 {
            let d = (packed >> 1) as usize;
            cur[d / 64] &= !(1u64 << (d % 64));
          }
        }
        for &u in &liv.use_data[liv.use_offs[idx] as usize..liv.use_offs[idx + 1] as usize] {
          let u = u as usize;
          cur[u / 64] |= 1u64 << (u % 64);
        }
      }
    }

    let mut findings = Vec::new();
    for h in &kernel.helper_scopes {
      let allowed: BTreeSet<&str> = h.allowed_outs.iter().map(String::as_str).collect();
      let is_in_helper = |idx: usize| {
        let ln = kernel.instructions[idx].line;
        ln >= h.start_line && ln <= h.end_line
      };
      let helper_insts: Vec<usize> = (0..kernel.instructions.len()).filter(|&i| is_in_helper(i)).collect();
      if helper_insts.is_empty() {
        continue;
      }

      // Compute exact `live_exiting_helper`: union over every CFG exit edge leaving the helper
      // (both mid-block fallthrough to a non-helper instruction and branch/fallthrough to a non-helper block).
      let mut live_exiting = vec![0u64; liv.words];
      let mut helper_blocks: BTreeSet<usize> = BTreeSet::new();
      for &idx in &helper_insts {
        let bid = kernel.instructions[idx].block_id;
        helper_blocks.insert(bid);
        let blk_end = kernel.blocks[bid].inst_range.end;
        if idx + 1 < blk_end && !is_in_helper(idx + 1) {
          if let Some(snap) = inst_live_after.get(&idx) {
            for w in 0..liv.words {
              live_exiting[w] |= snap[w];
            }
          }
        }
      }
      for &bid in &helper_blocks {
        let b = &kernel.blocks[bid];
        let ends_in_helper = b.inst_range.end.checked_sub(1).is_some_and(is_in_helper);
        if !ends_in_helper {
          continue;
        }
        for &s in &b.succs {
          // Follow empty fallthrough blocks (e.g. consecutive labels `L_a: L_b:`) before testing `is_in_helper`.
          let mut cur = s;
          let mut steps = 0usize;
          while kernel.blocks[cur].inst_range.is_empty() && steps < kernel.blocks.len() {
            let Some(&next) = kernel.blocks[cur].succs.first() else {
              break;
            };
            cur = next;
            steps += 1;
          }
          let s_in_helper = kernel.blocks[cur]
            .inst_range
            .clone()
            .next()
            .is_some_and(is_in_helper);
          if !s_in_helper {
            let srow = s * liv.words;
            for (dst, &src) in live_exiting.iter_mut().zip(&liv.live_in[srow..srow + liv.words]) {
              *dst |= src;
            }
          }
        }
      }

      let mut reported_regs: BTreeSet<usize> = BTreeSet::new();
      for &idx in &helper_insts {
        let inst = &kernel.instructions[idx];
        let dr = liv.def_offs[idx] as usize..liv.def_offs[idx + 1] as usize;
        for &packed in &liv.def_data[dr] {
          let d = (packed >> 1) as usize;
          let (_, name) = liv.id_names[d];
          if allowed.contains(name) || reported_regs.contains(&d) {
            continue;
          }
          if (live_exiting[d / 64] & (1u64 << (d % 64))) != 0 {
            reported_regs.insert(d);
            findings.push(Finding {
              rule_id: self.id().into(),
              severity: Severity::Reject,
              kernel: kernel.name.to_string(),
              line: inst.line,
              loop_depth: inst.loop_depth,
              instruction: inst.format_short(),
              count: 1,
              why_slow: format!(
                "Inline helper '{}' (lines {}-{}) overwrites outer register '{}' which is still live after @endhelper and not declared in `out:`.",
                h.name, h.start_line, h.end_line, name
              ),
              mgpu_fix: format!(
                "Use a scoped `{{ .reg ... {name}; }}` local register, pick a dead scratch register, or explicitly list `out:{name}` on `// @helper {}`.",
                h.name
              ),
            });
          }
        }
      }
    }
    findings
  }
}
