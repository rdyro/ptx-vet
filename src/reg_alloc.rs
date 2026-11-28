//! Scoped/named virtual register allocator (`--alloc-regs`) and helper-scope register collision checker
//! (`scoped-reg-collision`).
//!
//! Lets PTX authors write descriptive symbolic register names (`.reg .u32 %q_ptr, %tmp_a, %tmp_b;`)
//! and nested `{ .reg ... }` blocks, then automatically graph-colors non-interfering live ranges
//! into minimal PTX-valid compact register pools per type class. Also verifies `// @helper <name> out:...`
//! ... `// @endhelper` regions against CFG liveness so inline helpers never clobber live outer registers.

use std::collections::{BTreeMap, BTreeSet};

use crate::cfg::{has_vec_lane_suffix, is_ptx_special_reg, strip_vec_lane};
use crate::ir::{FastHashMap, KernelIr};
use crate::parser::{parse_ptx, ParseError};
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

  fn prefix(self) -> &'static str {
    match self {
      Self::Pred => "%_p",
      Self::B16 => "%_h",
      Self::F16 => "%_fh",
      Self::Int32 => "%_r",
      Self::F32 => "%_f",
      Self::Int64 => "%_rd",
      Self::F64 => "%_fd",
      Self::B128 => "%_rq",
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
  class: RegClass,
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
  Ident(&'a str, usize, usize),
  Number(&'a str),
  Punct(u8, usize),
}

fn scan_span_tokens(src: &str) -> Vec<SpanTok<'_>> {
  let bytes = src.as_bytes();
  let len = bytes.len();
  let mut i = 0usize;
  let mut out = Vec::with_capacity(len / 5);
  while i < len {
    let b = bytes[i];
    if b.is_ascii_whitespace() {
      i += 1;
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
        i += 1;
      }
      i = (i + 2).min(len);
      continue;
    }
    if b == b'"' {
      i += 1;
      while i < len {
        if bytes[i] == b'\\' && i + 1 < len {
          i += 2;
        } else if bytes[i] == b'"' {
          i += 1;
          break;
        } else {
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
      out.push(SpanTok::Number(&src[start..i]));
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
      out.push(SpanTok::Ident(&src[start..i], start, i));
      continue;
    }
    out.push(SpanTok::Punct(b, i + 1));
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
    let is_entry_or_func = matches!(toks[i], SpanTok::Ident(".entry" | ".func", _, _));
    if !is_entry_or_func {
      i += 1;
      continue;
    }
    i += 1;
    // Skip signature until `{` or `;` (forward decl).
    let mut paren_depth = 0usize;
    while i < n {
      match toks[i] {
        SpanTok::Punct(b'(', _) => {
          paren_depth += 1;
          i += 1;
        }
        SpanTok::Punct(b')', _) => {
          paren_depth = paren_depth.saturating_sub(1);
          i += 1;
        }
        SpanTok::Punct(b';', _) if paren_depth == 0 => {
          i += 1;
          break;
        }
        SpanTok::Punct(b'{', end) if paren_depth == 0 => {
          let body_open_after = end;
          i += 1;
          let mut scope_parents: Vec<Option<usize>> = vec![None];
          let mut scope_stack: Vec<usize> = vec![0];
          let mut decls = Vec::new();
          let mut refs = Vec::new();
          let mut brace_depth = 1usize;

          while i < n && brace_depth > 0 {
            let cur_scope = *scope_stack.last().unwrap_or(&0);
            match toks[i] {
              SpanTok::Punct(b'{', _) => {
                // Distinguish PTX vector operand `{ %r0, %r1 }` from block scope `{ ... }`.
                // Vector operands appear after `,`, `(`, `[`, or an instruction opcode, whereas
                // block scopes appear at statement start (after `{`, `;`, `:`, `}`).
                let is_stmt_start = i == 0
                  || matches!(
                    toks[i - 1],
                    SpanTok::Punct(b'{' | b'}' | b';' | b':', _)
                  );
                brace_depth += 1;
                if is_stmt_start {
                  let new_scope = scope_parents.len();
                  scope_parents.push(Some(cur_scope));
                  scope_stack.push(new_scope);
                } else {
                  // Vector operand `{ ... }`: push same scope so `}` pops cleanly.
                  scope_stack.push(cur_scope);
                }
                i += 1;
              }
              SpanTok::Punct(b'}', _) => {
                brace_depth -= 1;
                scope_stack.pop();
                i += 1;
              }
              SpanTok::Ident(".reg", reg_start, _) => {
                i += 1;
                let mut class: Option<RegClass> = None;
                let mut exact_names = Vec::new();
                let mut param_decls = Vec::new();
                let mut span_end = reg_start;
                while i < n {
                  match toks[i] {
                    SpanTok::Punct(b';', end) => {
                      span_end = end;
                      i += 1;
                      break;
                    }
                    SpanTok::Ident(s, _, _) if s.starts_with('.') => {
                      if let Some(c) = RegClass::from_ptx_type(s) {
                        class = Some(c);
                      }
                      i += 1;
                    }
                    SpanTok::Ident(s, _, _) if s.starts_with('%') => {
                      if i + 3 < n
                        && matches!(toks[i + 1], SpanTok::Punct(b'<', _))
                        && matches!(toks[i + 3], SpanTok::Punct(b'>', _))
                      {
                        if let SpanTok::Number(num_s) = toks[i + 2] {
                          if let Ok(cnt) = num_s.parse::<u32>() {
                            param_decls.push((s.to_string(), cnt));
                            i += 4;
                            continue;
                          }
                        }
                      }
                      exact_names.push(s.to_string());
                      i += 1;
                    }
                    _ => i += 1,
                  }
                }
                if let Some(c) = class {
                  decls.push(ScannedRegDecl {
                    span_start: reg_start,
                    span_end,
                    scope_id: cur_scope,
                    class: c,
                    exact_names,
                    param_decls,
                  });
                }
              }
              SpanTok::Ident(s, start, end) if s.starts_with('%') => {
                refs.push(ScannedRegRef { start, end, scope_id: cur_scope, raw: s.to_string() });
                i += 1;
              }
              _ => i += 1,
            }
          }
          kernels.push(ScannedKernel { body_open_after, scope_parents, decls, refs });
          break;
        }
        _ => i += 1,
      }
    }
  }
  kernels
}

struct KernelLiveness {
  id_of: FastHashMap<(usize, String), usize>,
  num_regs: usize,
  words: usize,
  def_offs: Vec<u32>,
  def_data: Vec<u32>,
  use_offs: Vec<u32>,
  use_data: Vec<u32>,
  live_out: Vec<u64>,
}

fn compute_full_liveness(kernel: &KernelIr<'_>) -> KernelLiveness {
  let mut id_of: FastHashMap<(usize, String), usize> = FastHashMap::default();
  let mut resolve_id = |r: &str, sc: usize| -> Option<usize> {
    if !r.starts_with('%') || r == "_" || is_ptx_special_reg(r) {
      return None;
    }
    let canon = strip_vec_lane(r);
    let decl_sc = kernel
      .reg_decls
      .resolve(&kernel.scope_parents, sc, canon)
      .map_or(0, |(s, _, _)| s);
    let key = (decl_sc, canon.to_string());
    let next = id_of.len();
    Some(*id_of.entry(key).or_insert(next))
  };

  let entry_ids: Vec<usize> = kernel
    .entry_defined_regs
    .iter()
    .filter_map(|&r| resolve_id(r, 0))
    .collect();

  let n_inst = kernel.instructions.len();
  let mut def_offs = Vec::with_capacity(n_inst + 1);
  let mut def_data: Vec<u32> = Vec::with_capacity(n_inst * 2);
  let mut use_offs = Vec::with_capacity(n_inst + 1);
  let mut use_data: Vec<u32> = Vec::with_capacity(n_inst * 3);
  def_offs.push(0u32);
  use_offs.push(0u32);
  for (idx, inst) in kernel.instructions.iter().enumerate() {
    let sc = kernel.inst_scopes[idx];
    inst.for_each_dst_reg(|r| {
      if let Some(id) = resolve_id(r, sc) {
        def_data.push(((id as u32) << 1) | u32::from(has_vec_lane_suffix(r)));
      }
    });
    def_offs.push(def_data.len() as u32);
    inst.for_each_src_reg(|r| {
      if let Some(id) = resolve_id(r, sc) {
        use_data.push(id as u32);
      }
    });
    use_offs.push(use_data.len() as u32);
  }

  let num_regs = id_of.len();
  let words = num_regs.div_ceil(64).max(1);
  let nb = kernel.blocks.len();
  if num_regs == 0 || nb == 0 {
    return KernelLiveness {
      id_of,
      num_regs,
      words,
      def_offs,
      def_data,
      use_offs,
      use_data,
      live_out: Vec::new(),
    };
  }

  let total_words = nb * words;
  let max_iters = nb.saturating_mul(2).max(256);
  let mut entry_seed = vec![0u64; words];
  for id in entry_ids {
    entry_seed[id / 64] |= 1u64 << (id % 64);
  }
  let mut blk_gen_def = vec![0u64; total_words];
  let mut ever_def = entry_seed.clone();
  for (bid, b) in kernel.blocks.iter().enumerate() {
    let row = bid * words;
    for idx in b.inst_range.clone() {
      for &packed in &def_data[def_offs[idx] as usize..def_offs[idx + 1] as usize] {
        let d = (packed >> 1) as usize;
        blk_gen_def[row + d / 64] |= 1u64 << (d % 64);
        ever_def[d / 64] |= 1u64 << (d % 64);
      }
    }
  }
  let mut rpo_all: Vec<usize> = kernel.rpo.clone();
  if rpo_all.len() < nb {
    let mut in_rpo = vec![false; nb];
    for &b in &kernel.rpo {
      in_rpo[b] = true;
    }
    for (bid, &p) in in_rpo.iter().enumerate() {
      if !p {
        rpo_all.push(bid);
      }
    }
  }
  let mut reach_in = vec![0u64; total_words];
  let mut reach_out = vec![0u64; total_words];
  let mut tmp = vec![0u64; words];
  let mut changed = true;
  let mut iters = 0usize;
  while changed && iters < max_iters {
    changed = false;
    iters += 1;
    for &bid in &rpo_all {
      let row = bid * words;
      if bid == 0 {
        tmp.copy_from_slice(&entry_seed);
      } else {
        tmp.fill(0);
      }
      for &p in &kernel.blocks[bid].preds {
        let prow = p * words;
        for w in 0..words {
          tmp[w] |= reach_out[prow + w];
        }
      }
      for w in 0..words {
        let in_w = tmp[w];
        let out_w = in_w | blk_gen_def[row + w];
        if in_w != reach_in[row + w] || out_w != reach_out[row + w] {
          reach_in[row + w] = in_w;
          reach_out[row + w] = out_w;
          changed = true;
        }
      }
    }
  }

  let mut cur_reach = vec![0u64; words];
  for (bid, b) in kernel.blocks.iter().enumerate() {
    let row = bid * words;
    cur_reach.copy_from_slice(&reach_in[row..row + words]);
    for idx in b.inst_range.clone() {
      let is_pred = kernel.instructions[idx].predicate.is_some();
      let range = def_offs[idx] as usize..def_offs[idx + 1] as usize;
      for packed in &mut def_data[range] {
        let d = (*packed >> 1) as usize;
        let is_partial = (*packed & 1) != 0;
        let had_prior = (cur_reach[d / 64] & (1u64 << (d % 64))) != 0;
        let kills = (!is_partial && !is_pred) || !had_prior;
        *packed = ((d as u32) << 1) | u32::from(kills);
        cur_reach[d / 64] |= 1u64 << (d % 64);
      }
    }
  }

  let mut blk_use = vec![0u64; total_words];
  let mut blk_def = vec![0u64; total_words];
  for (bid, b) in kernel.blocks.iter().enumerate() {
    let row = bid * words;
    for idx in b.inst_range.clone() {
      for &u in &use_data[use_offs[idx] as usize..use_offs[idx + 1] as usize] {
        let u = u as usize;
        if (blk_def[row + u / 64] & (1u64 << (u % 64))) == 0 {
          blk_use[row + u / 64] |= 1u64 << (u % 64);
        }
      }
      for &packed in &def_data[def_offs[idx] as usize..def_offs[idx + 1] as usize] {
        if (packed & 1) != 0 {
          let d = (packed >> 1) as usize;
          blk_def[row + d / 64] |= 1u64 << (d % 64);
        }
      }
    }
  }

  let postorder: Vec<usize> = rpo_all.iter().rev().copied().collect();
  let mut live_in = vec![0u64; total_words];
  let mut live_out = vec![0u64; total_words];
  changed = true;
  iters = 0;
  while changed && iters < max_iters {
    changed = false;
    iters += 1;
    for &bid in &postorder {
      let row = bid * words;
      tmp.fill(0);
      for &s in &kernel.blocks[bid].succs {
        let srow = s * words;
        for w in 0..words {
          tmp[w] |= live_in[srow + w];
        }
      }
      for w in 0..words {
        let undef_mask = !ever_def[w];
        let out_w = tmp[w] & (reach_out[row + w] | undef_mask);
        let in_w = (blk_use[row + w] | (out_w & !blk_def[row + w])) & (reach_in[row + w] | undef_mask);
        if out_w != live_out[row + w] || in_w != live_in[row + w] {
          live_out[row + w] = out_w;
          live_in[row + w] = in_w;
          changed = true;
        }
      }
    }
  }

  KernelLiveness { id_of, num_regs, words, def_offs, def_data, use_offs, use_data, live_out }
}

fn resolve_decl_scope(
  decls: &[ScannedRegDecl],
  scope_parents: &[Option<usize>],
  mut scope_id: usize,
  canon: &str,
) -> Option<(usize, RegClass)> {
  let split = canon.bytes().rposition(|b| !b.is_ascii_digit()).map_or(canon.len(), |i| i + 1);
  let param_key = if split < canon.len() {
    canon[split..].parse::<u32>().ok().map(|idx| (&canon[..split], idx))
  } else {
    None
  };
  loop {
    for d in decls {
      if d.scope_id != scope_id {
        continue;
      }
      if d.exact_names.iter().any(|n| n == canon) {
        return Some((scope_id, d.class));
      }
      if let Some((prefix, idx)) = param_key {
        if d.param_decls.iter().any(|(p, cnt)| p == prefix && idx < *cnt) {
          return Some((scope_id, d.class));
        }
      }
    }
    match scope_parents.get(scope_id).copied().flatten() {
      Some(parent) => scope_id = parent,
      None => return None,
    }
  }
}

/// Graph-color named/scoped virtual registers per PTX type class and rewrite into compact pools.
pub fn allocate_registers(src: &str) -> Result<RegAllocReport, ParseError> {
  let module = parse_ptx(src)?;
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

    let liv = compute_full_liveness(kernel);
    let entry_set: BTreeSet<&str> = kernel.entry_defined_regs.iter().copied().collect();

    // Map each liveness reg id -> `(scope_id, name, RegClass)` for registers declared in `.reg`.
    let mut id_meta: Vec<Option<(usize, String, RegClass)>> = vec![None; liv.num_regs];
    for ((sc, name), &id) in &liv.id_of {
      if entry_set.contains(name.as_str()) {
        continue;
      }
      if let Some((dsc, cls)) = resolve_decl_scope(&sk.decls, &sk.scope_parents, *sc, name) {
        id_meta[id] = Some((dsc, name.clone(), cls));
      }
    }

    // Build per-class interference adjacency sets from backward liveness walk.
    let mut adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); liv.num_regs];
    let add_clique = |bits: &[u64], adj: &mut [BTreeSet<usize>]| {
      let mut live_ids: Vec<usize> = Vec::new();
      for (w, &word) in bits.iter().enumerate() {
        let mut x = word;
        while x != 0 {
          let tz = x.trailing_zeros() as usize;
          let id = w * 64 + tz;
          if id_meta[id].is_some() {
            live_ids.push(id);
          }
          x &= x - 1;
        }
      }
      for a_i in 0..live_ids.len() {
        let a = live_ids[a_i];
        let cls_a = id_meta[a].as_ref().unwrap().2;
        for &b in &live_ids[a_i + 1..] {
          if id_meta[b].as_ref().unwrap().2 == cls_a {
            adj[a].insert(b);
            adj[b].insert(a);
          }
        }
      }
    };

    let mut cur = vec![0u64; liv.words];
    for (bid, b) in kernel.blocks.iter().enumerate() {
      let row = bid * liv.words;
      cur.copy_from_slice(&liv.live_out[row..row + liv.words]);
      add_clique(&cur, &mut adj);
      for idx in b.inst_range.clone().rev() {
        let dr = liv.def_offs[idx] as usize..liv.def_offs[idx + 1] as usize;
        for &packed in &liv.def_data[dr.clone()] {
          let d = (packed >> 1) as usize;
          cur[d / 64] |= 1u64 << (d % 64);
        }
        add_clique(&cur, &mut adj);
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
        add_clique(&cur, &mut adj);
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

    // Build `(decl_scope, orig_name) -> allocated_name` map and mappings report.
    let mut rename_map: BTreeMap<(usize, String), String> = BTreeMap::new();
    let mut mappings: Vec<RegMapping> = Vec::new();
    for (id, meta) in id_meta.iter().enumerate() {
      let Some((sc, name, cls)) = meta else {
        continue;
      };
      let c = color_of[id].unwrap_or(0);
      let alloc_name = format!("{}{}", cls.prefix(), c);
      rename_map.insert((*sc, name.clone()), alloc_name.clone());
      mappings.push(RegMapping {
        orig_name: name.clone(),
        scope_id: *sc,
        allocated_name: alloc_name,
        reg_class: cls.ptx_decl_type().to_string(),
      });
    }
    mappings.sort_by(|a, b| a.scope_id.cmp(&b.scope_id).then_with(|| a.orig_name.cmp(&b.orig_name)));

    // Build compact `.reg` pool header block.
    let mut decl_block = String::new();
    let mut after_vregs = 0u32;
    for (&cls, &cnt) in &class_counts {
      after_vregs = after_vregs.saturating_add(cnt.saturating_mul(cls.slots_32b()));
      decl_block.push_str(&format!("\n  .reg {} {}<{}>;", cls.ptx_decl_type(), cls.prefix(), cnt));
    }

    // Insert compact declarations at opening `{` of kernel body and erase old `.reg ...;` decls.
    if !decl_block.is_empty() {
      edits.push((sk.body_open_after, sk.body_open_after, decl_block));
    }
    for d in &sk.decls {
      edits.push((d.span_start, d.span_end, String::new()));
    }

    // Rewrite every register reference in the kernel body.
    for rref in &sk.refs {
      let canon = strip_vec_lane(&rref.raw);
      if entry_set.contains(canon) || is_ptx_special_reg(canon) {
        continue;
      }
      if let Some((dsc, _)) = resolve_decl_scope(&sk.decls, &sk.scope_parents, rref.scope_id, canon) {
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

  // Apply non-overlapping edits sorted by `(start, end)`.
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
/// never overwrite an outer register that remains live after the helper exits.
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
    let liv = compute_full_liveness(kernel);
    if liv.num_regs == 0 {
      return Vec::new();
    }
    let mut id_to_name: Vec<(usize, String)> = vec![(0, String::new()); liv.num_regs];
    for ((sc, name), &id) in &liv.id_of {
      id_to_name[id] = (*sc, name.clone());
    }

    // Compute exact live-after bitset for every instruction index via backward walk per block.
    let mut inst_live_after: Vec<Vec<u64>> = vec![Vec::new(); kernel.instructions.len()];
    let mut cur = vec![0u64; liv.words];
    for (bid, b) in kernel.blocks.iter().enumerate() {
      let row = bid * liv.words;
      cur.copy_from_slice(&liv.live_out[row..row + liv.words]);
      for idx in b.inst_range.clone().rev() {
        inst_live_after[idx] = cur.clone();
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
      let helper_insts: Vec<usize> = kernel
        .instructions
        .iter()
        .enumerate()
        .filter(|(_, inst)| inst.line >= h.start_line && inst.line <= h.end_line)
        .map(|(i, _)| i)
        .collect();
      let Some(&last_idx) = helper_insts.last() else {
        continue;
      };
      let min_scope = helper_insts
        .iter()
        .map(|&idx| kernel.inst_scopes[idx])
        .min()
        .unwrap_or(0);
      let live_after_helper = &inst_live_after[last_idx];

      // Any register declared in an outer scope (scope <= min_scope), NOT in `allowed`,
      // written inside the helper, and STILL LIVE after the helper exits is a clobber collision!
      for &idx in &helper_insts {
        let inst = &kernel.instructions[idx];
        let dr = liv.def_offs[idx] as usize..liv.def_offs[idx + 1] as usize;
        for &packed in &liv.def_data[dr] {
          let d = (packed >> 1) as usize;
          let (decl_sc, ref name) = id_to_name[d];
          if decl_sc > min_scope || allowed.contains(name.as_str()) {
            continue;
          }
          if (live_after_helper[d / 64] & (1u64 << (d % 64))) != 0 {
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
            break;
          }
        }
      }
    }
    findings
  }
}
