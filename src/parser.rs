use crate::cfg::{build_cfg_and_loops, build_scoped_reg_index, compute_max_live_32bit_regs};
use crate::ir::{
  parse_ptx_int, Arch, DataType, FastHashMap, HelperScope, Instruction, KernelCaps, KernelDirectives,
  KernelIr, LocalDecl, Operand, Predicate, PtxModule, RegDeclTable, RegSummary, SharedDecl, StateSpace,
};
use crate::lexer::{tokenize, LexError, Token, TokenKind};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
  pub line: usize,
  pub message: String,
}

impl std::fmt::Display for ParseError {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    if self.line == 0 {
      write!(f, "{}", self.message)
    } else {
      write!(f, "PTX parse error at line {}: {}", self.line, self.message)
    }
  }
}

impl std::error::Error for ParseError {}

impl From<LexError> for ParseError {
  fn from(e: LexError) -> Self {
    Self { line: e.line, message: e.message }
  }
}

pub fn parse_ptx(src: &str) -> Result<PtxModule<'_>, ParseError> {
  parse_ptx_opts(src, true, 0)
}

pub fn parse_ptx_no_liveness(src: &str) -> Result<PtxModule<'_>, ParseError> {
  parse_ptx_opts(src, false, 0)
}

pub fn parse_ptx_no_liveness_jobs(src: &str, jobs: usize) -> Result<PtxModule<'_>, ParseError> {
  parse_ptx_opts(src, false, jobs)
}

pub(crate) fn parse_ptx_opts(
  src: &str,
  compute_liveness: bool,
  jobs: usize,
) -> Result<PtxModule<'_>, ParseError> {
  let tokens = tokenize(src)?;
  let mut p = Parser { tokens: &tokens, pos: 0, compute_liveness, jobs };
  let mut module = p.parse_module()?;
  if src.contains("@helper") || src.contains("@dyn_smem") {
    attach_annotations(src, &mut module);
  }
  Ok(module)
}

fn parse_byte_size(raw: &str) -> Option<u64> {
  let tok = raw.split_whitespace().next()?.trim_end_matches(';');
  let clean = tok.replace('_', "");
  if let Some(hex) = clean.strip_prefix("0x").or_else(|| clean.strip_prefix("0X")) {
    u64::from_str_radix(hex, 16).ok()
  } else {
    clean.parse::<u64>().ok()
  }
}

fn attach_annotations(src: &str, module: &mut PtxModule<'_>) {
  if module.kernels.is_empty() {
    return;
  }
  let mut scopes: Vec<(usize, HelperScope)> = Vec::new();
  let mut stack: Vec<(usize, String, usize, Vec<String>)> = Vec::new();
  let mut kernel_dyn_smem: Vec<Option<u64>> = vec![None; module.kernels.len()];
  let mut module_dyn_smem: Option<u64> = None;
  let mut pending_dyn_smem: Option<u64> = None;
  let mut seen_kernel = false;
  let mut in_block_comment = false;
  let mut cur_kernel: Option<usize> = None;

  for (idx, line_str) in src.lines().enumerate() {
    let line_no = idx + 1;
    // Clear current kernel once we pass its closing brace so inter-kernel annotations never attach backward.
    if let Some(ki) = cur_kernel {
      if line_no > module.kernels[ki].end_line {
        stack.clear();
        cur_kernel = None;
      }
    }
    // Advance owning kernel and apply any pending inter-kernel `@dyn_smem` annotation to it.
    for (ki, k) in module.kernels.iter().enumerate() {
      if k.line == line_no {
        stack.clear();
        cur_kernel = Some(ki);
        seen_kernel = true;
        if let Some(val) = pending_dyn_smem.take() {
          kernel_dyn_smem[ki] = Some(val);
        }
      }
    }
    // Extract trailing `//` comment outside `/* ... */` block comments and string literals.
    let bytes = line_str.as_bytes();
    let mut i = 0usize;
    let mut in_str = false;
    let mut line_comment: Option<&str> = None;
    while i < bytes.len() {
      if in_block_comment {
        if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
          in_block_comment = false;
          i += 2;
        } else {
          i += 1;
        }
      } else if in_str {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
          i += 2;
        } else {
          if bytes[i] == b'"' {
            in_str = false;
          }
          i += 1;
        }
      } else if bytes[i] == b'"' {
        in_str = true;
        i += 1;
      } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
        in_block_comment = true;
        i += 2;
      } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
        line_comment = Some(&line_str[i + 2..]);
        break;
      } else {
        i += 1;
      }
    }
    let Some(comment) = line_comment else {
      continue;
    };
    let trimmed = comment.trim();
    fn starts_word<'a>(s: &'a str, kw: &str) -> Option<&'a str> {
      let rest = s.strip_prefix(kw)?;
      if rest.is_empty() || rest.as_bytes()[0].is_ascii_whitespace() || rest.as_bytes()[0] == b'=' {
        Some(rest.trim_start_matches(|c: char| c.is_ascii_whitespace() || c == '=').trim())
      } else {
        None
      }
    }
    if let Some(rest) = starts_word(trimmed, "@dyn_smem") {
      if let Some(val) = parse_byte_size(rest) {
        if let Some(ki) = cur_kernel {
          kernel_dyn_smem[ki] = Some(val);
        } else if seen_kernel {
          pending_dyn_smem = Some(val);
        } else {
          module_dyn_smem = Some(val);
        }
      }
    } else if let Some(rest) = starts_word(trimmed, "@helper") {
      if let Some(ki) = cur_kernel {
        let (head, outs) = if let Some((h, o)) = rest.split_once("out:") {
          let list = o
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .collect();
          (h.trim(), list)
        } else {
          (rest, Vec::new())
        };
        let name = head.split_whitespace().next().unwrap_or("helper").to_string();
        stack.push((ki, name, line_no, outs));
      }
    } else if starts_word(trimmed, "@endhelper").is_some() {
      if let Some((ki, name, start_line, allowed_outs)) = stack.pop() {
        if Some(ki) == cur_kernel {
          scopes.push((ki, HelperScope { name, start_line, end_line: line_no, allowed_outs }));
        }
      }
    }
  }
  module.dyn_smem_bytes = module_dyn_smem;
  for (ki, dyn_val) in kernel_dyn_smem.into_iter().enumerate() {
    module.kernels[ki].dyn_smem_bytes = dyn_val.or(module_dyn_smem);
  }
  for (ki, sc) in scopes {
    module.kernels[ki].helper_scopes.push(sc);
  }
}

struct Parser<'a, 't> {
  tokens: &'t [Token<'a>],
  pos: usize,
  compute_liveness: bool,
  jobs: usize,
}

struct RawKernel<'a> {
  name: &'a str,
  is_entry: bool,
  start_line: usize,
  end_line: usize,
  directives: KernelDirectives,
  regs: RegSummary,
  local_decls: Vec<LocalDecl<'a>>,
  shared_bytes: u64,
  extern_shared_lines: Vec<usize>,
  shared_decls: Vec<SharedDecl<'a>>,
  total_shared_decls: usize,
  items: Vec<BodyItem<'a>>,
  scope_parents: Vec<Option<usize>>,
  branch_targets: FastHashMap<(usize, &'a str), Vec<&'a str>>,
  reg_decls: RegDeclTable<'a>,
  entry_defined_regs: Vec<&'a str>,
}

fn finalize_kernel<'a>(raw: RawKernel<'a>, want_liveness: bool) -> KernelIr<'a> {
  let (instructions, inst_scopes, blocks, loops, rpo, idom) =
    build_cfg_and_loops(raw.items, &raw.scope_parents, &raw.branch_targets);
  let scoped_regs = build_scoped_reg_index(
    &instructions,
    &inst_scopes,
    &raw.scope_parents,
    &raw.reg_decls,
    &raw.entry_defined_regs,
  );
  let max_live_32bit_regs = if want_liveness {
    compute_max_live_32bit_regs(
      &instructions,
      &inst_scopes,
      &blocks,
      &rpo,
      &scoped_regs,
      &raw.entry_defined_regs,
    )
  } else {
    0
  };
  let mut caps = KernelCaps::default();
  for b in &blocks {
    caps.max_loop_depth = caps.max_loop_depth.max(b.loop_depth);
  }
  for inst in &instructions {
    if inst.opcode == "mma" {
      caps.has_mma = true;
    } else if inst.opcode == "wgmma" && inst.has_mod("mma_async") {
      caps.has_wgmma = true;
    } else if matches!(inst.opcode, "tcgen05" | "tcgen06") {
      if inst.has_mod("mma") {
        caps.has_tcgen05 = true;
      }
      if inst.has_mod("ld") || inst.has_mod("st") || inst.has_mod("alloc") || inst.has_mod("commit") {
        caps.has_tcgen05_tmem = true;
      }
    } else if inst.is_tma() {
      caps.has_tma = true;
      if inst.is_tma_gmem_to_smem() {
        caps.has_tma_gmem_to_smem = true;
      }
    } else if inst.is_cp_async() {
      caps.has_cp_async = true;
    } else if inst.opcode == "ldmatrix" {
      caps.has_ldmatrix = true;
    } else if inst.opcode == "stmatrix" {
      caps.has_stmatrix = true;
    } else if inst.opcode == "setmaxnreg" {
      caps.has_setmaxnreg = true;
    }
  }
  KernelIr {
    name: raw.name,
    is_entry: raw.is_entry,
    line: raw.start_line,
    end_line: raw.end_line,
    directives: raw.directives,
    regs: raw.regs,
    max_live_32bit_regs,
    local_decls: raw.local_decls,
    shared_bytes: raw.shared_bytes,
    module_shared_bytes: 0,
    dyn_smem_bytes: None,
    extern_shared_lines: raw.extern_shared_lines,
    shared_decls: raw.shared_decls,
    total_shared_decls: raw.total_shared_decls,
    instructions,
    inst_scopes,
    scope_parents: raw.scope_parents,
    reg_decls: raw.reg_decls,
    scoped_regs,
    entry_defined_regs: raw.entry_defined_regs,
    blocks,
    loops,
    rpo,
    idom,
    caps,
    helper_scopes: Vec::new(),
  }
}

#[derive(Debug)]
pub(crate) enum BodyItem<'a> {
  Label { name: &'a str, scope_id: usize },
  Inst { inst: Instruction<'a>, scope_id: usize },
}

impl<'a, 't> Parser<'a, 't> {
  fn peek(&self) -> Option<Token<'a>> {
    self.tokens.get(self.pos).copied()
  }

  fn peek_n(&self, n: usize) -> Option<Token<'a>> {
    self.tokens.get(self.pos + n).copied()
  }

  fn bump(&mut self) -> Option<Token<'a>> {
    let t = self.tokens.get(self.pos).copied()?;
    self.pos += 1;
    Some(t)
  }

  fn skip_until_semi(&mut self) {
    let mut brace_depth = 0u32;
    while let Some(t) = self.bump() {
      match t.kind {
        TokenKind::LBrace => brace_depth += 1,
        TokenKind::RBrace => {
          if brace_depth == 0 {
            self.pos -= 1;
            return;
          }
          brace_depth -= 1;
        }
        TokenKind::Semi if brace_depth == 0 => return,
        _ => {}
      }
    }
  }

  fn skip_initializer(&mut self) {
    let mut brace_depth = 0u32;
    while let Some(t) = self.peek() {
      match t.kind {
        TokenKind::LBrace => {
          brace_depth += 1;
          self.bump();
        }
        TokenKind::RBrace => {
          if brace_depth == 0 {
            return;
          }
          brace_depth -= 1;
          self.bump();
        }
        TokenKind::Comma | TokenKind::Semi if brace_depth == 0 => return,
        _ => {
          self.bump();
        }
      }
    }
  }

  fn skip_balanced_parens(&mut self) {
    if !matches!(self.peek().map(|t| t.kind), Some(TokenKind::LParen)) {
      return;
    }
    let mut depth = 0u32;
    while let Some(t) = self.bump() {
      match t.kind {
        TokenKind::LParen => depth += 1,
        TokenKind::RParen => {
          depth -= 1;
          if depth == 0 {
            return;
          }
        }
        _ => {}
      }
    }
  }

  fn skip_balanced_braces(&mut self) {
    if !matches!(self.peek().map(|t| t.kind), Some(TokenKind::LBrace)) {
      return;
    }
    let mut depth = 0u32;
    while let Some(t) = self.bump() {
      match t.kind {
        TokenKind::LBrace => depth += 1,
        TokenKind::RBrace => {
          depth -= 1;
          if depth == 0 {
            return;
          }
        }
        _ => {}
      }
    }
  }

  fn skip_section(&mut self) {
    self.bump();
    while let Some(t) = self.peek() {
      match t.kind {
        TokenKind::LBrace => {
          self.skip_balanced_braces();
          return;
        }
        TokenKind::Semi => {
          self.bump();
          return;
        }
        _ => {
          self.bump();
        }
      }
    }
  }

  fn skip_loc_directive(&mut self, dir_line: usize) {
    self.bump(); // consume .loc
    for _ in 0..3 {
      if matches!(self.peek().map(|t| t.kind), Some(TokenKind::Number(_))) {
        self.bump();
      } else {
        break;
      }
    }
    while matches!(self.peek().map(|t| t.kind), Some(TokenKind::Comma)) {
      self.bump();
      match self.peek().map(|t| t.kind) {
        Some(TokenKind::Ident("function_name")) => {
          self.bump();
          self.bump();
          if matches!(self.peek().map(|t| t.kind), Some(TokenKind::Plus)) {
            self.bump();
            self.bump();
          }
        }
        Some(TokenKind::Ident("inlined_at")) => {
          self.bump();
          for _ in 0..3 {
            if matches!(self.peek().map(|t| t.kind), Some(TokenKind::Number(_))) {
              self.bump();
            }
          }
        }
        _ => {
          while let Some(t) = self.peek() {
            if t.line != dir_line || matches!(t.kind, TokenKind::Comma | TokenKind::Semi) {
              break;
            }
            self.bump();
          }
        }
      }
    }
  }

  fn skip_file_directive(&mut self, dir_line: usize) {
    self.bump();
    while let Some(t) = self.peek() {
      if t.line != dir_line {
        break;
      }
      if matches!(t.kind, TokenKind::Semi) {
        self.bump();
        break;
      }
      self.bump();
    }
  }

  fn parse_module(&mut self) -> Result<PtxModule<'a>, ParseError> {
    let mut version = None;
    let mut target: Option<&'a str> = None;
    let mut parsed_arch: Option<Arch> = None;
    let mut address_size = None;
    let mut global_shared_bytes = 0u64;
    let mut global_shared_decls: Vec<SharedDecl<'a>> = Vec::new();
    let mut global_total_shared_decls = 0usize;
    let mut has_extern_shared = false;
    let mut raw_kernels: Vec<RawKernel<'a>> = Vec::new();
    let mut saw_extern = false;

    while let Some(tok) = self.peek() {
      match tok.kind {
        TokenKind::Ident(".extern") => {
          saw_extern = true;
          self.bump();
        }
        TokenKind::Ident(".visible") | TokenKind::Ident(".weak") | TokenKind::Ident(".common") => {
          self.bump();
        }
        TokenKind::Ident(".version") => {
          saw_extern = false;
          self.bump();
          if let Some(Token { kind: TokenKind::Number(v), .. }) = self.bump() {
            if let Some((maj, min)) = v.split_once('.') {
              if let (Ok(a), Ok(b)) = (maj.parse::<u32>(), min.parse::<u32>()) {
                version = Some((a, b));
              }
            }
          }
        }
        TokenKind::Ident(".target") => {
          saw_extern = false;
          self.bump();
          // Inspect all comma-separated `.target` tokens (e.g. `.target debug, sm_90a`).
          loop {
            if let Some(Token { kind: TokenKind::Ident(t), .. }) = self.bump() {
              if let Some(arch) = Arch::parse(t) {
                target = Some(t);
                parsed_arch = Some(arch);
              } else if target.is_none() {
                target = Some(t);
              }
            }
            if matches!(self.peek().map(|t| t.kind), Some(TokenKind::Comma)) {
              self.bump();
            } else {
              break;
            }
          }
        }
        TokenKind::Ident(".address_size") => {
          saw_extern = false;
          self.bump();
          if let Some(Token { kind: TokenKind::Number(n), .. }) = self.bump() {
            address_size = parse_ptx_int(n).and_then(|v| u32::try_from(v).ok());
          }
        }
        TokenKind::Ident(".entry") => {
          saw_extern = false;
          if let Some(raw) = self.parse_kernel_raw(true)? {
            raw_kernels.push(raw);
          }
        }
        TokenKind::Ident(".func") => {
          saw_extern = false;
          if let Some(raw) = self.parse_kernel_raw(false)? {
            raw_kernels.push(raw);
          }
        }
        TokenKind::Ident(s) if directive_head(s) == Some("shared") => {
          let decl_line = tok.line;
          let is_extern = saw_extern;
          saw_extern = false;
          if is_extern {
            has_extern_shared = true;
          }
          for (name, bytes, is_sized_array) in self.parse_mem_decl() {
            global_total_shared_decls += 1;
            global_shared_bytes = global_shared_bytes.saturating_add(bytes);
            if !is_extern && is_sized_array && bytes > 0 {
              global_shared_decls.push(SharedDecl { name, bytes, line: decl_line });
            }
          }
        }
        TokenKind::Ident(s)
          if matches!(directive_head(s), Some("global" | "const" | "tex")) =>
        {
          saw_extern = false;
          self.bump();
          self.skip_until_semi();
        }
        TokenKind::Ident(".section") => {
          saw_extern = false;
          self.skip_section();
        }
        TokenKind::Ident(".loc") => {
          self.skip_loc_directive(tok.line);
        }
        TokenKind::Ident(".file") => {
          self.skip_file_directive(tok.line);
        }
        TokenKind::Semi => {
          saw_extern = false;
          self.bump();
        }
        _ => {
          self.bump();
        }
      }
    }

    let total_items: usize = raw_kernels.iter().map(|k| k.items.len()).sum();
    let eff_jobs = if total_items >= 2_000 { crate::resolve_jobs(self.jobs) } else { 1 };
    let compute_liveness = self.compute_liveness;
    let mut kernels: Vec<KernelIr<'a>> =
      crate::parallel_map_owned(raw_kernels, eff_jobs, |raw| finalize_kernel(raw, compute_liveness));

    for k in &mut kernels {
      k.module_shared_bytes = global_shared_bytes;
      if !global_shared_decls.is_empty() {
        // Place globals before kernel-local declarations so local `.shared` symbols shadow globals.
        let mut merged = global_shared_decls.clone();
        merged.append(&mut k.shared_decls);
        k.shared_decls = merged;
      }
      k.total_shared_decls += global_total_shared_decls;
    }
    let arch = parsed_arch.unwrap_or_default();
    Ok(PtxModule {
      version,
      target,
      arch,
      address_size,
      global_shared_bytes,
      has_extern_shared,
      dyn_smem_bytes: None,
      kernels,
    })
  }

  fn parse_kernel_raw(&mut self, is_entry: bool) -> Result<Option<RawKernel<'a>>, ParseError> {
    let start_tok = self.bump().unwrap();
    let start_line = start_tok.line;

    let mut regs = RegSummary::default();
    let mut reg_decls = RegDeclTable::default();
    let mut entry_defined_regs: Vec<&'a str> = Vec::new();

    if matches!(self.peek().map(|t| t.kind), Some(TokenKind::LParen)) {
      if !is_entry {
        self.parse_func_reg_params(&mut regs, &mut reg_decls, None);
      } else {
        self.skip_balanced_parens();
      }
    }

    let name = match self.bump() {
      Some(Token { kind: TokenKind::Ident(n), .. }) => n,
      _ => return Ok(None),
    };

    if matches!(self.peek().map(|t| t.kind), Some(TokenKind::LParen)) {
      if !is_entry {
        self.parse_func_reg_params(&mut regs, &mut reg_decls, Some(&mut entry_defined_regs));
      } else {
        self.skip_balanced_parens();
      }
    }

    let mut directives = KernelDirectives::default();
    loop {
      match self.peek() {
        None => return Ok(None),
        Some(Token { kind: TokenKind::Semi, .. }) => {
          self.bump();
          return Ok(None);
        }
        Some(Token { kind: TokenKind::LBrace, .. }) => break,
        Some(Token { kind: TokenKind::Ident(".maxnreg"), .. }) => {
          self.bump();
          directives.maxnreg = self.parse_u32();
        }
        Some(Token { kind: TokenKind::Ident(".minnctapersm"), .. }) => {
          self.bump();
          directives.minnctapersm = self.parse_u32();
        }
        Some(Token { kind: TokenKind::Ident(".reqntid"), .. }) => {
          self.bump();
          directives.reqntid = Some(self.parse_dim3());
        }
        Some(Token { kind: TokenKind::Ident(".maxntid"), .. }) => {
          self.bump();
          directives.maxntid = Some(self.parse_dim3());
        }
        Some(Token { kind: TokenKind::Ident(".reqnctapercluster"), .. }) => {
          self.bump();
          directives.reqnctapercluster = Some(self.parse_dim3());
        }
        Some(Token { kind: TokenKind::Ident(".maxclusterrank"), .. }) => {
          self.bump();
          directives.maxclusterrank = self.parse_u32();
        }
        Some(Token { kind: TokenKind::Ident(".explicitcluster"), .. }) => {
          self.bump();
          directives.explicitcluster = true;
        }
        Some(Token { kind: TokenKind::Ident(".blocksareclusters"), .. }) => {
          self.bump();
          directives.blocksareclusters = true;
        }
        _ => {
          self.bump();
        }
      }
    }

    self.bump(); // consume '{'
    let mut local_decls = Vec::new();
    let mut shared_bytes = 0u64;
    let mut extern_shared_lines = Vec::new();
    let mut shared_decls: Vec<SharedDecl<'a>> = Vec::new();
    let mut total_shared_decls = 0usize;
    let mut items = Vec::new();
    let mut branch_targets: FastHashMap<(usize, &'a str), Vec<&'a str>> = FastHashMap::default();
    let mut saw_extern = false;

    let mut scope_parents: Vec<Option<usize>> = vec![None];
    let mut scope_stack: Vec<usize> = vec![0];
    let mut end_line = start_line;

    while let Some(tok) = self.peek() {
      let cur_scope = *scope_stack.last().unwrap_or(&0);
      match tok.kind {
        TokenKind::LBrace => {
          saw_extern = false;
          self.bump();
          let new_scope = scope_parents.len();
          scope_parents.push(Some(cur_scope));
          scope_stack.push(new_scope);
        }
        TokenKind::RBrace => {
          saw_extern = false;
          end_line = tok.line;
          self.bump();
          scope_stack.pop();
          if scope_stack.is_empty() {
            break;
          }
        }
        TokenKind::Semi => {
          saw_extern = false;
          self.bump();
        }
        TokenKind::Ident(".extern") => {
          saw_extern = true;
          self.bump();
        }
        TokenKind::Ident(".visible") | TokenKind::Ident(".weak") => {
          self.bump();
        }
        TokenKind::Ident(s) if directive_head(s) == Some("reg") => {
          saw_extern = false;
          self.parse_reg_decl(&mut regs, &mut reg_decls, cur_scope);
        }
        TokenKind::Ident(s) if directive_head(s) == Some("local") => {
          saw_extern = false;
          let decl_line = tok.line;
          for (decl_name, bytes, _) in self.parse_mem_decl() {
            local_decls.push(LocalDecl { name: decl_name, bytes, line: decl_line });
          }
        }
        TokenKind::Ident(s) if directive_head(s) == Some("shared") => {
          let decl_line = tok.line;
          let is_extern = saw_extern;
          saw_extern = false;
          if is_extern {
            extern_shared_lines.push(decl_line);
          }
          for (decl_name, bytes, is_sized_array) in self.parse_mem_decl() {
            total_shared_decls += 1;
            shared_bytes = shared_bytes.saturating_add(bytes);
            if !is_extern && is_sized_array && bytes > 0 {
              shared_decls.push(SharedDecl { name: decl_name, bytes, line: decl_line });
            }
          }
        }
        TokenKind::Ident(".loc") => {
          self.skip_loc_directive(tok.line);
        }
        TokenKind::Ident(".file") => {
          self.skip_file_directive(tok.line);
        }
        TokenKind::Ident(s)
          if matches!(
            directive_head(s),
            Some("pragma" | "param" | "const" | "global" | "callprototype" | "calltargets" | "branchtargets")
          ) =>
        {
          saw_extern = false;
          self.bump();
          self.skip_until_semi();
        }
        TokenKind::Ident(lbl)
          if matches!(self.peek_n(1).map(|t| t.kind), Some(TokenKind::Colon)) =>
        {
          self.bump();
          self.bump();
          if matches!(self.peek().map(|t| t.kind), Some(TokenKind::Ident(".branchtargets"))) {
            self.bump();
            let targets = self.parse_ident_list_until_semi();
            branch_targets.insert((cur_scope, lbl), targets);
          } else if matches!(
            self.peek().map(|t| t.kind),
            Some(TokenKind::Ident(".callprototype" | ".calltargets"))
          ) {
            self.bump();
            self.skip_until_semi();
          } else {
            items.push(BodyItem::Label { name: lbl, scope_id: cur_scope });
          }
        }
        TokenKind::At | TokenKind::Ident(_) => {
          if let Some(inst) = self.parse_instruction(&reg_decls, &scope_parents, cur_scope) {
            items.push(BodyItem::Inst { inst, scope_id: cur_scope });
          }
        }
        _ => {
          self.bump();
        }
      }
    }

    Ok(Some(RawKernel {
      name,
      is_entry,
      start_line,
      end_line,
      directives,
      regs,
      local_decls,
      shared_bytes,
      extern_shared_lines,
      shared_decls,
      total_shared_decls,
      items,
      scope_parents,
      branch_targets,
      reg_decls,
      entry_defined_regs,
    }))
  }

  fn parse_ident_list_until_semi(&mut self) -> Vec<&'a str> {
    let mut list = Vec::new();
    while let Some(tok) = self.peek() {
      match tok.kind {
        TokenKind::Semi => {
          self.bump();
          break;
        }
        TokenKind::RBrace => break,
        TokenKind::Ident(name) => {
          list.push(name);
          self.bump();
        }
        _ => {
          self.bump();
        }
      }
    }
    list
  }

  fn parse_u32(&mut self) -> Option<u32> {
    match self.peek()?.kind {
      TokenKind::Number(n) => {
        self.bump();
        parse_ptx_int(n).and_then(|v| u32::try_from(v).ok())
      }
      _ => None,
    }
  }

  fn parse_dim3(&mut self) -> [u32; 3] {
    let mut dims = [1u32; 3];
    for slot in &mut dims {
      if let Some(v) = self.parse_u32() {
        *slot = v;
      } else {
        break;
      }
      if matches!(self.peek().map(|t| t.kind), Some(TokenKind::Comma)) {
        self.bump();
      } else {
        break;
      }
    }
    dims
  }

  fn parse_func_reg_params(
    &mut self,
    regs: &mut RegSummary,
    reg_decls: &mut RegDeclTable<'a>,
    mut seed_inputs: Option<&mut Vec<&'a str>>,
  ) {
    if !matches!(self.peek().map(|t| t.kind), Some(TokenKind::LParen)) {
      return;
    }
    self.bump();
    let mut depth = 1u32;
    while let Some(tok) = self.peek() {
      match tok.kind {
        TokenKind::LParen => {
          depth += 1;
          self.bump();
        }
        TokenKind::RParen => {
          depth -= 1;
          self.bump();
          if depth == 0 {
            return;
          }
        }
        TokenKind::Ident(s) if depth == 1 && directive_head(s) == Some("reg") => {
          let (vec_width, dtype) = self.consume_reg_qualifiers();
          let slots_per_reg = reg_slots_per_var(dtype, vec_width);
          let bit_width = dtype.bit_width().saturating_mul(vec_width);
          if let Some(Token { kind: TokenKind::Ident(reg_name), .. }) = self.peek() {
            if !reg_name.starts_with('.') {
              self.bump();
              reg_decls.insert_exact(0, reg_name, slots_per_reg, bit_width);
              regs.add(dtype, vec_width);
              if let Some(ref mut seeds) = seed_inputs {
                seeds.push(reg_name);
              }
            }
          }
        }
        _ => {
          self.bump();
        }
      }
    }
  }

  fn consume_reg_qualifiers(&mut self) -> (u32, DataType) {
    let mut vec_width = 1u32;
    let mut dtype = DataType::B32;
    let apply_dot = |s: &str, vw: &mut u32, dt: &mut DataType| {
      for part in s.split('.').filter(|p| !p.is_empty()) {
        match part {
          "reg" => {}
          "v2" => *vw = 2,
          "v4" => *vw = 4,
          "v8" => *vw = 8,
          _ => {
            if let Some(parsed) = DataType::parse(part) {
              *dt = parsed;
            }
          }
        }
      }
    };
    if let Some(Token { kind: TokenKind::Ident(first), .. }) = self.bump() {
      apply_dot(first, &mut vec_width, &mut dtype);
    }
    while let Some(Token { kind: TokenKind::Ident(s), .. }) = self.peek() {
      if s.starts_with('.') {
        apply_dot(s, &mut vec_width, &mut dtype);
        self.bump();
      } else {
        break;
      }
    }
    (vec_width, dtype)
  }

  fn parse_reg_decl(&mut self, regs: &mut RegSummary, reg_decls: &mut RegDeclTable<'a>, scope_id: usize) {
    let (vec_width, dtype) = self.consume_reg_qualifiers();
    let slots_per_reg = reg_slots_per_var(dtype, vec_width);
    let bit_width = dtype.bit_width().saturating_mul(vec_width);
    loop {
      match self.peek() {
        None | Some(Token { kind: TokenKind::Semi, .. }) => {
          if self.peek().is_some() {
            self.bump();
          }
          break;
        }
        Some(Token { kind: TokenKind::RBrace, .. }) => break,
        Some(Token { kind: TokenKind::Ident(reg_name), .. }) => {
          self.bump();
          let mut count = 1u32;
          let mut is_param = false;
          if matches!(self.peek().map(|t| t.kind), Some(TokenKind::LAngle)) {
            is_param = true;
            self.bump();
            if let Some(Token { kind: TokenKind::Number(n), .. }) = self.peek() {
              count = parse_ptx_int(n).and_then(|v| u32::try_from(v).ok()).unwrap_or(1);
              self.bump();
            }
            if matches!(self.peek().map(|t| t.kind), Some(TokenKind::RAngle)) {
              self.bump();
            }
          }
          if is_param {
            reg_decls.insert_param(scope_id, reg_name, count, slots_per_reg, bit_width);
          } else {
            reg_decls.insert_exact(scope_id, reg_name, slots_per_reg, bit_width);
          }
          regs.add(dtype, count.saturating_mul(vec_width));
        }
        _ => {
          self.bump();
        }
      }
    }
  }

  fn parse_mem_decl(&mut self) -> Vec<(&'a str, u64, bool)> {
    let mut elem_bytes = 1u64;
    let mut vec_width = 1u64;
    let mut cur_name: Option<&'a str> = None;
    let mut cur_elems = 1u64;
    let mut is_sized_array = false;
    let mut out = Vec::new();

    let apply_mem_dot = |s: &str, elem: &mut u64, vw: &mut u64| -> bool {
      let mut saw_align = false;
      for part in s.split('.').filter(|p| !p.is_empty()) {
        match part {
          "local" | "shared" | "global" | "const" | "tex" | "param" => {}
          "align" => saw_align = true,
          "v2" => *vw = 2,
          "v4" => *vw = 4,
          "v8" => *vw = 8,
          _ => {
            if let Some(dt) = DataType::parse(part) {
              *elem = u64::from(dt.bit_width().div_ceil(8));
            }
          }
        }
      }
      saw_align
    };

    if let Some(Token { kind: TokenKind::Ident(head), .. }) = self.bump() {
      if apply_mem_dot(head, &mut elem_bytes, &mut vec_width)
        && matches!(self.peek().map(|t| t.kind), Some(TokenKind::Number(_)))
      {
        self.bump();
      }
    }

    let flush_var = |out: &mut Vec<(&'a str, u64, bool)>,
                     name: &mut Option<&'a str>,
                     cur: &mut u64,
                     sized: &mut bool,
                     elem: u64,
                     vec_w: u64| {
      if let Some(n) = name.take() {
        let bytes = elem.saturating_mul(vec_w).saturating_mul(*cur);
        out.push((n, bytes, *sized));
        *cur = 1;
        *sized = false;
      }
    };

    while let Some(tok) = self.peek() {
      match tok.kind {
        TokenKind::Semi => {
          self.bump();
          break;
        }
        TokenKind::RBrace => break,
        TokenKind::Comma => {
          flush_var(&mut out, &mut cur_name, &mut cur_elems, &mut is_sized_array, elem_bytes, vec_width);
          self.bump();
        }
        TokenKind::Ident(s) if s.starts_with('.') => {
          self.bump();
          if apply_mem_dot(s, &mut elem_bytes, &mut vec_width)
            && matches!(self.peek().map(|t| t.kind), Some(TokenKind::Number(_)))
          {
            self.bump();
          }
        }
        TokenKind::Ident(s) => {
          if cur_name.is_none() {
            cur_name = Some(s);
          }
          self.bump();
        }
        TokenKind::LBracket => {
          self.bump();
          if matches!(self.peek().map(|t| t.kind), Some(TokenKind::RBracket)) {
            cur_elems = 0;
            is_sized_array = false;
            self.bump();
          } else {
            let mut expr_tokens = Vec::new();
            while let Some(t) = self.bump() {
              if matches!(t.kind, TokenKind::RBracket) {
                break;
              }
              expr_tokens.push(t.kind);
            }
            if let Some(d) = eval_const_dim_expr(&expr_tokens) {
              cur_elems = cur_elems.saturating_mul(d);
              if d > 0 {
                is_sized_array = true;
              }
            }
          }
        }
        TokenKind::Equals => {
          self.bump();
          self.skip_initializer();
        }
        _ => {
          self.bump();
        }
      }
    }
    flush_var(&mut out, &mut cur_name, &mut cur_elems, &mut is_sized_array, elem_bytes, vec_width);
    if out.is_empty() {
      out.push(("<anon>", 0, false));
    }
    out
  }

  fn parse_instruction(
    &mut self,
    reg_decls: &RegDeclTable<'a>,
    scope_parents: &[Option<usize>],
    cur_scope: usize,
  ) -> Option<Instruction<'a>> {
    let start_line = self.peek()?.line;
    let mut predicate = None;
    if matches!(self.peek().map(|t| t.kind), Some(TokenKind::At)) {
      self.bump();
      let negated = if matches!(self.peek().map(|t| t.kind), Some(TokenKind::Bang)) {
        self.bump();
        true
      } else {
        false
      };
      if let Some(Token { kind: TokenKind::Ident(reg), .. }) = self.bump() {
        predicate = Some(Predicate { reg, negated });
      }
    }

    let raw_opcode = match self.peek() {
      Some(Token { kind: TokenKind::Ident(op), .. }) if !op.starts_with('.') => {
        self.bump();
        op
      }
      _ => {
        self.skip_until_semi();
        return None;
      }
    };

    let (opcode, modifiers, state_space, vec_width, dtype) = decode_opcode(raw_opcode);
    let mut operands = Vec::new();

    loop {
      match self.peek() {
        None => break,
        Some(Token { kind: TokenKind::Semi, .. }) => {
          self.bump();
          break;
        }
        Some(Token { kind: TokenKind::RBrace, .. }) => break,
        Some(Token { kind: TokenKind::Comma, .. }) => {
          self.bump();
        }
        _ => {
          if let Some(op) = self.parse_operand(opcode, reg_decls, scope_parents, cur_scope) {
            operands.push(op);
          } else {
            self.bump();
          }
        }
      }
    }

    Some(Instruction {
      line: start_line,
      block_id: 0,
      loop_depth: 0,
      predicate,
      raw_opcode,
      opcode,
      modifiers,
      state_space,
      vec_width,
      dtype,
      operands,
    })
  }

  fn parse_operand(
    &mut self,
    opcode: &'a str,
    reg_decls: &RegDeclTable<'a>,
    scope_parents: &[Option<usize>],
    cur_scope: usize,
  ) -> Option<Operand<'a>> {
    let tok = self.peek()?;
    match tok.kind {
      TokenKind::LBrace => {
        self.bump();
        let mut regs = Vec::new();
        while let Some(t) = self.bump() {
          match t.kind {
            TokenKind::RBrace => break,
            TokenKind::Ident(r) | TokenKind::Number(r) => regs.push(r),
            _ => {}
          }
        }
        // Handle optional predicate dual-output `{r0..r3}|%p0` on `tex`/`suld`/`tld4`.
        if matches!(self.peek().map(|t| t.kind), Some(TokenKind::Pipe)) {
          self.bump();
          if let Some(Token { kind: TokenKind::Ident(pred), .. }) = self.peek() {
            self.bump();
            return Some(Operand::VecPair(regs, pred));
          }
        }
        Some(Operand::Vec(regs))
      }
      TokenKind::LParen if opcode == "call" => {
        self.bump();
        let mut regs = Vec::new();
        let mut depth = 1u32;
        while let Some(t) = self.bump() {
          match t.kind {
            TokenKind::LParen => depth += 1,
            TokenKind::RParen => {
              depth -= 1;
              if depth == 0 {
                break;
              }
            }
            TokenKind::Ident(r)
              if r.starts_with('%') || reg_decls.is_declared(scope_parents, cur_scope, r) =>
            {
              regs.push(r);
            }
            _ => {}
          }
        }
        Some(Operand::ParamList(regs))
      }
      TokenKind::LParen => self.parse_const_operand(),
      TokenKind::LBracket => {
        self.bump();
        let mut base = None;
        let mut regs = Vec::new();
        let mut raw = String::from("[");
        let mut off_tokens: Vec<TokenKind<'a>> = Vec::new();
        let mut seen_base_token = false;
        let mut off_invalid = false;
        let mut brace_depth = 0u32;
        while let Some(t) = self.bump() {
          match t.kind {
            TokenKind::RBracket => {
              raw.push(']');
              break;
            }
            TokenKind::Ident(s) => {
              if s.starts_with('%') || reg_decls.is_declared(scope_parents, cur_scope, s) {
                if brace_depth == 0 && base.is_none() {
                  base = Some(s);
                }
                regs.push(s);
              }
              if brace_depth == 0 {
                if !seen_base_token {
                  seen_base_token = true;
                } else {
                  off_invalid = true;
                }
              }
              raw.push_str(s);
            }
            TokenKind::Plus => {
              if brace_depth == 0 && !off_invalid {
                off_tokens.push(TokenKind::Plus);
              }
              raw.push('+');
            }
            TokenKind::Minus => {
              if brace_depth == 0 && !off_invalid {
                off_tokens.push(TokenKind::Minus);
              }
              raw.push('-');
            }
            TokenKind::Number(n) => {
              if brace_depth == 0 && !off_invalid {
                off_tokens.push(TokenKind::Number(n));
              }
              raw.push_str(n);
            }
            TokenKind::Star => {
              if brace_depth == 0 && !off_invalid {
                off_tokens.push(TokenKind::Star);
              }
              raw.push('*');
            }
            TokenKind::Slash => {
              if brace_depth == 0 && !off_invalid {
                off_tokens.push(TokenKind::Slash);
              }
              raw.push('/');
            }
            TokenKind::LShift => {
              if brace_depth == 0 && !off_invalid {
                off_tokens.push(TokenKind::LShift);
              }
              raw.push_str("<<");
            }
            TokenKind::RShift => {
              if brace_depth == 0 && !off_invalid {
                off_tokens.push(TokenKind::RShift);
              }
              raw.push_str(">>");
            }
            TokenKind::Amp => {
              if brace_depth == 0 && !off_invalid {
                off_tokens.push(TokenKind::Amp);
              }
              raw.push('&');
            }
            TokenKind::Caret => {
              if brace_depth == 0 && !off_invalid {
                off_tokens.push(TokenKind::Caret);
              }
              raw.push('^');
            }
            TokenKind::Pipe => {
              if brace_depth == 0 && !off_invalid {
                off_tokens.push(TokenKind::Pipe);
              }
              raw.push('|');
            }
            TokenKind::Tilde => {
              if brace_depth == 0 && !off_invalid {
                off_tokens.push(TokenKind::Tilde);
              }
              raw.push('~');
            }
            TokenKind::Comma => {
              if brace_depth == 0 {
                off_invalid = true;
              }
              raw.push_str(", ");
            }
            TokenKind::LBrace => {
              brace_depth += 1;
              raw.push('{');
            }
            TokenKind::RBrace => {
              brace_depth = brace_depth.saturating_sub(1);
              raw.push('}');
            }
            TokenKind::LParen => {
              if brace_depth == 0 && !off_invalid {
                off_tokens.push(TokenKind::LParen);
              }
              raw.push('(');
            }
            TokenKind::RParen => {
              if brace_depth == 0 && !off_invalid {
                off_tokens.push(TokenKind::RParen);
              }
              raw.push(')');
            }
            _ => {}
          }
        }
        let offset = if !off_invalid && !off_tokens.is_empty() {
          eval_const_i64_expr(&off_tokens)
        } else {
          None
        };
        Some(Operand::Mem { base, regs, offset, raw })
      }
      TokenKind::Bang => {
        if let Some(Token { kind: TokenKind::Ident(s), .. }) = self.peek_n(1) {
          let is_reg = s.starts_with('%') || reg_decls.is_declared(scope_parents, cur_scope, s);
          if is_reg {
            self.bump();
            self.bump();
            return Some(Operand::NegReg(s));
          }
        }
        None
      }
      TokenKind::Minus | TokenKind::Tilde | TokenKind::Number(_) => self.parse_const_operand(),
      TokenKind::Ident(s) => {
        self.bump();
        if matches!(self.peek().map(|t| t.kind), Some(TokenKind::Pipe)) {
          self.bump();
          if let Some(Token { kind: TokenKind::Ident(rhs), .. }) = self.peek() {
            self.bump();
            return Some(Operand::RegPair(s, rhs));
          }
        }
        let is_reg = s.starts_with('%') || reg_decls.is_declared(scope_parents, cur_scope, s);
        // Handle symbol+offset (`smem_var+16`) or wrapper (`generic(smem_var)+16`) for non-registers.
        if !is_reg && matches!(self.peek().map(|t| t.kind), Some(TokenKind::LParen)) {
          let mut expr = String::from(s);
          expr.push('(');
          self.bump();
          let mut depth = 1u32;
          while let Some(t) = self.bump() {
            match t.kind {
              TokenKind::LParen => {
                depth += 1;
                expr.push('(');
              }
              TokenKind::RParen => {
                depth -= 1;
                expr.push(')');
                if depth == 0 {
                  break;
                }
              }
              TokenKind::Ident(x) | TokenKind::Number(x) => expr.push_str(x),
              TokenKind::Plus => expr.push('+'),
              TokenKind::Minus => expr.push('-'),
              TokenKind::Comma => expr.push_str(", "),
              _ => {}
            }
          }
          while matches!(self.peek().map(|t| t.kind), Some(TokenKind::Plus | TokenKind::Minus))
            && matches!(self.peek_n(1).map(|t| t.kind), Some(TokenKind::Number(_)))
          {
            let op_ch = if matches!(self.bump().unwrap().kind, TokenKind::Plus) { '+' } else { '-' };
            expr.push(op_ch);
            if let Some(Token { kind: TokenKind::Number(n), .. }) = self.bump() {
              expr.push_str(n);
            }
          }
          return Some(Operand::SymExpr(expr));
        }
        if !is_reg
          && matches!(self.peek().map(|t| t.kind), Some(TokenKind::Plus | TokenKind::Minus))
          && matches!(self.peek_n(1).map(|t| t.kind), Some(TokenKind::Number(_)))
        {
          let mut expr = String::from(s);
          while matches!(self.peek().map(|t| t.kind), Some(TokenKind::Plus | TokenKind::Minus))
            && matches!(self.peek_n(1).map(|t| t.kind), Some(TokenKind::Number(_)))
          {
            let op_ch = if matches!(self.bump().unwrap().kind, TokenKind::Plus) { '+' } else { '-' };
            expr.push(op_ch);
            if let Some(Token { kind: TokenKind::Number(n), .. }) = self.bump() {
              expr.push_str(n);
            }
          }
          return Some(Operand::SymExpr(expr));
        }
        if is_reg {
          Some(Operand::Reg(s))
        } else {
          Some(Operand::Ident(s))
        }
      }
      _ => None,
    }
  }

  fn parse_const_operand(&mut self) -> Option<Operand<'a>> {
    // Fast path for single `Number` or `-Number` without trailing binary operators.
    let first = self.peek()?;
    let is_binop = |k: TokenKind<'_>| {
      matches!(
        k,
        TokenKind::Plus
          | TokenKind::Minus
          | TokenKind::Star
          | TokenKind::Slash
          | TokenKind::LShift
          | TokenKind::RShift
          | TokenKind::Amp
          | TokenKind::Caret
          | TokenKind::Pipe
      )
    };
    if let TokenKind::Number(n) = first.kind {
      if !self.peek_n(1).is_some_and(|t| is_binop(t.kind)) {
        self.bump();
        return Some(Operand::Imm(n));
      }
    } else if matches!(first.kind, TokenKind::Minus) {
      if let Some(Token { kind: TokenKind::Number(n), .. }) = self.peek_n(1) {
        if !self.peek_n(2).is_some_and(|t| is_binop(t.kind)) {
          self.bump();
          self.bump();
          return Some(Operand::NegImm(n));
        }
      }
    }

    let mut expr_tokens = Vec::new();
    let mut raw = String::new();
    let mut paren_depth = 0u32;
    while let Some(t) = self.peek() {
      match t.kind {
        TokenKind::Comma | TokenKind::Semi | TokenKind::RBrace if paren_depth == 0 => break,
        TokenKind::LParen => {
          paren_depth += 1;
          raw.push('(');
          expr_tokens.push(t.kind);
          self.bump();
        }
        TokenKind::RParen if paren_depth > 0 => {
          paren_depth -= 1;
          raw.push(')');
          expr_tokens.push(t.kind);
          self.bump();
        }
        TokenKind::Number(n) => {
          raw.push_str(n);
          expr_tokens.push(t.kind);
          self.bump();
        }
        TokenKind::Plus => {
          raw.push('+');
          expr_tokens.push(t.kind);
          self.bump();
        }
        TokenKind::Minus => {
          raw.push('-');
          expr_tokens.push(t.kind);
          self.bump();
        }
        TokenKind::Star => {
          raw.push('*');
          expr_tokens.push(t.kind);
          self.bump();
        }
        TokenKind::Slash => {
          raw.push('/');
          expr_tokens.push(t.kind);
          self.bump();
        }
        TokenKind::LShift => {
          raw.push_str("<<");
          expr_tokens.push(t.kind);
          self.bump();
        }
        TokenKind::RShift => {
          raw.push_str(">>");
          expr_tokens.push(t.kind);
          self.bump();
        }
        TokenKind::Amp => {
          raw.push('&');
          expr_tokens.push(t.kind);
          self.bump();
        }
        TokenKind::Caret => {
          raw.push('^');
          expr_tokens.push(t.kind);
          self.bump();
        }
        TokenKind::Pipe => {
          raw.push('|');
          expr_tokens.push(t.kind);
          self.bump();
        }
        TokenKind::Tilde => {
          raw.push('~');
          expr_tokens.push(t.kind);
          self.bump();
        }
        _ => break,
      }
    }
    if expr_tokens.is_empty() {
      return None;
    }
    if let Some(val) = eval_const_i64_expr(&expr_tokens) {
      Some(Operand::ConstInt(val, raw))
    } else {
      Some(Operand::SymExpr(raw))
    }
  }
}

fn directive_head(s: &str) -> Option<&str> {
  s.strip_prefix('.').and_then(|rest| rest.split('.').next())
}

fn reg_slots_per_var(dtype: DataType, vec_width: u32) -> u32 {
  match dtype.bit_width() {
    1 => 0,
    4 | 8 | 16 | 32 => vec_width,
    64 => vec_width.saturating_mul(2),
    128 => vec_width.saturating_mul(4),
    _ => vec_width,
  }
}

fn decode_opcode(raw: &str) -> (&str, Vec<&str>, StateSpace, u16, Option<DataType>) {
  let mut parts = raw.split('.');
  let opcode = parts.next().unwrap_or(raw);
  let modifiers: Vec<&str> = parts.collect();
  let mut state_space = StateSpace::Generic;
  let mut vec_width = 1u16;
  let mut dtype = None;
  let prefer_first_dtype = matches!(opcode, "cvt" | "mma" | "wgmma" | "tcgen05" | "tcgen06");

  for &m in &modifiers {
    let base = m.split("::").next().unwrap_or(m);
    match base {
      "global" => state_space = StateSpace::Global,
      "shared" => {
        if state_space == StateSpace::Generic {
          state_space = StateSpace::Shared;
        }
      }
      "local" => state_space = StateSpace::Local,
      "param" => state_space = StateSpace::Param,
      "const" => state_space = StateSpace::Const,
      "tensor" if matches!(opcode, "tcgen05" | "tcgen06") => state_space = StateSpace::Tensor,
      "v2" | "x2" => vec_width = 2,
      "v4" | "x4" => vec_width = 4,
      "v8" | "x8" => vec_width = 8,
      "x16" => vec_width = 16,
      "x32" => vec_width = 32,
      "x64" => vec_width = 64,
      "x128" => vec_width = 128,
      _ => {
        if let Some(dt) = DataType::parse(m) {
          if !prefer_first_dtype || dtype.is_none() {
            dtype = Some(dt);
          }
        }
      }
    }
  }

  if state_space == StateSpace::Generic
    && matches!(opcode, "tcgen05" | "tcgen06")
    && modifiers
      .iter()
      .any(|m| matches!(m.split("::").next().unwrap_or(m), "ld" | "st" | "mma" | "cp" | "shift"))
  {
    state_space = StateSpace::Tensor;
  }

  (opcode, modifiers, state_space, vec_width, dtype)
}

/// Evaluates constant integer expressions with C/PTX operator precedence and parentheses.
fn eval_const_dim_expr(tokens: &[TokenKind<'_>]) -> Option<u64> {
  eval_const_i64_expr(tokens).map(|v| v.max(0) as u64)
}

fn eval_const_i64_expr(tokens: &[TokenKind<'_>]) -> Option<i64> {
  struct Expr<'a, 't> {
    toks: &'t [TokenKind<'a>],
    pos: usize,
  }
  impl<'a, 't> Expr<'a, 't> {
    fn peek(&self) -> Option<TokenKind<'a>> {
      self.toks.get(self.pos).copied()
    }
    fn parse_bitor(&mut self) -> Option<i64> {
      let mut lhs = self.parse_bitxor()?;
      while matches!(self.peek(), Some(TokenKind::Pipe)) {
        self.pos += 1;
        lhs |= self.parse_bitxor()?;
      }
      Some(lhs)
    }
    fn parse_bitxor(&mut self) -> Option<i64> {
      let mut lhs = self.parse_bitand()?;
      while matches!(self.peek(), Some(TokenKind::Caret)) {
        self.pos += 1;
        lhs ^= self.parse_bitand()?;
      }
      Some(lhs)
    }
    fn parse_bitand(&mut self) -> Option<i64> {
      let mut lhs = self.parse_shift()?;
      while matches!(self.peek(), Some(TokenKind::Amp)) {
        self.pos += 1;
        lhs &= self.parse_shift()?;
      }
      Some(lhs)
    }
    fn parse_shift(&mut self) -> Option<i64> {
      let mut lhs = self.parse_add()?;
      while let Some(op @ (TokenKind::LShift | TokenKind::RShift)) = self.peek() {
        self.pos += 1;
        let sh = self.parse_add()?.clamp(0, 63) as u32;
        lhs = match op {
          TokenKind::LShift => lhs.wrapping_shl(sh),
          TokenKind::RShift => lhs.wrapping_shr(sh),
          _ => unreachable!(),
        };
      }
      Some(lhs)
    }
    fn parse_add(&mut self) -> Option<i64> {
      let mut lhs = self.parse_mul()?;
      while let Some(op @ (TokenKind::Plus | TokenKind::Minus)) = self.peek() {
        self.pos += 1;
        let rhs = self.parse_mul()?;
        lhs = match op {
          TokenKind::Plus => lhs.saturating_add(rhs),
          TokenKind::Minus => lhs.saturating_sub(rhs),
          _ => unreachable!(),
        };
      }
      Some(lhs)
    }
    fn parse_mul(&mut self) -> Option<i64> {
      let mut lhs = self.parse_unary()?;
      while let Some(op @ (TokenKind::Star | TokenKind::Slash)) = self.peek() {
        self.pos += 1;
        let rhs = self.parse_unary()?;
        lhs = match op {
          TokenKind::Star => lhs.saturating_mul(rhs),
          TokenKind::Slash => lhs.checked_div(rhs).unwrap_or(0),
          _ => unreachable!(),
        };
      }
      Some(lhs)
    }
    fn parse_unary(&mut self) -> Option<i64> {
      match self.peek()? {
        TokenKind::Plus => {
          self.pos += 1;
          self.parse_unary()
        }
        TokenKind::Minus => {
          self.pos += 1;
          self.parse_unary().map(i64::saturating_neg)
        }
        TokenKind::Tilde => {
          self.pos += 1;
          self.parse_unary().map(|v| !v)
        }
        TokenKind::LParen => {
          self.pos += 1;
          let v = self.parse_bitor()?;
          if !matches!(self.peek(), Some(TokenKind::RParen)) {
            return None;
          }
          self.pos += 1;
          Some(v)
        }
        TokenKind::Number(n) => {
          self.pos += 1;
          parse_ptx_int(n)
        }
        _ => None,
      }
    }
  }
  if tokens.is_empty() {
    return None;
  }
  let mut e = Expr { toks: tokens, pos: 0 };
  let val = e.parse_bitor()?;
  (e.pos == tokens.len()).then_some(val)
}
