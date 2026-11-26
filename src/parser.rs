use std::collections::HashMap;

use crate::cfg::{build_cfg_and_loops, compute_max_live_32bit_regs};
use crate::ir::{
  parse_ptx_int, Arch, DataType, Instruction, KernelCaps, KernelDirectives, KernelIr, LocalDecl,
  Operand, Predicate, PtxModule, RegSummary, StateSpace,
};
use crate::lexer::{tokenize, LexError, Token, TokenKind};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
  pub line: usize,
  pub message: String,
}

impl std::fmt::Display for ParseError {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    write!(f, "PTX parse error at line {}: {}", self.line, self.message)
  }
}

impl std::error::Error for ParseError {}

impl From<LexError> for ParseError {
  fn from(e: LexError) -> Self {
    Self { line: e.line, message: e.message }
  }
}

pub fn parse_ptx(src: &str) -> Result<PtxModule<'_>, ParseError> {
  let tokens = tokenize(src)?;
  let mut p = Parser { tokens: &tokens, pos: 0 };
  p.parse_module()
}

struct Parser<'a, 't> {
  tokens: &'t [Token<'a>],
  pos: usize,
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
    self.bump(); // consume .section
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

  fn skip_directive_line(&mut self, dir_line: usize) {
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
    let mut target = None;
    let mut address_size = None;
    let mut global_shared_bytes = 0u64;
    let mut kernels = Vec::new();

    while let Some(tok) = self.peek() {
      match tok.kind {
        TokenKind::Ident(".version") => {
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
          self.bump();
          if let Some(Token { kind: TokenKind::Ident(t), .. }) = self.bump() {
            target = Some(t);
          }
          while matches!(self.peek().map(|t| t.kind), Some(TokenKind::Comma)) {
            self.bump();
            self.bump();
          }
        }
        TokenKind::Ident(".address_size") => {
          self.bump();
          if let Some(Token { kind: TokenKind::Number(n), .. }) = self.bump() {
            address_size = n.parse::<u32>().ok();
          }
        }
        TokenKind::Ident(".visible")
        | TokenKind::Ident(".weak")
        | TokenKind::Ident(".extern")
        | TokenKind::Ident(".common") => {
          self.bump();
        }
        TokenKind::Ident(".entry") => {
          if let Some(kernel) = self.parse_kernel(true)? {
            kernels.push(kernel);
          }
        }
        TokenKind::Ident(".func") => {
          if let Some(kernel) = self.parse_kernel(false)? {
            kernels.push(kernel);
          }
        }
        TokenKind::Ident(".shared") => {
          let (_, bytes) = self.parse_mem_decl();
          global_shared_bytes = global_shared_bytes.saturating_add(bytes);
        }
        TokenKind::Ident(".global") | TokenKind::Ident(".const") | TokenKind::Ident(".tex") => {
          self.bump();
          self.skip_until_semi();
        }
        TokenKind::Ident(".section") => {
          self.skip_section();
        }
        TokenKind::Ident(".file") | TokenKind::Ident(".loc") => {
          self.skip_directive_line(tok.line);
        }
        _ => {
          self.bump();
        }
      }
    }

    let arch = target.and_then(Arch::parse).unwrap_or_default();
    Ok(PtxModule { version, target, arch, address_size, global_shared_bytes, kernels })
  }

  fn parse_kernel(&mut self, is_entry: bool) -> Result<Option<KernelIr<'a>>, ParseError> {
    let start_tok = self.bump().unwrap();
    let start_line = start_tok.line;

    if matches!(self.peek().map(|t| t.kind), Some(TokenKind::LParen)) {
      self.skip_balanced_parens();
    }

    let name = match self.bump() {
      Some(Token { kind: TokenKind::Ident(n), .. }) => n,
      _ => return Ok(None),
    };

    if matches!(self.peek().map(|t| t.kind), Some(TokenKind::LParen)) {
      self.skip_balanced_parens();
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
        _ => {
          self.bump();
        }
      }
    }

    self.bump(); // consume '{'
    let mut regs = RegSummary::default();
    let mut reg_widths: HashMap<&'a str, u32> = HashMap::new();
    let mut local_decls = Vec::new();
    let mut shared_bytes = 0u64;
    let mut items = Vec::new();
    let mut branch_targets: HashMap<(usize, &'a str), Vec<&'a str>> = HashMap::new();

    // Lexical scope tree: scope 0 is the root kernel body.
    let mut scope_parents: Vec<Option<usize>> = vec![None];
    let mut scope_stack: Vec<usize> = vec![0];

    while let Some(tok) = self.peek() {
      let cur_scope = *scope_stack.last().unwrap_or(&0);
      match tok.kind {
        TokenKind::LBrace => {
          self.bump();
          let new_scope = scope_parents.len();
          scope_parents.push(Some(cur_scope));
          scope_stack.push(new_scope);
        }
        TokenKind::RBrace => {
          self.bump();
          scope_stack.pop();
          if scope_stack.is_empty() {
            break;
          }
        }
        TokenKind::Semi => {
          self.bump();
        }
        TokenKind::Ident(".extern") | TokenKind::Ident(".visible") | TokenKind::Ident(".weak") => {
          self.bump();
        }
        TokenKind::Ident(".reg") => {
          self.parse_reg_decl(&mut regs, &mut reg_widths);
        }
        TokenKind::Ident(".local") => {
          let decl_line = tok.line;
          let (decl_name, bytes) = self.parse_mem_decl();
          local_decls.push(LocalDecl { name: decl_name, bytes, line: decl_line });
        }
        TokenKind::Ident(".shared") => {
          let (_, bytes) = self.parse_mem_decl();
          shared_bytes = shared_bytes.saturating_add(bytes);
        }
        TokenKind::Ident(".loc") | TokenKind::Ident(".file") => {
          self.skip_directive_line(tok.line);
        }
        TokenKind::Ident(".pragma")
        | TokenKind::Ident(".param")
        | TokenKind::Ident(".const")
        | TokenKind::Ident(".global")
        | TokenKind::Ident(".callprototype")
        | TokenKind::Ident(".calltargets")
        | TokenKind::Ident(".branchtargets") => {
          self.bump();
          self.skip_until_semi();
        }
        TokenKind::Ident(lbl)
          if matches!(self.peek_n(1).map(|t| t.kind), Some(TokenKind::Colon)) =>
        {
          self.bump();
          self.bump();
          // Handle `label: .branchtargets t1, t2, ...;` and `label: .callprototype ...;`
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
          if let Some(inst) = self.parse_instruction() {
            items.push(BodyItem::Inst { inst, scope_id: cur_scope });
          }
        }
        _ => {
          self.bump();
        }
      }
    }

    let (instructions, blocks, loops) = build_cfg_and_loops(items, &scope_parents, &branch_targets);
    let max_live_32bit_regs = compute_max_live_32bit_regs(&instructions, &blocks, &reg_widths);
    let mut caps = KernelCaps::default();
    for b in &blocks {
      caps.max_loop_depth = caps.max_loop_depth.max(b.loop_depth);
    }
    for inst in &instructions {
      if inst.opcode == "mma" {
        caps.has_mma = true;
      } else if inst.opcode == "wgmma" && inst.has_mod("mma_async") {
        caps.has_wgmma = true;
      } else if matches!(inst.opcode, "tcgen05" | "tcgen06") && inst.has_mod("mma") {
        caps.has_tcgen05 = true;
      } else if inst.is_tma() {
        caps.has_tma = true;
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

    Ok(Some(KernelIr {
      name,
      is_entry,
      line: start_line,
      directives,
      regs,
      max_live_32bit_regs,
      local_decls,
      shared_bytes,
      instructions,
      blocks,
      loops,
      caps,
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
        n.parse::<u32>().ok()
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

  fn parse_reg_decl(&mut self, regs: &mut RegSummary, reg_widths: &mut HashMap<&'a str, u32>) {
    self.bump(); // consume .reg
    let mut vec_width = 1u32;
    let mut dtype = DataType::B32;
    while let Some(Token { kind: TokenKind::Ident(s), .. }) = self.peek() {
      if let Some(rest) = s.strip_prefix('.') {
        match rest {
          "v2" => vec_width = 2,
          "v4" => vec_width = 4,
          "v8" => vec_width = 8,
          _ => {
            if let Some(dt) = DataType::parse(rest) {
              dtype = dt;
            }
          }
        }
        self.bump();
      } else {
        break;
      }
    }
    let slots_per_reg = match dtype.bit_width() {
      1 => 0,
      8 | 16 | 32 => vec_width,
      64 => vec_width.saturating_mul(2),
      128 => vec_width.saturating_mul(4),
      _ => vec_width,
    };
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
          reg_widths.insert(reg_name, slots_per_reg);
          let mut count = 1u32;
          if matches!(self.peek().map(|t| t.kind), Some(TokenKind::LAngle)) {
            self.bump();
            if let Some(Token { kind: TokenKind::Number(n), .. }) = self.peek() {
              count = n.parse::<u32>().unwrap_or(1);
              self.bump();
            }
            if matches!(self.peek().map(|t| t.kind), Some(TokenKind::RAngle)) {
              self.bump();
            }
          }
          regs.add(dtype, count.saturating_mul(vec_width));
        }
        _ => {
          self.bump();
        }
      }
    }
  }

  fn parse_mem_decl(&mut self) -> (&'a str, u64) {
    self.bump(); // consume .local or .shared
    let mut elem_bytes = 1u64;
    let mut vec_width = 1u64;
    let mut first_name: Option<&'a str> = None;
    let mut total_bytes = 0u64;
    let mut cur_elems = 1u64;
    let mut have_var = false;

    let flush_var = |total: &mut u64, have: &mut bool, cur: &mut u64, elem: u64, vec_w: u64| {
      if *have {
        *total = total.saturating_add(elem.saturating_mul(vec_w).saturating_mul(*cur));
        *cur = 1;
        *have = false;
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
          flush_var(&mut total_bytes, &mut have_var, &mut cur_elems, elem_bytes, vec_width);
          self.bump();
        }
        TokenKind::Ident(".align") => {
          self.bump();
          self.bump();
        }
        TokenKind::Ident(s) if s.starts_with('.') => {
          let rest = &s[1..];
          match rest {
            "v2" => vec_width = 2,
            "v4" => vec_width = 4,
            "v8" => vec_width = 8,
            _ => {
              if let Some(dt) = DataType::parse(rest) {
                elem_bytes = u64::from(dt.bit_width().div_ceil(8));
              }
            }
          }
          self.bump();
        }
        TokenKind::Ident(s) => {
          if first_name.is_none() {
            first_name = Some(s);
          }
          have_var = true;
          self.bump();
        }
        TokenKind::LBracket => {
          self.bump();
          if matches!(self.peek().map(|t| t.kind), Some(TokenKind::RBracket)) {
            // Unsized `.extern .shared .b8 buf[];` has 0 static bytes.
            cur_elems = 0;
            self.bump();
          } else {
            if let Some(Token { kind: TokenKind::Number(n), .. }) = self.peek() {
              if let Some(v) = parse_ptx_int(n) {
                cur_elems = cur_elems.saturating_mul(v.max(0) as u64);
              }
              self.bump();
            }
            while let Some(t) = self.bump() {
              if matches!(t.kind, TokenKind::RBracket) {
                break;
              }
            }
          }
        }
        TokenKind::Equals => {
          flush_var(&mut total_bytes, &mut have_var, &mut cur_elems, elem_bytes, vec_width);
          self.skip_until_semi();
          break;
        }
        _ => {
          self.bump();
        }
      }
    }
    flush_var(&mut total_bytes, &mut have_var, &mut cur_elems, elem_bytes, vec_width);
    (first_name.unwrap_or("<anon>"), total_bytes)
  }

  fn parse_instruction(&mut self) -> Option<Instruction<'a>> {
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
          if let Some(op) = self.parse_operand() {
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

  fn parse_operand(&mut self) -> Option<Operand<'a>> {
    let tok = self.peek()?;
    match tok.kind {
      TokenKind::LBrace => {
        self.bump();
        let mut regs = Vec::new();
        while let Some(t) = self.bump() {
          match t.kind {
            TokenKind::RBrace => break,
            TokenKind::Ident(r) => regs.push(r),
            _ => {}
          }
        }
        Some(Operand::Vec(regs))
      }
      TokenKind::LBracket => {
        self.bump();
        let mut base = None;
        let mut offset = None;
        let mut raw = String::from("[");
        let mut sign = 1i64;
        while let Some(t) = self.bump() {
          match t.kind {
            TokenKind::RBracket => {
              raw.push(']');
              break;
            }
            TokenKind::Ident(s) => {
              if base.is_none() && s.starts_with('%') {
                base = Some(s);
              }
              raw.push_str(s);
            }
            TokenKind::Plus => {
              sign = 1;
              raw.push('+');
            }
            TokenKind::Minus => {
              sign = -1;
              raw.push('-');
            }
            TokenKind::Number(n) => {
              if let Some(v) = parse_ptx_int(n) {
                offset = Some(v.saturating_mul(sign));
              }
              raw.push_str(n);
            }
            TokenKind::Comma => raw.push_str(", "),
            TokenKind::LBrace => raw.push('{'),
            TokenKind::RBrace => raw.push('}'),
            _ => {}
          }
        }
        Some(Operand::Mem { base, offset, raw })
      }
      TokenKind::Minus => {
        self.bump();
        if let Some(Token { kind: TokenKind::Number(n), .. }) = self.peek() {
          self.bump();
          Some(Operand::NegImm(n))
        } else {
          Some(Operand::Imm("-"))
        }
      }
      TokenKind::Number(n) => {
        self.bump();
        Some(Operand::Imm(n))
      }
      TokenKind::Ident(s) => {
        self.bump();
        if matches!(self.peek().map(|t| t.kind), Some(TokenKind::Pipe)) {
          self.bump();
          if let Some(Token { kind: TokenKind::Ident(rhs), .. }) = self.peek() {
            self.bump();
            return Some(Operand::RegPair(s, rhs));
          }
        }
        if s.starts_with('%') {
          Some(Operand::Reg(s))
        } else {
          Some(Operand::Ident(s))
        }
      }
      TokenKind::LParen => {
        self.skip_balanced_parens();
        Some(Operand::Ident("(...)"))
      }
      _ => None,
    }
  }
}

fn decode_opcode(raw: &str) -> (&str, Vec<&str>, StateSpace, u8, Option<DataType>) {
  let mut parts = raw.split('.');
  let opcode = parts.next().unwrap_or(raw);
  let modifiers: Vec<&str> = parts.collect();
  let mut state_space = StateSpace::Generic;
  let mut vec_width = 1u8;
  let mut dtype = None;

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
      "tensor" => state_space = StateSpace::Tensor,
      "v2" | "x2" => vec_width = 2,
      "v4" | "x4" => vec_width = 4,
      "v8" => vec_width = 8,
      _ => {
        if let Some(dt) = DataType::parse(m) {
          dtype = Some(dt);
        }
      }
    }
  }

  (opcode, modifiers, state_space, vec_width, dtype)
}
