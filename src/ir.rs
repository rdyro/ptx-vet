use std::collections::BTreeSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Arch {
  pub sm: u32,
  pub suffix: Option<char>, // e.g. Some('a') for sm_90a/sm_100a/sm_120a, Some('f') for sm_100f
}

impl Arch {
  pub fn parse(s: &str) -> Option<Self> {
    let trimmed = s.trim();
    let rest = trimmed.strip_prefix("sm_").or_else(|| trimmed.strip_prefix("compute_"))?;
    let (digits, suffix) = if let Some(d) = rest.strip_suffix('a') {
      (d, Some('a'))
    } else if let Some(d) = rest.strip_suffix('f') {
      (d, Some('f'))
    } else {
      (rest, None)
    };
    let sm = digits.parse::<u32>().ok()?;
    Some(Self { sm, suffix })
  }

  pub fn is_accelerated(self) -> bool {
    matches!(self.suffix, Some('a' | 'f'))
  }

  pub fn has_cp_async(self) -> bool {
    self.sm >= 80
  }

  pub fn has_stmatrix(self) -> bool {
    self.sm >= 90
  }

  pub fn has_tma(self) -> bool {
    self.sm >= 90
  }

  pub fn has_wgmma(self) -> bool {
    self.sm == 90 && self.is_accelerated()
  }

  pub fn has_tcgen05(self) -> bool {
    self.sm >= 100 && self.sm < 120 && self.is_accelerated()
  }

  pub fn label(self) -> String {
    match self.suffix {
      Some(c) => format!("sm_{}{c}", self.sm),
      None => format!("sm_{}", self.sm),
    }
  }
}

impl Default for Arch {
  fn default() -> Self {
    Self { sm: 90, suffix: Some('a') }
  }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StateSpace {
  Global,
  Shared,
  Local,
  Param,
  Const,
  Tensor,
  Generic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataType {
  Pred,
  B8,
  B16,
  B32,
  B64,
  B128,
  U8,
  U16,
  U32,
  U64,
  S8,
  S16,
  S32,
  S64,
  F16,
  F16x2,
  Bf16,
  Bf16x2,
  F32,
  F32x2,
  F64,
  Tf32,
  E4m3,
  E4m3x2,
  E4m3x4,
  E5m2,
  E5m2x2,
  E5m2x4,
  Other,
}

impl DataType {
  pub fn parse(s: &str) -> Option<Self> {
    let base = s.split("::").next().unwrap_or(s);
    match base {
      "pred" => Some(Self::Pred),
      "b8" => Some(Self::B8),
      "b16" => Some(Self::B16),
      "b32" => Some(Self::B32),
      "b64" => Some(Self::B64),
      "b128" => Some(Self::B128),
      "u8" => Some(Self::U8),
      "u16" => Some(Self::U16),
      "u32" => Some(Self::U32),
      "u64" => Some(Self::U64),
      "s8" => Some(Self::S8),
      "s16" => Some(Self::S16),
      "s32" => Some(Self::S32),
      "s64" => Some(Self::S64),
      "f16" => Some(Self::F16),
      "f16x2" => Some(Self::F16x2),
      "bf16" => Some(Self::Bf16),
      "bf16x2" => Some(Self::Bf16x2),
      "f32" => Some(Self::F32),
      "f32x2" => Some(Self::F32x2),
      "f64" => Some(Self::F64),
      "tf32" => Some(Self::Tf32),
      "e4m3" => Some(Self::E4m3),
      "e4m3x2" => Some(Self::E4m3x2),
      "e4m3x4" => Some(Self::E4m3x4),
      "e5m2" => Some(Self::E5m2),
      "e5m2x2" => Some(Self::E5m2x2),
      "e5m2x4" => Some(Self::E5m2x4),
      _ => None,
    }
  }

  pub fn bit_width(self) -> u32 {
    match self {
      Self::Pred => 1,
      Self::B8 | Self::U8 | Self::S8 | Self::E4m3 | Self::E5m2 => 8,
      Self::B16 | Self::U16 | Self::S16 | Self::F16 | Self::Bf16 | Self::E4m3x2 | Self::E5m2x2 => 16,
      Self::B32
      | Self::U32
      | Self::S32
      | Self::F32
      | Self::Tf32
      | Self::F16x2
      | Self::Bf16x2
      | Self::E4m3x4
      | Self::E5m2x4 => 32,
      Self::B64 | Self::U64 | Self::S64 | Self::F64 | Self::F32x2 => 64,
      Self::B128 => 128,
      Self::Other => 32,
    }
  }

  pub fn is_int(self) -> bool {
    matches!(self, Self::U8 | Self::U16 | Self::U32 | Self::U64 | Self::S8 | Self::S16 | Self::S32 | Self::S64)
  }
}

#[derive(Debug, Clone, Default)]
pub struct RegSummary {
  pub pred: u32,
  pub b16: u32,
  pub b32: u32,
  pub b64: u32,
  pub b128: u32,
}

impl RegSummary {
  pub fn add(&mut self, dtype: DataType, count: u32) {
    match dtype.bit_width() {
      1 => self.pred = self.pred.saturating_add(count),
      8 | 16 => self.b16 = self.b16.saturating_add(count),
      32 => self.b32 = self.b32.saturating_add(count),
      64 => self.b64 = self.b64.saturating_add(count),
      128 => self.b128 = self.b128.saturating_add(count),
      _ => self.b32 = self.b32.saturating_add(count),
    }
  }

  /// Total virtual 32-bit register slots declared in PTX (64-bit counts as 2, 128-bit as 4).
  pub fn virtual_32bit_slots(&self) -> u32 {
    self
      .b16
      .div_ceil(2)
      .saturating_add(self.b32)
      .saturating_add(self.b64.saturating_mul(2))
      .saturating_add(self.b128.saturating_mul(4))
  }
}

#[derive(Debug, Clone, Default)]
pub struct KernelDirectives {
  pub maxnreg: Option<u32>,
  pub reqntid: Option<[u32; 3]>,
  pub maxntid: Option<[u32; 3]>,
  pub minnctapersm: Option<u32>,
}

impl KernelDirectives {
  pub fn threads_per_cta(&self) -> Option<u32> {
    let dims = self.reqntid.or(self.maxntid)?;
    Some(dims[0].saturating_mul(dims[1]).saturating_mul(dims[2]))
  }
}

#[derive(Debug, Clone)]
pub struct LocalDecl<'a> {
  pub name: &'a str,
  pub bytes: u64,
  pub line: usize,
}

#[derive(Debug, Clone)]
pub struct Predicate<'a> {
  pub reg: &'a str,
  pub negated: bool,
}

#[derive(Debug, Clone)]
pub enum Operand<'a> {
  Reg(&'a str),
  RegPair(&'a str, &'a str),
  Vec(Vec<&'a str>),
  Mem { base: Option<&'a str>, offset: Option<i64>, raw: String },
  Imm(&'a str),
  NegImm(&'a str),
  Ident(&'a str),
}

impl<'a> Operand<'a> {
  pub fn regs(&self) -> Vec<&'a str> {
    match self {
      Operand::Reg(r) if *r != "_" => vec![*r],
      Operand::RegPair(a, b) => [*a, *b].into_iter().filter(|r| *r != "_").collect(),
      Operand::Vec(v) => v.iter().copied().filter(|r| *r != "_").collect(),
      Operand::Mem { base: Some(r), .. } if *r != "_" => vec![*r],
      _ => Vec::new(),
    }
  }

  pub fn as_i64(&self) -> Option<i64> {
    match self {
      Operand::Imm(s) => parse_ptx_int(s),
      Operand::NegImm(s) => parse_ptx_int(s).map(|v| v.saturating_neg()),
      _ => None,
    }
  }
}

pub fn parse_ptx_int(s: &str) -> Option<i64> {
  let s = s.trim();
  if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
    let clean = hex.trim_end_matches(['U', 'u']);
    u64::from_str_radix(clean, 16).ok().map(|v| v as i64)
  } else {
    let clean = s.trim_end_matches(['U', 'u']);
    clean.parse::<i64>().ok().or_else(|| clean.parse::<u64>().ok().map(|v| v as i64))
  }
}

#[derive(Debug, Clone)]
pub struct Instruction<'a> {
  pub line: usize,
  pub block_id: usize,
  pub loop_depth: u32,
  pub predicate: Option<Predicate<'a>>,
  pub raw_opcode: &'a str,
  pub opcode: &'a str,
  pub modifiers: Vec<&'a str>,
  pub state_space: StateSpace,
  pub vec_width: u8,
  pub dtype: Option<DataType>,
  pub operands: Vec<Operand<'a>>,
}

impl<'a> Instruction<'a> {
  pub fn has_mod(&self, m: &str) -> bool {
    self
      .modifiers
      .iter()
      .any(|x| *x == m || x.strip_prefix(m).is_some_and(|rest| rest.starts_with("::")))
  }

  pub fn has_exact_mod(&self, m: &str) -> bool {
    self.modifiers.contains(&m)
  }

  pub fn transfer_bits(&self) -> u32 {
    let elem = self.dtype.map_or(32, DataType::bit_width);
    elem.saturating_mul(u32::from(self.vec_width.max(1)))
  }

  pub fn is_terminator(&self) -> bool {
    matches!(self.opcode, "bra" | "brx" | "ret" | "exit" | "trap")
  }

  pub fn is_unconditional_terminator(&self) -> bool {
    self.predicate.is_none() && self.is_terminator()
  }

  pub fn branch_target(&self) -> Option<&'a str> {
    if self.opcode != "bra" {
      return None;
    }
    match self.operands.first()? {
      Operand::Ident(lbl) => Some(*lbl),
      _ => None,
    }
  }

  pub fn brx_target_list(&self) -> Option<&'a str> {
    if self.opcode != "brx" {
      return None;
    }
    self.operands.iter().rev().find_map(|op| match op {
      Operand::Ident(lbl) => Some(*lbl),
      _ => None,
    })
  }

  pub fn is_tensor_core(&self) -> bool {
    self.opcode == "mma"
      || (self.opcode == "wgmma" && self.has_mod("mma_async"))
      || (self.opcode == "tcgen05" && self.has_mod("mma"))
  }

  pub fn is_tma(&self) -> bool {
    self.opcode == "cp"
      && self.has_mod("async")
      && self.has_mod("bulk")
      && !self.has_mod("prefetch")
  }

  /// True for TMA global -> shared loads (destination `.shared*` appears before source `.global`).
  pub fn is_tma_gmem_to_smem(&self) -> bool {
    if !self.is_tma() {
      return false;
    }
    let shared_pos = self.modifiers.iter().position(|m| m.split("::").next() == Some("shared"));
    let global_pos = self.modifiers.iter().position(|m| m.split("::").next() == Some("global"));
    matches!((shared_pos, global_pos), (Some(s), Some(g)) if s < g)
  }

  pub fn is_cp_async(&self) -> bool {
    self.opcode == "cp"
      && self.has_mod("async")
      && !self.has_mod("bulk")
      && !self.has_mod("commit_group")
      && !self.has_mod("wait_group")
      && !self.has_mod("wait_all")
      && !self.has_mod("mbarrier")
  }

  pub fn dst_regs(&self) -> Vec<&'a str> {
    if matches!(
      self.opcode,
      "st" | "bra" | "brx" | "bar" | "barrier" | "fence" | "ret" | "exit" | "cp" | "wgmma" | "tcgen05" | "mbarrier" | "red"
    ) {
      return Vec::new();
    }
    match self.operands.first() {
      Some(Operand::Mem { .. }) | None => Vec::new(),
      Some(op) => op.regs(),
    }
  }

  pub fn src_regs(&self) -> Vec<&'a str> {
    let mut out = Vec::new();
    if let Some(p) = &self.predicate {
      if p.reg != "_" {
        out.push(p.reg);
      }
    }
    let first_is_dst = !matches!(
      self.opcode,
      "st" | "bra" | "brx" | "bar" | "barrier" | "fence" | "ret" | "exit" | "cp" | "wgmma" | "tcgen05" | "mbarrier" | "red"
    ) && !matches!(self.operands.first(), Some(Operand::Mem { .. }));
    let start = usize::from(first_is_dst);
    for op in self.operands.iter().skip(start) {
      out.extend(op.regs());
    }
    out
  }

  pub fn format_short(&self) -> String {
    let mut out = String::new();
    if let Some(p) = &self.predicate {
      out.push('@');
      if p.negated {
        out.push('!');
      }
      out.push_str(p.reg);
      out.push(' ');
    }
    out.push_str(self.raw_opcode);
    if !self.operands.is_empty() {
      out.push(' ');
      for (idx, op) in self.operands.iter().enumerate() {
        if idx > 0 {
          out.push_str(", ");
        }
        match op {
          Operand::Reg(r) | Operand::Imm(r) | Operand::Ident(r) => out.push_str(r),
          Operand::NegImm(r) => {
            out.push('-');
            out.push_str(r);
          }
          Operand::RegPair(a, b) => {
            out.push_str(a);
            out.push('|');
            out.push_str(b);
          }
          Operand::Vec(v) => {
            out.push('{');
            for (i, r) in v.iter().enumerate() {
              if i > 0 {
                out.push_str(", ");
              }
              out.push_str(r);
            }
            out.push('}');
          }
          Operand::Mem { raw, .. } => out.push_str(raw),
        }
      }
    }
    out
  }
}

#[derive(Debug, Clone)]
pub struct BasicBlock<'a> {
  pub id: usize,
  pub label: Option<&'a str>,
  pub inst_range: std::ops::Range<usize>,
  pub succs: Vec<usize>,
  pub preds: Vec<usize>,
  pub loop_depth: u32,
}

#[derive(Debug, Clone)]
pub struct NaturalLoop {
  pub header: usize,
  pub body: BTreeSet<usize>,
  pub depth: u32,
  pub back_edge_line: usize,
}

#[derive(Debug, Clone, Default)]
pub struct KernelCaps {
  pub has_mma: bool,
  pub has_wgmma: bool,
  pub has_tcgen05: bool,
  pub has_tma: bool,
  pub has_cp_async: bool,
  pub has_ldmatrix: bool,
  pub has_stmatrix: bool,
  pub has_setmaxnreg: bool,
  pub max_loop_depth: u32,
}

impl KernelCaps {
  pub fn has_any_tensor_core(&self) -> bool {
    self.has_mma || self.has_wgmma || self.has_tcgen05
  }
}

#[derive(Debug, Clone)]
pub struct KernelIr<'a> {
  pub name: &'a str,
  pub is_entry: bool,
  pub line: usize,
  pub directives: KernelDirectives,
  pub regs: RegSummary,
  pub max_live_32bit_regs: u32,
  pub local_decls: Vec<LocalDecl<'a>>,
  pub shared_bytes: u64,
  pub instructions: Vec<Instruction<'a>>,
  pub blocks: Vec<BasicBlock<'a>>,
  pub loops: Vec<NaturalLoop>,
  pub caps: KernelCaps,
}

#[derive(Debug, Clone)]
pub struct PtxModule<'a> {
  pub version: Option<(u32, u32)>,
  pub target: Option<&'a str>,
  pub arch: Arch,
  pub address_size: Option<u32>,
  pub global_shared_bytes: u64,
  pub kernels: Vec<KernelIr<'a>>,
}
