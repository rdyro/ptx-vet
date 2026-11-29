use std::collections::{BTreeSet, HashMap};
use std::hash::{BuildHasherDefault, Hasher};

/// Fast non-cryptographic FxHash for internal register/label tables (zero external crates).
#[derive(Default)]
pub struct FxHasher(u64);

impl Hasher for FxHasher {
  #[inline]
  fn finish(&self) -> u64 {
    self.0
  }

  #[inline]
  fn write(&mut self, bytes: &[u8]) {
    let mut h = self.0;
    let mut chunks = bytes.chunks_exact(8);
    for c in chunks.by_ref() {
      let w = u64::from_ne_bytes(c.try_into().unwrap());
      h = (h.rotate_left(5) ^ w).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
      let mut tail = 0u64;
      for (i, &b) in rem.iter().enumerate() {
        tail |= u64::from(b) << (i * 8);
      }
      h = (h.rotate_left(5) ^ tail).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    self.0 = h;
  }

  #[inline]
  fn write_usize(&mut self, i: usize) {
    self.0 = (self.0.rotate_left(5) ^ (i as u64)).wrapping_mul(0x517c_c1b7_2722_0a95);
  }
}

pub type FastHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuGen {
  Turing,            // sm_75
  Ampere,            // sm_80 (A100), sm_86, sm_87 (Orin), sm_88
  Ada,               // sm_89 (RTX 40xx / L4 / L40S)
  Hopper,            // sm_90 / sm_90a (H100 / H200 / GH200)
  BlackwellDc,       // sm_100 (B100/B200), sm_103 (B300), sm_110 (Thor)
  BlackwellConsumer, // sm_120 (RTX 50xx / PRO 6000), sm_121 (GB10 Spark)
  Rubin,             // sm_107 (VR200 / Vera Rubin), sm_130+ (future Rubin)
}

impl GpuGen {
  pub fn as_str(self) -> &'static str {
    match self {
      Self::Turing => "turing",
      Self::Ampere => "ampere",
      Self::Ada => "ada",
      Self::Hopper => "hopper",
      Self::BlackwellDc => "blackwell-dc",
      Self::BlackwellConsumer => "blackwell-consumer",
      Self::Rubin => "rubin",
    }
  }

  pub fn parse(s: &str) -> Option<Self> {
    match s.trim().to_ascii_lowercase().as_str() {
      "turing" => Some(Self::Turing),
      "ampere" => Some(Self::Ampere),
      "ada" | "ada-lovelace" => Some(Self::Ada),
      "hopper" => Some(Self::Hopper),
      "blackwell-dc" | "blackwell" => Some(Self::BlackwellDc),
      "blackwell-consumer" | "blackwell-geforce" => Some(Self::BlackwellConsumer),
      "rubin" => Some(Self::Rubin),
      _ => None,
    }
  }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Arch {
  pub sm: u32,
  pub suffix: Option<char>, // Some('a') for arch-specific (sm_90a), Some('f') for family (sm_100f)
}

impl Arch {
  pub fn parse(s: &str) -> Option<Self> {
    let lower = s.trim().to_ascii_lowercase();
    match lower.as_str() {
      "a100" | "ampere" => return Some(Self { sm: 80, suffix: None }),
      "rtx30" | "3090" => return Some(Self { sm: 86, suffix: None }),
      "orin" => return Some(Self { sm: 87, suffix: None }),
      "ada" | "l40" | "l40s" | "4090" | "rtx40" => return Some(Self { sm: 89, suffix: None }),
      "hopper" | "h100" | "h200" | "gh200" => return Some(Self { sm: 90, suffix: Some('a') }),
      "blackwell" | "b100" | "b200" | "gb200" => return Some(Self { sm: 100, suffix: Some('a') }),
      "b300" | "gb300" | "blackwell-ultra" => return Some(Self { sm: 103, suffix: Some('a') }),
      "thor" => return Some(Self { sm: 110, suffix: Some('a') }),
      "rtx50" | "5090" | "5080" | "5070ti" | "blackwell-consumer" => {
        return Some(Self { sm: 120, suffix: Some('a') });
      }
      "gb10" | "spark" => return Some(Self { sm: 121, suffix: Some('a') }),
      "vr200" | "vera-rubin" => return Some(Self { sm: 107, suffix: Some('a') }),
      "rubin" | "r100" | "r200" => return Some(Self { sm: 130, suffix: Some('a') }),
      _ => {}
    }

    let rest = lower
      .strip_prefix("sm_")
      .or_else(|| lower.strip_prefix("compute_"))
      .or_else(|| lower.strip_prefix("lto_"))?;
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

  pub fn gen(self) -> GpuGen {
    match self.sm {
      0..=79 => GpuGen::Turing,
      80..=88 => GpuGen::Ampere,
      89 => GpuGen::Ada,
      90..=99 => GpuGen::Hopper,
      107 => GpuGen::Rubin,
      100..=119 => GpuGen::BlackwellDc,
      120..=129 => GpuGen::BlackwellConsumer,
      _ => GpuGen::Rubin,
    }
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

  pub fn has_cluster(self) -> bool {
    self.sm >= 90 && self.gen() != GpuGen::BlackwellConsumer
  }

  pub fn has_setmaxnreg(self) -> bool {
    self.sm >= 90 && self.is_accelerated()
  }

  pub fn has_wgmma(self) -> bool {
    self.sm == 90 && self.suffix == Some('a')
  }

  pub fn has_tcgen05(self) -> bool {
    matches!(self.gen(), GpuGen::BlackwellDc | GpuGen::Rubin) && self.is_accelerated()
  }

  pub fn max_smem_bytes(self) -> u64 {
    match self.gen() {
      GpuGen::Turing => 64 * 1024,
      GpuGen::Ampere if matches!(self.sm, 80 | 87) => 164 * 1024,
      GpuGen::Ampere | GpuGen::Ada | GpuGen::BlackwellConsumer => 100 * 1024,
      GpuGen::Hopper | GpuGen::BlackwellDc => 228 * 1024,
      GpuGen::Rubin => 327 * 1024,
    }
  }

  /// Per-CTA driver-reserved SMEM overhead (`cuda_occupancy.h`: 1024 B on sm_80+, 0 B on sm_75).
  pub fn smem_reserved_bytes(self) -> u64 {
    if self.sm >= 80 { 1024 } else { 0 }
  }

  /// Maximum opt-in shared memory per CTA (`CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN`).
  pub fn max_optin_smem_bytes(self) -> u64 {
    self.max_smem_bytes().saturating_sub(self.smem_reserved_bytes())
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

impl StateSpace {
  pub fn parse(s: &str) -> Option<Self> {
    match s.trim().to_ascii_lowercase().as_str() {
      "global" => Some(Self::Global),
      "shared" => Some(Self::Shared),
      "local" => Some(Self::Local),
      "param" => Some(Self::Param),
      "const" => Some(Self::Const),
      "tensor" => Some(Self::Tensor),
      "generic" => Some(Self::Generic),
      _ => None,
    }
  }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataType {
  Pred,
  B1,
  B4,
  B8,
  B16,
  B32,
  B64,
  B128,
  U4,
  U8,
  U16,
  U16x2,
  U32,
  U64,
  S4,
  S8,
  S16,
  S16x2,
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
  E2m1,
  E2m1x2,
  E2m1x4,
  E2m3,
  E2m3x2,
  E2m3x4,
  E3m2,
  E3m2x2,
  E3m2x4,
  E4m3,
  E4m3x2,
  E4m3x4,
  E5m2,
  E5m2x2,
  E5m2x4,
  Ue8m0,
  Ue8m0x2,
  Ue4m3,
  S2f6x2,
}

impl DataType {
  #[inline]
  pub const fn is_float(self) -> bool {
    matches!(
      self,
      Self::F16
        | Self::F16x2
        | Self::Bf16
        | Self::Bf16x2
        | Self::F32
        | Self::F32x2
        | Self::F64
        | Self::Tf32
        | Self::E2m1
        | Self::E2m1x2
        | Self::E2m1x4
        | Self::E2m3
        | Self::E2m3x2
        | Self::E2m3x4
        | Self::E3m2
        | Self::E3m2x2
        | Self::E3m2x4
        | Self::E4m3
        | Self::E4m3x2
        | Self::E4m3x4
        | Self::E5m2
        | Self::E5m2x2
        | Self::E5m2x4
        | Self::Ue8m0
        | Self::Ue8m0x2
        | Self::Ue4m3
        | Self::S2f6x2
    )
  }

  #[inline]
  pub fn parse(s: &str) -> Option<Self> {
    let trimmed = s.trim();
    if trimmed.is_empty() || trimmed.len() > 24 {
      return None;
    }
    let mut buf = [0u8; 24];
    let bytes = trimmed.as_bytes();
    for (dst, &b) in buf.iter_mut().zip(bytes.iter()) {
      *dst = b.to_ascii_lowercase();
    }
    // SAFETY: ASCII lowercase preserves UTF-8 validity.
    let lower = unsafe { std::str::from_utf8_unchecked(&buf[..bytes.len()]) };
    let base = if let Some(rest) = lower.strip_prefix("kind::") {
      rest
    } else {
      lower.split("::").next().unwrap_or(lower)
    };
    match base {
      "pred" => Some(Self::Pred),
      "b1" => Some(Self::B1),
      "b4" => Some(Self::B4),
      "b8" => Some(Self::B8),
      "b16" => Some(Self::B16),
      "b32" => Some(Self::B32),
      "b64" => Some(Self::B64),
      "b128" => Some(Self::B128),
      "u4" => Some(Self::U4),
      "u8" => Some(Self::U8),
      "u16" => Some(Self::U16),
      "u16x2" => Some(Self::U16x2),
      "u32" => Some(Self::U32),
      "u64" => Some(Self::U64),
      "s4" => Some(Self::S4),
      "s8" | "i8" => Some(Self::S8),
      "s16" => Some(Self::S16),
      "s16x2" => Some(Self::S16x2),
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
      "e2m1" | "mxf4" | "mxf4nvf4" => Some(Self::E2m1),
      "e2m1x2" => Some(Self::E2m1x2),
      "e2m1x4" => Some(Self::E2m1x4),
      "e2m3" => Some(Self::E2m3),
      "e2m3x2" => Some(Self::E2m3x2),
      "e2m3x4" => Some(Self::E2m3x4),
      "e3m2" => Some(Self::E3m2),
      "e3m2x2" => Some(Self::E3m2x2),
      "e3m2x4" => Some(Self::E3m2x4),
      "e4m3" | "f8f6f4" | "mxf8f6f4" => Some(Self::E4m3),
      "e4m3x2" => Some(Self::E4m3x2),
      "e4m3x4" => Some(Self::E4m3x4),
      "e5m2" => Some(Self::E5m2),
      "e5m2x2" => Some(Self::E5m2x2),
      "e5m2x4" => Some(Self::E5m2x4),
      "ue8m0" => Some(Self::Ue8m0),
      "ue8m0x2" => Some(Self::Ue8m0x2),
      "ue4m3" => Some(Self::Ue4m3),
      "s2f6x2" => Some(Self::S2f6x2),
      _ => None,
    }
  }

  pub fn bit_width(self) -> u32 {
    match self {
      Self::Pred | Self::B1 => 1,
      Self::B4 | Self::U4 | Self::S4 | Self::E2m1 => 4,
      Self::B8
      | Self::U8
      | Self::S8
      | Self::E4m3
      | Self::E5m2
      | Self::E2m1x2
      | Self::E2m3
      | Self::E3m2
      | Self::Ue8m0
      | Self::Ue4m3 => 8,
      Self::B16
      | Self::U16
      | Self::S16
      | Self::F16
      | Self::Bf16
      | Self::E4m3x2
      | Self::E5m2x2
      | Self::E2m1x4
      | Self::E2m3x2
      | Self::E3m2x2
      | Self::Ue8m0x2
      | Self::S2f6x2 => 16,
      Self::B32
      | Self::U32
      | Self::S32
      | Self::U16x2
      | Self::S16x2
      | Self::F32
      | Self::Tf32
      | Self::F16x2
      | Self::Bf16x2
      | Self::E4m3x4
      | Self::E5m2x4
      | Self::E2m3x4
      | Self::E3m2x4 => 32,
      Self::B64 | Self::U64 | Self::S64 | Self::F64 | Self::F32x2 => 64,
      Self::B128 => 128,
    }
  }

  pub fn is_int(self) -> bool {
    matches!(
      self,
      Self::U4
        | Self::U8
        | Self::U16
        | Self::U16x2
        | Self::U32
        | Self::U64
        | Self::S4
        | Self::S8
        | Self::S16
        | Self::S16x2
        | Self::S32
        | Self::S64
    )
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
      4 | 8 | 16 => self.b16 = self.b16.saturating_add(count),
      32 => self.b32 = self.b32.saturating_add(count),
      64 => self.b64 = self.b64.saturating_add(count),
      128 => self.b128 = self.b128.saturating_add(count),
      _ => self.b32 = self.b32.saturating_add(count),
    }
  }

  /// Total virtual 32-bit register slots (scalar 16-bit regs occupy 1 physical 32-bit slot in ptxas).
  pub fn virtual_32bit_slots(&self) -> u32 {
    self
      .b16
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
  pub reqnctapercluster: Option<[u32; 3]>,
  pub maxclusterrank: Option<u32>,
  pub explicitcluster: bool,
  pub blocksareclusters: bool,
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
pub struct MemOperand<'a> {
  pub base: Option<&'a str>,
  pub extra_regs: Option<Box<[&'a str]>>,
  pub offset: Option<i64>,
  pub raw: &'a str,
}

#[derive(Debug, Clone)]
pub enum Operand<'a> {
  Reg(&'a str),
  NegReg(&'a str),
  RegPair(Box<(&'a str, &'a str)>),
  Vec(Box<[&'a str]>),
  VecPair(Box<(Box<[&'a str]>, &'a str)>),
  ParamList(Box<[&'a str]>),
  Mem(Box<MemOperand<'a>>),
  Imm(&'a str),
  NegImm(&'a str),
  ConstInt(Box<(i64, &'a str)>),
  Ident(&'a str),
  SymExpr(&'a str),
}

/// Inline storage for up to 4 operands (covers ~98% of PTX instructions with zero heap allocation),
/// spilling to `Vec` only for 5+ operand instructions (e.g. `lop3`, `wgmma`).
#[derive(Debug, Clone)]
pub enum SmallOperands<'a> {
  Inline { buf: [Operand<'a>; 4], len: u8 },
  Heap(Vec<Operand<'a>>),
}

impl<'a> Default for SmallOperands<'a> {
  #[inline]
  fn default() -> Self {
    Self::Inline {
      buf: [Operand::Ident(""), Operand::Ident(""), Operand::Ident(""), Operand::Ident("")],
      len: 0,
    }
  }
}

impl<'a> SmallOperands<'a> {
  #[inline]
  pub fn push(&mut self, op: Operand<'a>) {
    match self {
      Self::Inline { buf, len } if (*len as usize) < 4 => {
        buf[*len as usize] = op;
        *len += 1;
      }
      Self::Inline { buf, .. } => {
        let mut v = Vec::with_capacity(6);
        for slot in buf.iter_mut() {
          v.push(std::mem::replace(slot, Operand::Ident("")));
        }
        v.push(op);
        *self = Self::Heap(v);
      }
      Self::Heap(v) => v.push(op),
    }
  }
}

impl<'a> std::ops::Deref for SmallOperands<'a> {
  type Target = [Operand<'a>];

  #[inline]
  fn deref(&self) -> &[Operand<'a>] {
    match self {
      Self::Inline { buf, len } => &buf[..*len as usize],
      Self::Heap(v) => v,
    }
  }
}

impl<'a> std::ops::DerefMut for SmallOperands<'a> {
  #[inline]
  fn deref_mut(&mut self) -> &mut [Operand<'a>] {
    match self {
      Self::Inline { buf, len } => &mut buf[..*len as usize],
      Self::Heap(v) => v,
    }
  }
}

impl<'a, 'b> IntoIterator for &'b SmallOperands<'a> {
  type Item = &'b Operand<'a>;
  type IntoIter = std::slice::Iter<'b, Operand<'a>>;

  #[inline]
  fn into_iter(self) -> Self::IntoIter {
    self.iter()
  }
}

impl<'a> Operand<'a> {
  #[inline]
  pub fn for_each_reg(&self, mut f: impl FnMut(&'a str)) {
    let is_reg = |s: &str| s != "_" && !s.as_bytes().first().is_some_and(u8::is_ascii_digit);
    match self {
      Operand::Reg(r) | Operand::NegReg(r) if is_reg(r) => f(r),
      Operand::RegPair(pair) => {
        let (a, b) = **pair;
        if is_reg(a) {
          f(a);
        }
        if is_reg(b) {
          f(b);
        }
      }
      Operand::Vec(v) | Operand::ParamList(v) => {
        for &r in v.iter() {
          if is_reg(r) {
            f(r);
          }
        }
      }
      Operand::VecPair(vp) => {
        let (v, p) = &**vp;
        for &r in v.iter() {
          if is_reg(r) {
            f(r);
          }
        }
        if is_reg(p) {
          f(p);
        }
      }
      Operand::Mem(m) => {
        if let Some(b) = m.base {
          if is_reg(b) {
            f(b);
          }
        }
        if let Some(extra) = &m.extra_regs {
          for &r in extra.iter() {
            if is_reg(r) {
              f(r);
            }
          }
        }
      }
      _ => {}
    }
  }

  pub fn regs(&self) -> Vec<&'a str> {
    let mut out = Vec::new();
    self.for_each_reg(|r| out.push(r));
    out
  }

  pub fn as_i64(&self) -> Option<i64> {
    match self {
      Operand::Imm(s) => parse_ptx_int(s),
      Operand::NegImm(s) => parse_ptx_int(s).map(|v| v.saturating_neg()),
      Operand::ConstInt(ci) => Some(ci.0),
      _ => None,
    }
  }

  pub fn format(&self, out: &mut String) {
    match self {
      Operand::Reg(r) | Operand::Imm(r) | Operand::Ident(r) => out.push_str(r),
      Operand::NegReg(r) => {
        out.push('!');
        out.push_str(r);
      }
      Operand::SymExpr(s) => out.push_str(s),
      Operand::ConstInt(ci) => out.push_str(ci.1),
      Operand::NegImm(r) => {
        out.push('-');
        out.push_str(r);
      }
      Operand::RegPair(pair) => {
        out.push_str(pair.0);
        out.push('|');
        out.push_str(pair.1);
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
      Operand::VecPair(vp) => {
        out.push('{');
        for (i, r) in vp.0.iter().enumerate() {
          if i > 0 {
            out.push_str(", ");
          }
          out.push_str(r);
        }
        out.push('}');
        out.push('|');
        out.push_str(vp.1);
      }
      Operand::ParamList(v) => {
        out.push('(');
        for (i, r) in v.iter().enumerate() {
          if i > 0 {
            out.push_str(", ");
          }
          out.push_str(r);
        }
        out.push(')');
      }
      Operand::Mem(m) => out.push_str(m.raw),
    }
  }
}

/// Parse a single non-negative byte-count literal (decimal or `0x` hex, allowing `_` separators).
pub fn parse_u64_bytes(tok: &str) -> Option<u64> {
  let clean = tok.replace('_', "");
  if let Some(hex) = clean.strip_prefix("0x").or_else(|| clean.strip_prefix("0X")) {
    u64::from_str_radix(hex, 16).ok()
  } else {
    clean.parse::<u64>().ok()
  }
}

pub fn parse_ptx_int(s: &str) -> Option<i64> {
  let s = s.trim();
  if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
    let clean = hex.trim_end_matches(['U', 'u']);
    u64::from_str_radix(clean, 16).ok().map(|v| v as i64)
  } else if let Some(bin) = s.strip_prefix("0b").or_else(|| s.strip_prefix("0B")) {
    let clean = bin.trim_end_matches(['U', 'u']);
    u64::from_str_radix(clean, 2).ok().map(|v| v as i64)
  } else {
    let clean = s.trim_end_matches(['U', 'u']);
    if clean.len() > 1 && clean.starts_with('0') && clean.bytes().all(|b| matches!(b, b'0'..=b'7')) {
      u64::from_str_radix(clean, 8).ok().map(|v| v as i64)
    } else {
      clean.parse::<i64>().ok().or_else(|| clean.parse::<u64>().ok().map(|v| v as i64))
    }
  }
}

/// Precomputed hot modifier bitflags on `Instruction` (computed once during `decode_opcode`).
pub const MOD_IS_CP_ASYNC: u32 = 1 << 0;
pub const MOD_IS_TMA: u32 = 1 << 1;
pub const MOD_IS_TMA_G2S: u32 = 1 << 2;
pub const MOD_IS_TMA_S2G: u32 = 1 << 3;
pub const MOD_WIDE: u32 = 1 << 4;
pub const MOD_LO: u32 = 1 << 5;
pub const MOD_HI: u32 = 1 << 6;
pub const MOD_TRANS: u32 = 1 << 7;
pub const MOD_UNI: u32 = 1 << 8;
pub const MOD_FTZ: u32 = 1 << 9;
pub const MOD_SYNC: u32 = 1 << 10;
pub const MOD_MATRIX: u32 = 1 << 11;
pub const MOD_SP: u32 = 1 << 12;
pub const MOD_MMA_ASYNC: u32 = 1 << 13;
pub const MOD_RED: u32 = 1 << 14;
pub const MOD_APPROX: u32 = 1 << 15;
pub const MOD_F16X2: u32 = 1 << 16;
pub const MOD_BF16X2: u32 = 1 << 17;
pub const MOD_X1: u32 = 1 << 18;
pub const MOD_X2: u32 = 1 << 19;
pub const MOD_X4: u32 = 1 << 20;
pub const MOD_M8N8: u32 = 1 << 21;
pub const MOD_M16N8: u32 = 1 << 22;
pub const MOD_M16N16: u32 = 1 << 23;
pub const MOD_M16N8K16: u32 = 1 << 24;
pub const MOD_EQ: u32 = 1 << 25;
pub const MOD_NE: u32 = 1 << 26;
pub const MOD_LT: u32 = 1 << 27;
pub const MOD_LE: u32 = 1 << 28;
pub const MOD_GT: u32 = 1 << 29;
pub const MOD_GE: u32 = 1 << 30;

#[derive(Debug, Clone)]
pub struct Instruction<'a> {
  pub line: usize,
  pub block_id: usize,
  pub loop_depth: u32,
  pub predicate: Option<Predicate<'a>>,
  pub raw_opcode: &'a str,
  pub opcode: &'a str,
  pub state_space: StateSpace,
  pub vec_width: u16,
  pub mod_flags: u32,
  pub dtype: Option<DataType>,
  pub operands: SmallOperands<'a>,
}

impl<'a> Instruction<'a> {
  /// Zero-allocation double-ended iterator over dot-separated modifiers in `raw_opcode`.
  #[inline]
  pub fn modifiers(&self) -> std::str::Split<'a, char> {
    if self.raw_opcode.len() > self.opcode.len() {
      self.raw_opcode[self.opcode.len() + 1..].split('.')
    } else {
      let mut it = "".split('.');
      it.next();
      it
    }
  }

  #[inline]
  fn has_mod_scan(&self, m: &str) -> bool {
    if self.raw_opcode.len() <= self.opcode.len() {
      return false;
    }
    let mb = m.as_bytes();
    let bytes = &self.raw_opcode.as_bytes()[self.opcode.len() + 1..];
    let mut start = 0;
    for (i, &b) in bytes.iter().enumerate() {
      if b == b'.' {
        let seg = &bytes[start..i];
        if seg == mb || (seg.len() > mb.len() + 1 && seg.starts_with(mb) && &seg[mb.len()..mb.len() + 2] == b"::") {
          return true;
        }
        start = i + 1;
      }
    }
    let seg = &bytes[start..];
    seg == mb || (seg.len() > mb.len() + 1 && seg.starts_with(mb) && &seg[mb.len()..mb.len() + 2] == b"::")
  }

  #[inline]
  fn has_exact_mod_scan(&self, m: &str) -> bool {
    if self.raw_opcode.len() <= self.opcode.len() {
      return false;
    }
    let mb = m.as_bytes();
    let bytes = &self.raw_opcode.as_bytes()[self.opcode.len() + 1..];
    let mut start = 0;
    for (i, &b) in bytes.iter().enumerate() {
      if b == b'.' {
        if &bytes[start..i] == mb {
          return true;
        }
        start = i + 1;
      }
    }
    &bytes[start..] == mb
  }

  #[inline(always)]
  pub fn has_mod(&self, m: &str) -> bool {
    match m {
      "sync" => return (self.mod_flags & MOD_SYNC) != 0,
      "matrix" => return (self.mod_flags & MOD_MATRIX) != 0,
      "mma_async" => return (self.mod_flags & MOD_MMA_ASYNC) != 0,
      "red" => return (self.mod_flags & MOD_RED) != 0,
      "approx" => return (self.mod_flags & MOD_APPROX) != 0,
      "ftz" if (self.mod_flags & MOD_FTZ) != 0 => return true,
      _ => {}
    }
    self.has_mod_scan(m)
  }

  #[inline(always)]
  pub fn has_exact_mod(&self, m: &str) -> bool {
    match m {
      "wide" => return (self.mod_flags & MOD_WIDE) != 0,
      "lo" => return (self.mod_flags & MOD_LO) != 0,
      "hi" => return (self.mod_flags & MOD_HI) != 0,
      "trans" => return (self.mod_flags & MOD_TRANS) != 0,
      "uni" => return (self.mod_flags & MOD_UNI) != 0,
      "ftz" => return (self.mod_flags & MOD_FTZ) != 0,
      "sp" => return (self.mod_flags & MOD_SP) != 0,
      "f16x2" => return (self.mod_flags & MOD_F16X2) != 0,
      "bf16x2" => return (self.mod_flags & MOD_BF16X2) != 0,
      "x1" => return (self.mod_flags & MOD_X1) != 0,
      "x2" => return (self.mod_flags & MOD_X2) != 0,
      "x4" => return (self.mod_flags & MOD_X4) != 0,
      "m8n8" => return (self.mod_flags & MOD_M8N8) != 0,
      "m16n8" => return (self.mod_flags & MOD_M16N8) != 0,
      "m16n16" => return (self.mod_flags & MOD_M16N16) != 0,
      "m16n8k16" => return (self.mod_flags & MOD_M16N8K16) != 0,
      "eq" => return (self.mod_flags & MOD_EQ) != 0,
      "ne" => return (self.mod_flags & MOD_NE) != 0,
      "lt" => return (self.mod_flags & MOD_LT) != 0,
      "le" => return (self.mod_flags & MOD_LE) != 0,
      "gt" => return (self.mod_flags & MOD_GT) != 0,
      "ge" => return (self.mod_flags & MOD_GE) != 0,
      _ => {}
    }
    self.has_exact_mod_scan(m)
  }

  pub fn has_dtype(&self, dt: DataType) -> bool {
    self.dtype == Some(dt) || self.modifiers().any(|m| DataType::parse(m) == Some(dt))
  }

  pub fn transfer_bits(&self) -> u32 {
    if matches!(self.opcode, "ldmatrix" | "stmatrix") {
      // Each matrix fragment occupies one 32-bit register per thread (.x1=32b, .x2=64b, .x4=128b).
      return 32u32.saturating_mul(u32::from(self.vec_width.max(1)));
    }
    if self.is_cp_async() {
      if let Some(bytes) = self.operands.get(2).and_then(Operand::as_i64).filter(|&b| b > 0) {
        return (bytes as u32).saturating_mul(8);
      }
    }
    if matches!(self.opcode, "tcgen05" | "tcgen06") && (self.has_mod("ld") || self.has_mod("st")) {
      let lane_bits = if self.has_mod("16x256b") {
        128u32
      } else if self.has_mod("16x128b") {
        64u32
      } else {
        32u32
      };
      return lane_bits.saturating_mul(u32::from(self.vec_width.max(1)));
    }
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
      Operand::Ident(lbl) | Operand::Reg(lbl) => Some(*lbl),
      _ => None,
    }
  }

  pub fn brx_target_list(&self) -> Option<&'a str> {
    if self.opcode != "brx" {
      return None;
    }
    self.operands.iter().rev().find_map(|op| match op {
      Operand::Ident(lbl) | Operand::Reg(lbl) => Some(*lbl),
      _ => None,
    })
  }

  #[inline(always)]
  pub fn is_tma(&self) -> bool {
    (self.mod_flags & MOD_IS_TMA) != 0
  }

  /// True for TMA global -> shared loads (destination `.shared*` appears before source `.global`).
  #[inline(always)]
  pub fn is_tma_gmem_to_smem(&self) -> bool {
    (self.mod_flags & MOD_IS_TMA_G2S) != 0
  }

  /// True for TMA shared -> global stores (destination `.global` appears before source `.shared*`).
  #[inline(always)]
  pub fn is_tma_smem_to_gmem(&self) -> bool {
    (self.mod_flags & MOD_IS_TMA_S2G) != 0
  }

  #[inline(always)]
  pub fn is_cp_async(&self) -> bool {
    (self.mod_flags & MOD_IS_CP_ASYNC) != 0
  }

  /// Extract a canonicalized barrier operand key (`[%r7+0]` == `[%r7]`, `[bar+0x8]` == `[bar+8]`).
  pub fn barrier_operand_key(&self) -> Option<String> {
    fn canonical_mem(op: &Operand<'_>) -> Option<String> {
      let Operand::Mem(m) = op else {
        return None;
      };
      let n_regs = usize::from(m.base.is_some()) + m.extra_regs.as_deref().map_or(0, <[&str]>::len);
      let simple = !m.raw.contains('{')
        && !m.raw.contains(',')
        && !m.raw.contains('*')
        && !m.raw.contains('/')
        && !m.raw.contains('<')
        && !m.raw.contains('>')
        && n_regs <= 1;
      if !simple {
        return Some(m.raw.to_string());
      }
      let off = m.offset.unwrap_or(0);
      if let Some(b) = m.base {
        return Some(if off == 0 { format!("[{b}]") } else { format!("[{b}{off:+}]") });
      }
      if let Some(inner) = m.raw.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        let sym = inner.split(['+', '-']).next().unwrap_or(inner).trim();
        if !sym.is_empty() {
          return Some(if off == 0 { format!("[{sym}]") } else { format!("[{sym}{off:+}]") });
        }
      }
      Some(m.raw.to_string())
    }

    if self.is_tma_gmem_to_smem() || (self.is_tma() && self.has_mod("mbarrier")) {
      return self.operands.iter().rev().find_map(canonical_mem);
    }
    if self.opcode == "mbarrier"
      || (matches!(self.opcode, "tcgen05" | "tcgen06") && self.has_mod("commit"))
    {
      return self.operands.iter().find_map(canonical_mem);
    }
    None
  }

  #[inline]
  pub fn for_each_dst_reg(&self, mut f: impl FnMut(&'a str)) {
    if self.opcode == "call" {
      if let Some(op @ Operand::ParamList(_)) = self.operands.first() {
        op.for_each_reg(f);
      }
      return;
    }
    if self.opcode == "wgmma" {
      if self.has_mod("mma_async") {
        if let Some(op) = self.operands.first() {
          op.for_each_reg(f);
        }
      }
      return;
    }
    if matches!(self.opcode, "tcgen05" | "tcgen06") {
      if self.has_mod("ld") {
        if let Some(op0) = self.operands.first() {
          op0.for_each_reg(&mut f);
        }
        // `tcgen05.ld.red` writes a second destination reduction register in operand 1.
        if self.has_mod("red") {
          if let Some(op1) = self.operands.get(1) {
            if !matches!(op1, Operand::Mem(_)) {
              op1.for_each_reg(&mut f);
            }
          }
        }
      }
      return;
    }
    if matches!(self.opcode, "bar" | "barrier") && self.has_mod("red") {
      if let Some(op) = self.operands.first() {
        op.for_each_reg(f);
      }
      return;
    }
    if matches!(
      self.opcode,
      "st" | "bra" | "brx" | "bar" | "barrier" | "fence" | "membar" | "ret" | "exit" | "trap" | "cp" | "red" | "nanosleep" | "setmaxnreg" | "prefetch" | "prefetchu" | "stackrestore"
    ) {
      return;
    }
    if let Some(op) = self.operands.first() {
      if !matches!(op, Operand::Mem(_)) {
        op.for_each_reg(f);
      }
    }
  }

  pub fn dst_regs(&self) -> Vec<&'a str> {
    let mut out = Vec::new();
    self.for_each_dst_reg(|r| out.push(r));
    out
  }

  #[inline]
  pub fn for_each_data_src_reg(&self, mut f: impl FnMut(&'a str)) {
    if self.opcode == "bra" {
      return;
    }
    if self.opcode == "brx" {
      if let Some(idx_op) = self.operands.first() {
        idx_op.for_each_reg(f);
      }
      return;
    }
    if self.opcode == "call" {
      let start = usize::from(matches!(self.operands.first(), Some(Operand::ParamList(_))));
      for op in self.operands.iter().skip(start) {
        op.for_each_reg(&mut f);
      }
      return;
    }
    if self.opcode == "wgmma" && self.has_mod("mma_async") {
      // Sparse `wgmma.mma_async.sp` places `scale-d` at operand 5; dense at operand 3.
      let scale_d_idx = if self.has_exact_mod("sp") { 5 } else { 3 };
      if self.operands.get(scale_d_idx).and_then(Operand::as_i64) != Some(0) {
        if let Some(op0) = self.operands.first() {
          op0.for_each_reg(&mut f);
        }
      }
      for op in self.operands.iter().skip(1) {
        op.for_each_reg(&mut f);
      }
      return;
    }
    if matches!(self.opcode, "tcgen05" | "tcgen06") && self.has_mod("ld") {
      let skip = if self.has_mod("red")
        && self.operands.get(1).is_some_and(|op| !matches!(op, Operand::Mem(_)))
      {
        2
      } else {
        1
      };
      for op in self.operands.iter().skip(skip) {
        op.for_each_reg(&mut f);
      }
      return;
    }
    let first_is_dst = if matches!(self.opcode, "tcgen05" | "tcgen06" | "wgmma") {
      false
    } else if matches!(self.opcode, "bar" | "barrier") && self.has_mod("red") {
      true
    } else {
      !matches!(
        self.opcode,
        "st" | "bra" | "brx" | "bar" | "barrier" | "fence" | "membar" | "ret" | "exit" | "trap" | "cp" | "red" | "nanosleep" | "setmaxnreg" | "prefetch" | "prefetchu" | "stackrestore"
      ) && !matches!(self.operands.first(), Some(Operand::Mem(_)))
    };
    let start = usize::from(first_is_dst);
    for op in self.operands.iter().skip(start) {
      op.for_each_reg(&mut f);
    }
  }

  pub fn for_each_src_reg(&self, mut f: impl FnMut(&'a str)) {
    if let Some(p) = &self.predicate {
      if p.reg != "_" {
        f(p.reg);
      }
    }
    self.for_each_data_src_reg(f);
  }

  pub fn format_operands(&self) -> String {
    let mut out = String::new();
    for (idx, op) in self.operands.iter().enumerate() {
      if idx > 0 {
        out.push_str(", ");
      }
      op.format(&mut out);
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
      out.push_str(&self.format_operands());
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
  pub is_mbarrier_spin: bool,
  pub has_nested_compute: bool,
}

#[derive(Debug, Clone, Default)]
pub struct KernelCaps {
  pub has_mma: bool,
  pub has_wgmma: bool,
  pub has_tcgen05: bool,
  pub has_tcgen05_tmem: bool,
  pub has_tma: bool,
  pub has_tma_gmem_to_smem: bool,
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
pub struct SharedDecl<'a> {
  pub name: &'a str,
  pub bytes: u64,
  pub line: usize,
}

/// Scope-aware register declaration table storing `(slots_32b, bit_width)` for exact names
/// and O(1)-indexed parameterized `%r<N>` declarations.
#[derive(Debug, Clone, Default)]
pub struct RegDeclTable<'a> {
  exact: FastHashMap<(usize, &'a str), (u32, u32)>,
  param: FastHashMap<(usize, &'a str), (u32, u32, u32)>,
}

impl<'a> RegDeclTable<'a> {
  pub fn is_empty(&self) -> bool {
    self.exact.is_empty() && self.param.is_empty()
  }

  pub fn insert_exact(&mut self, scope_id: usize, name: &'a str, slots: u32, bit_width: u32) {
    self.exact.insert((scope_id, name), (slots, bit_width));
  }

  pub fn insert_param(
    &mut self,
    scope_id: usize,
    prefix: &'a str,
    count: u32,
    slots: u32,
    bit_width: u32,
  ) {
    self.param.insert((scope_id, prefix), (count, slots, bit_width));
  }

  /// Resolve `(decl_scope, slots_32b, bit_width)` walking parent scopes from `scope_id`.
  #[inline]
  pub fn resolve(
    &self,
    scope_parents: &[Option<usize>],
    mut scope_id: usize,
    name: &str,
  ) -> Option<(usize, u32, u32)> {
    let base = crate::cfg::strip_vec_lane(name);
    let first_digit = base.bytes().rposition(|b| !b.is_ascii_digit()).map_or(base.len(), |i| i + 1);
    loop {
      if let Some(&(slots, bits)) = self.exact.get(&(scope_id, base)) {
        return Some((scope_id, slots, bits));
      }
      if first_digit < base.len() && !self.param.is_empty() {
        for cut in first_digit..base.len() {
          let suffix = &base[cut..];
          if suffix.len() > 1 && suffix.as_bytes()[0] == b'0' {
            continue;
          }
          if let Ok(idx) = suffix.parse::<u32>() {
            if let Some(&(count, slots, bits)) = self.param.get(&(scope_id, &base[..cut])) {
              if idx < count {
                return Some((scope_id, slots, bits));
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

  pub fn is_declared(&self, scope_parents: &[Option<usize>], scope_id: usize, name: &str) -> bool {
    self.resolve(scope_parents, scope_id, name).is_some()
  }

  /// Return the first declared register name (exact or parameterized `%prefix<N>`) that shadows a PTX special register.
  pub fn first_shadowed_special_reg(&self) -> Option<String> {
    for &(_, name) in self.exact.keys() {
      if crate::cfg::is_ptx_special_reg(name) {
        return Some(name.to_string());
      }
    }
    for (&(_, prefix), &(count, _, _)) in &self.param {
      if count == 0 {
        continue;
      }
      // Parameterized prefixes `%pm<N>` (shadows %pm0..%pm7) and `%envreg[digits]<N>` collide with PTX special regs.
      if prefix == "%pm"
        || prefix
          .strip_prefix("%envreg")
          .is_some_and(|rest| rest.bytes().all(|c| c.is_ascii_digit()))
      {
        return Some(format!("{prefix}<{count}> (shadows {prefix}0)"));
      }
    }
    None
  }
}

/// Special-register bitmask recorded per instruction during `build_scoped_reg_index`.
pub const SPEC_TID_X: u16 = 1 << 0;
pub const SPEC_TID_Y: u16 = 1 << 1;
pub const SPEC_TID_Z: u16 = 1 << 2;
pub const SPEC_LANEID: u16 = 1 << 3;
pub const SPEC_CTAID_X: u16 = 1 << 4;
pub const SPEC_CTAID_Y: u16 = 1 << 5;
pub const SPEC_CTAID_Z: u16 = 1 << 6;
pub const SPEC_NCTAID_X: u16 = 1 << 7;
pub const SPEC_NCTAID_Y: u16 = 1 << 8;
pub const SPEC_NCTAID_Z: u16 = 1 << 9;
pub const SPEC_CTA_SMALL_OTHER: u16 = 1 << 10;

/// Pre-interned scoped register index shared across correctness rules, liveness, and warp simulation.
#[derive(Debug, Clone, Default)]
pub struct ScopedRegIndex<'a> {
  pub map: FastHashMap<(usize, &'a str), u32>,
  pub num_regs: usize,
  /// 32-bit slot count per reg ID (`0` for predicates, `1/2/4` for data regs, `u32::MAX` for undeclared non-`%` tokens).
  pub id_slots: Vec<u32>,
  /// Declared bit width per reg ID (`0` if undeclared in scope).
  pub id_decl_bits: Vec<u32>,
  /// `(decl_scope, canonical_name)` per reg ID.
  pub id_names: Vec<(usize, &'a str)>,
  /// Per-instruction CSR of dst registers: packed `(raw_id << 1) | has_vec_lane_suffix`.
  pub inst_def_offs: Vec<u32>,
  pub inst_def_data: Vec<u32>,
  /// Per-instruction CSR of data source registers (`raw_id`, excluding predicate and special regs).
  pub inst_use_offs: Vec<u32>,
  pub inst_use_data: Vec<u32>,
  /// Per-instruction predicate register `raw_id` (`u32::MAX` if unpredicated or ignored/special).
  pub inst_pred_id: Vec<u32>,
  /// Per-instruction bitmask of PTX special registers referenced in data source operands (`SPEC_*`).
  pub inst_special_srcs: Vec<u16>,
}

impl<'a> ScopedRegIndex<'a> {
  #[inline]
  pub fn lookup(&self, r: &str, scope_id: usize) -> Option<usize> {
    if r == "_" {
      return None;
    }
    self.map.get(&(scope_id, crate::cfg::strip_vec_lane(r))).map(|&id| id as usize)
  }

  #[inline]
  pub fn inst_defs(&self, idx: usize) -> &[u32] {
    &self.inst_def_data[self.inst_def_offs[idx] as usize..self.inst_def_offs[idx + 1] as usize]
  }

  #[inline]
  pub fn inst_uses(&self, idx: usize) -> &[u32] {
    &self.inst_use_data[self.inst_use_offs[idx] as usize..self.inst_use_offs[idx + 1] as usize]
  }
}

#[derive(Debug, Clone)]
pub struct HelperScope {
  pub name: String,
  pub start_line: usize,
  pub end_line: usize,
  pub allowed_outs: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct KernelIr<'a> {
  pub name: &'a str,
  pub is_entry: bool,
  pub line: usize,
  pub end_line: usize,
  pub directives: KernelDirectives,
  pub regs: RegSummary,
  pub max_live_32bit_regs: u32,
  pub local_decls: Vec<LocalDecl<'a>>,
  pub shared_bytes: u64,
  pub module_shared_bytes: u64,
  pub dyn_smem_bytes: Option<u64>,
  pub extern_shared_lines: Vec<usize>,
  pub shared_decls: Vec<SharedDecl<'a>>,
  pub total_shared_decls: usize,
  pub instructions: Vec<Instruction<'a>>,
  pub inst_scopes: Vec<usize>,
  pub scope_parents: Vec<Option<usize>>,
  pub reg_decls: RegDeclTable<'a>,
  pub scoped_regs: ScopedRegIndex<'a>,
  pub entry_defined_regs: Vec<&'a str>,
  pub local_param_names: Vec<&'a str>,
  pub blocks: Vec<BasicBlock<'a>>,
  pub loops: Vec<NaturalLoop>,
  pub rpo: Vec<usize>,
  pub idom: Vec<Option<usize>>,
  pub caps: KernelCaps,
  pub helper_scopes: Vec<HelperScope>,
}

#[derive(Debug, Clone)]
pub struct PtxModule<'a> {
  pub version: Option<(u32, u32)>,
  pub target: Option<&'a str>,
  pub arch: Arch,
  pub address_size: Option<u32>,
  pub global_shared_bytes: u64,
  pub has_extern_shared: bool,
  pub dyn_smem_bytes: Option<u64>,
  pub kernels: Vec<KernelIr<'a>>,
}
