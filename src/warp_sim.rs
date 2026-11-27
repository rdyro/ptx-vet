//! High-performance 32-lane warp address evaluator, SMEM bank-conflict analyzer, and
//! tagged-byte original-vs-edited PTX layout-equivalence differ.
//!
//! Designed for maximum CPU throughput: zero heap allocations in the 32-lane hot path,
//! dense `u32` register indexing, 32-bit predicate masks, CFG-aware branch propagation,
//! and 32-byte aligned `[u64; 32]` lane vectors that auto-vectorize cleanly under LLVM.

use std::collections::{BTreeMap, BTreeSet};

use crate::cfg::{intern_scoped_regs, is_ptx_special_reg, strip_vec_lane};
use crate::ir::{DataType, FastHashMap, Instruction, KernelIr, Operand, StateSpace};
use crate::parser::parse_ptx;
use crate::report::json_escape;

type RegTags = [[u64; 8]; 32];

#[repr(align(32))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Lanes(pub [u64; 32]);

impl Lanes {
  #[inline]
  pub const fn splat(v: u64) -> Self {
    Self([v; 32])
  }

  #[inline]
  pub fn from_fn(mut f: impl FnMut(usize) -> u64) -> Self {
    let mut a = [0u64; 32];
    for (i, slot) in a.iter_mut().enumerate() {
      *slot = f(i);
    }
    Self(a)
  }

  #[inline]
  pub fn zip_with(a: Self, b: Self, mut f: impl FnMut(u64, u64) -> u64) -> Self {
    let mut out = [0u64; 32];
    for ((dst, &x), &y) in out.iter_mut().zip(a.0.iter()).zip(b.0.iter()) {
      *dst = f(x, y);
    }
    Self(out)
  }

  #[inline]
  pub fn lane_ids() -> Self {
    Self::from_fn(|i| i as u64)
  }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ValKind {
  Unknown,
  Concrete,
  /// Uniform runtime base pointer `id` + exact per-lane byte offset in `Lanes`.
  BasePtr(u16),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RegSlot {
  kind: ValKind,
  lanes: Lanes,
}

impl Default for RegSlot {
  #[inline]
  fn default() -> Self {
    Self { kind: ValKind::Unknown, lanes: Lanes::splat(0) }
  }
}

/// Compact 16-byte register state stored in `WarpState`; lane-varying 256B vectors live in an
/// append-only `lane_pool` on `WarpSim` so CFG branch clones never memcpy 256B lane arrays.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum RegVal {
  #[default]
  Unknown,
  Uniform(u64),
  UniformBase(u16, u64),
  LaneVec(u32),
  LaneBase(u16, u32),
}

#[derive(Debug, Clone)]
pub struct SmemAccessInfo {
  pub inst_idx: usize,
  pub line: usize,
  pub loop_depth: u32,
  pub opcode: String,
  pub bytes_per_lane: u32,
  pub active_lanes: u32,
  pub bank_ways: u32,
  pub misaligned_lanes: u32,
  pub is_matrix: bool,
  pub is_store: bool,
}

#[derive(Debug, Clone, Default)]
pub struct WarpAnalysis {
  pub kernel: String,
  pub warp_id: u32,
  pub simulated_smem_ops: usize,
  pub max_bank_ways: u32,
  pub max_loop_bank_ways: u32,
  pub misaligned_ops: usize,
  pub accesses: Vec<SmemAccessInfo>,
}

/// Compute exact NVIDIA SMEM bank-conflict wavefront count for `ld.shared`/`st.shared`
/// (32 banks, 4-byte bank width, broadcast coalescing for identical 4B word addresses,
/// 32-lane phase for <=4B, 16-lane phases for 8B, 8-lane phases for 16B).
#[inline]
pub fn compute_smem_bank_ways(offsets: &[u64; 32], active_mask: u32, bytes: u32) -> u32 {
  if active_mask == 0 || bytes == 0 {
    return 1;
  }
  let phase_lanes: usize = match bytes {
    1..=4 => 32,
    5..=8 => 16,
    _ => 8,
  };
  let mut worst = 1u32;
  let mut seen_words = [[0u64; 32]; 32];
  let mut phase_start = 0usize;
  while phase_start < 32 {
    let mut bank_counts = [0u8; 32];
    for (lane, &addr) in offsets[phase_start..phase_start + phase_lanes].iter().enumerate() {
      if (active_mask & (1u32 << (phase_start + lane))) == 0 {
        continue;
      }
      let w_start = addr >> 2;
      let w_end = addr.saturating_add(u64::from(bytes) - 1) >> 2;
      let mut w = w_start;
      while w <= w_end {
        let bank = (w & 31) as usize;
        let cnt = bank_counts[bank] as usize;
        let mut dup = false;
        let lim = cnt.min(32);
        let mut k = 0;
        while k < lim {
          if seen_words[bank][k] == w {
            dup = true;
            break;
          }
          k += 1;
        }
        if !dup {
          if cnt < 32 {
            seen_words[bank][cnt] = w;
          }
          let new_cnt = cnt + 1;
          bank_counts[bank] = new_cnt.min(255) as u8;
          if new_cnt as u32 > worst {
            worst = new_cnt as u32;
          }
        }
        w += 1;
      }
    }
    phase_start += phase_lanes;
  }
  worst
}

/// Compute exact bank-conflict wavefront count for `ldmatrix` / `stmatrix` (`.m8n8.x{1,2,4}.b16`).
/// Each active lane in an 8-lane matrix group addresses a 16-byte (4-word) row.
#[inline]
pub fn compute_matrix_bank_ways(offsets: &[u64; 32], active_mask: u32, num_matrices: usize) -> u32 {
  if active_mask == 0 {
    return 1;
  }
  let mut worst = 1u32;
  let mut seen_words = [[0u64; 8]; 32];
  for m in 0..num_matrices.min(4) {
    let base_lane = m * 8;
    let mut bank_counts = [0u8; 32];
    for (row, &addr) in offsets[base_lane..base_lane + 8].iter().enumerate() {
      if (active_mask & (1u32 << (base_lane + row))) == 0 {
        continue;
      }
      let w0 = addr >> 2;
      for dw in 0..4u64 {
        let w = w0 + dw;
        let bank = (w & 31) as usize;
        let cnt = bank_counts[bank] as usize;
        let mut dup = false;
        let lim = cnt.min(8);
        let mut k = 0;
        while k < lim {
          if seen_words[bank][k] == w {
            dup = true;
            break;
          }
          k += 1;
        }
        if !dup {
          if cnt < 8 {
            seen_words[bank][cnt] = w;
          }
          let new_cnt = cnt + 1;
          bank_counts[bank] = new_cnt.min(255) as u8;
          if new_cnt as u32 > worst {
            worst = new_cnt as u32;
          }
        }
      }
    }
  }
  worst
}

#[inline]
fn canonical_sym_base(sym: &str) -> u16 {
  let mut h: u64 = 0x517cc1b727220a95;
  for &b in sym.as_bytes() {
    h = (h.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517cc1b727220a95);
  }
  let lo = ((h ^ (h >> 32)) & 0x7FFF) as u16;
  0x8000u16 | lo.max(1)
}

#[derive(Clone)]
struct WarpState {
  reg_vals: Vec<RegVal>,
  pred_known: Vec<bool>,
  pred_mask: Vec<u32>,
  reg_tags: Vec<RegTags>,
}

impl WarpState {
  fn new(n: usize, track_tags: bool) -> Self {
    Self {
      reg_vals: vec![RegVal::Unknown; n],
      pred_known: vec![false; n],
      pred_mask: vec![0xFFFF_FFFFu32; n],
      reg_tags: if track_tags { vec![[[0u64; 8]; 32]; n] } else { Vec::new() },
    }
  }

  fn merge_from(&mut self, other: &Self, pool: &[Lanes]) {
    for (a, &b) in self.reg_vals.iter_mut().zip(other.reg_vals.iter()) {
      if *a == b {
        continue;
      }
      let same = match (*a, b) {
        (RegVal::LaneVec(ia), RegVal::LaneVec(ib)) => pool[ia as usize] == pool[ib as usize],
        (RegVal::LaneBase(ba, ia), RegVal::LaneBase(bb, ib)) => {
          ba == bb && pool[ia as usize] == pool[ib as usize]
        }
        _ => false,
      };
      if !same {
        *a = RegVal::Unknown;
      }
    }
    for ((ak, am), (&bk, &bm)) in self
      .pred_known
      .iter_mut()
      .zip(self.pred_mask.iter_mut())
      .zip(other.pred_known.iter().zip(other.pred_mask.iter()))
    {
      if !*ak || !bk || *am != bm {
        *ak = false;
      }
    }
    for (at, bt) in self.reg_tags.iter_mut().zip(other.reg_tags.iter()) {
      for (al, bl) in at.iter_mut().zip(bt.iter()) {
        if *al != *bl {
          *al = [0u64; 8];
        }
      }
    }
  }
}

/// Dense register-interned 32-lane evaluator state (single FxHash lookup, 16B RegVal in L1 cache).
struct WarpSim<'a> {
  warp_id: u64,
  cta_dims: [u64; 3],
  reg_map: FastHashMap<(usize, &'a str), u32>,
  lane_pool: Vec<Lanes>,
  state: WarpState,
  next_anon_base: u16,
  track_tags: bool,
}

const TAG_SMEM_BIT: u64 = 1u64 << 63;
const TAG_ACC_BIT: u64 = 1u64 << 62;

#[inline]
fn make_smem_tag(base: u16, off: u64) -> u64 {
  TAG_SMEM_BIT | (u64::from(base) << 32) | (off & 0xFFFF_FFFF)
}

#[inline]
fn make_acc_tag(lane: usize, acc_id: u32, byte: usize) -> u64 {
  TAG_ACC_BIT | ((lane as u64) << 40) | ((u64::from(acc_id) & 0xFFFF_FFFF) << 8) | (byte as u64)
}

impl<'a> WarpSim<'a> {
  fn new(kernel: &'a KernelIr<'a>, warp_id: u32, track_tags: bool) -> Self {
    let (reg_map, n) = intern_scoped_regs(kernel);
    let raw_dims = kernel.directives.reqntid.or(kernel.directives.maxntid).unwrap_or([128, 1, 1]);
    let cta_dims = [u64::from(raw_dims[0].max(1)), u64::from(raw_dims[1].max(1)), u64::from(raw_dims[2].max(1))];
    Self {
      warp_id: u64::from(warp_id),
      cta_dims,
      reg_map,
      lane_pool: Vec::with_capacity(64),
      state: WarpState::new(n, track_tags),
      next_anon_base: 1,
      track_tags,
    }
  }

  #[inline]
  fn expand_val(&self, v: RegVal) -> RegSlot {
    match v {
      RegVal::Unknown => RegSlot::default(),
      RegVal::Uniform(x) => RegSlot { kind: ValKind::Concrete, lanes: Lanes::splat(x) },
      RegVal::UniformBase(b, x) => RegSlot { kind: ValKind::BasePtr(b), lanes: Lanes::splat(x) },
      RegVal::LaneVec(idx) => RegSlot { kind: ValKind::Concrete, lanes: self.lane_pool[idx as usize] },
      RegVal::LaneBase(b, idx) => RegSlot { kind: ValKind::BasePtr(b), lanes: self.lane_pool[idx as usize] },
    }
  }

  #[inline]
  fn intern_slot(&mut self, s: RegSlot) -> RegVal {
    match s.kind {
      ValKind::Unknown => RegVal::Unknown,
      ValKind::Concrete => {
        let v0 = s.lanes.0[0];
        if s.lanes.0[1..].iter().all(|&x| x == v0) {
          RegVal::Uniform(v0)
        } else {
          let idx = self.lane_pool.len() as u32;
          self.lane_pool.push(s.lanes);
          RegVal::LaneVec(idx)
        }
      }
      ValKind::BasePtr(b) => {
        let v0 = s.lanes.0[0];
        if s.lanes.0[1..].iter().all(|&x| x == v0) {
          RegVal::UniformBase(b, v0)
        } else {
          let idx = self.lane_pool.len() as u32;
          self.lane_pool.push(s.lanes);
          RegVal::LaneBase(b, idx)
        }
      }
    }
  }

  #[inline]
  fn lookup(&self, r: &str, sc: usize) -> Option<usize> {
    if r == "_" || is_ptx_special_reg(r) {
      return None;
    }
    self.reg_map.get(&(sc, strip_vec_lane(r))).map(|&id| id as usize)
  }

  #[inline]
  fn alloc_anon_base(&mut self) -> u16 {
    let b = self.next_anon_base;
    self.next_anon_base = if b >= 0x7FFE { 1 } else { b + 1 };
    b
  }

  fn eval_sym_expr(&self, expr: &str) -> RegSlot {
    let s = expr.trim();
    // Strip optional `generic(...)` wrapper used in NVPTX symbol expressions.
    let (inner, trailing) = if let Some(rest) = s.strip_prefix("generic(") {
      if let Some((inside, after)) = rest.split_once(')') {
        (inside.trim(), after.trim())
      } else {
        (s, "")
      }
    } else {
      (s, "")
    };
    let split_pos = inner.find(['+', '-']).unwrap_or(inner.len());
    let sym = inner[..split_pos].trim();
    if sym.is_empty() {
      return RegSlot::default();
    }
    let sum_terms = |part: &str| -> u64 {
      let mut acc = 0i64;
      let bytes = part.as_bytes();
      let mut i = 0;
      while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
          i += 1;
        }
        if i >= bytes.len() {
          break;
        }
        let mut sign = 1i64;
        while i < bytes.len() && matches!(bytes[i], b'+' | b'-' | b' ' | b'\t') {
          if bytes[i] == b'-' {
            sign = -sign;
          }
          i += 1;
        }
        let start = i;
        while i < bytes.len() && !matches!(bytes[i], b'+' | b'-') {
          i += 1;
        }
        if let Some(v) = crate::ir::parse_ptx_int(part[start..i].trim()) {
          acc = acc.wrapping_add(v.wrapping_mul(sign));
        }
      }
      acc as u64
    };
    let off = sum_terms(&inner[split_pos..]).wrapping_add(sum_terms(trailing));
    RegSlot { kind: ValKind::BasePtr(canonical_sym_base(sym)), lanes: Lanes::splat(off) }
  }

  fn eval_operand(&self, op: &Operand<'a>, sc: usize) -> RegSlot {
    if let Some(v) = op.as_i64() {
      return RegSlot { kind: ValKind::Concrete, lanes: Lanes::splat(v as u64) };
    }
    match op {
      Operand::Reg(r) => self.eval_reg_name(r, sc),
      Operand::Ident(sym) => self.eval_sym_expr(sym),
      Operand::SymExpr(expr) => self.eval_sym_expr(expr),
      _ => RegSlot::default(),
    }
  }

  #[inline]
  fn eval_reg_name(&self, r: &str, sc: usize) -> RegSlot {
    let [nx, ny, nz] = self.cta_dims;
    let cta_threads = nx.saturating_mul(ny).saturating_mul(nz);
    let base = self.warp_id * 32;
    match r {
      "%laneid" => RegSlot { kind: ValKind::Concrete, lanes: Lanes::lane_ids() },
      "%tid.x" => RegSlot { kind: ValKind::Concrete, lanes: Lanes::from_fn(|i| (base + i as u64) % nx) },
      "%tid.y" => RegSlot { kind: ValKind::Concrete, lanes: Lanes::from_fn(|i| ((base + i as u64) / nx) % ny) },
      "%tid.z" => RegSlot {
        kind: ValKind::Concrete,
        lanes: Lanes::from_fn(|i| ((base + i as u64) / (nx * ny)) % nz),
      },
      "%ctaid.x" | "%ctaid.y" | "%ctaid.z" => {
        RegSlot { kind: ValKind::Concrete, lanes: Lanes::splat(0) }
      }
      "%warpid" => RegSlot { kind: ValKind::Concrete, lanes: Lanes::splat(self.warp_id) },
      "%nwarpid" => RegSlot { kind: ValKind::Concrete, lanes: Lanes::splat((cta_threads / 32).max(1)) },
      "%ntid.x" => RegSlot { kind: ValKind::Concrete, lanes: Lanes::splat(nx) },
      "%ntid.y" => RegSlot { kind: ValKind::Concrete, lanes: Lanes::splat(ny) },
      "%ntid.z" => RegSlot { kind: ValKind::Concrete, lanes: Lanes::splat(nz) },
      "%lanemask_lt" => {
        let mut a = [0u64; 32];
        for (i, slot) in a.iter_mut().enumerate() {
          *slot = (1u64 << i) - 1;
        }
        RegSlot { kind: ValKind::Concrete, lanes: Lanes(a) }
      }
      _ => self.lookup(r, sc).map_or(RegSlot::default(), |id| self.expand_val(self.state.reg_vals[id])),
    }
  }

  fn eval_mem_addr(&self, op: &Operand<'a>, sc: usize) -> Option<(u16, Lanes)> {
    let Operand::Mem { base, regs, offset, raw } = op else {
      return None;
    };
    let delta = offset.unwrap_or(0) as u64;
    if let Some(reg) = base {
      let slot = self.eval_reg_name(reg, sc);
      match slot.kind {
        ValKind::BasePtr(b) => {
          let mut out = slot.lanes;
          for v in &mut out.0 {
            *v = v.wrapping_add(delta);
          }
          Some((b, out))
        }
        ValKind::Concrete => {
          let mut out = slot.lanes;
          for v in &mut out.0 {
            *v = v.wrapping_add(delta);
          }
          Some((0, out))
        }
        ValKind::Unknown => None,
      }
    } else if regs.is_empty() {
      let inner = raw.trim().trim_start_matches('[').trim_end_matches(']');
      let sym = inner.split(['+', '-']).next().unwrap_or("").trim();
      let b = canonical_sym_base(sym);
      Some((b, Lanes::splat(delta)))
    } else {
      None
    }
  }

  #[inline]
  fn active_mask_for(&self, inst: &Instruction<'a>, sc: usize) -> u32 {
    let Some(p) = &inst.predicate else {
      return 0xFFFF_FFFFu32;
    };
    let Some(id) = self.lookup(p.reg, sc) else {
      return 0xFFFF_FFFFu32;
    };
    if !self.state.pred_known[id] {
      return 0xFFFF_FFFFu32;
    }
    if p.negated { !self.state.pred_mask[id] } else { self.state.pred_mask[id] }
  }

  #[inline]
  fn clear_tags_masked(&mut self, id: usize, mask: u32) {
    if !self.track_tags {
      return;
    }
    if mask == 0xFFFF_FFFFu32 {
      self.state.reg_tags[id] = [[0u64; 8]; 32];
    } else {
      for (l, lane_t) in self.state.reg_tags[id].iter_mut().enumerate() {
        if (mask & (1u32 << l)) != 0 {
          *lane_t = [0u64; 8];
        }
      }
    }
  }

  #[inline]
  fn write_reg(&mut self, r: &str, sc: usize, val: RegSlot, mask: u32) {
    let Some(id) = self.lookup(r, sc) else {
      return;
    };
    self.state.pred_known[id] = false;
    self.clear_tags_masked(id, mask);
    if mask == 0xFFFF_FFFFu32 {
      self.state.reg_vals[id] = self.intern_slot(val);
    } else if mask != 0 {
      let cur = self.expand_val(self.state.reg_vals[id]);
      if cur.kind == val.kind {
        let mut merged = cur;
        for l in 0..32 {
          if (mask & (1u32 << l)) != 0 {
            merged.lanes.0[l] = val.lanes.0[l];
          }
        }
        self.state.reg_vals[id] = self.intern_slot(merged);
      } else {
        self.state.reg_vals[id] = RegVal::Unknown;
      }
    }
  }

  #[inline]
  fn clear_pred(&mut self, r: &str, sc: usize) {
    if let Some(id) = self.lookup(r, sc) {
      self.state.pred_known[id] = false;
    }
  }

  fn step_inst(&mut self, inst: &Instruction<'a>, sc: usize) {
    let mask = self.active_mask_for(inst, sc);
    if mask == 0 {
      return;
    }
    match inst.opcode {
      "mov" => self.step_mov(inst, sc, mask),
      "cvta" => {
        if let (Some(Operand::Reg(dst)), Some(src)) = (inst.operands.first(), inst.operands.get(1)) {
          let mut v = self.eval_operand(src, sc);
          if v.kind == ValKind::Unknown {
            v = RegSlot { kind: ValKind::BasePtr(self.alloc_anon_base()), lanes: Lanes::splat(0) };
          }
          self.write_reg(dst, sc, v, mask);
        }
      }
      "cvt" => self.step_cvt(inst, sc, mask),
      "add" | "sub" | "mul" | "and" | "or" | "xor" | "shl" | "shr" | "div" | "rem" => {
        // Save acc tag before `step_binop` wipes dst tags (critical for in-place `mul.f32 %f0, %f0, %scale`).
        let saved_tags = if self.track_tags && inst.dtype.is_some_and(DataType::is_float) {
          self.find_acc_src_id(inst, sc).map(|sid| self.state.reg_tags[sid])
        } else {
          None
        };
        self.step_binop(inst, sc, mask);
        if let (Some(Operand::Reg(dst)), Some(tags)) = (inst.operands.first(), saved_tags) {
          if let Some(did) = self.lookup(dst, sc) {
            self.write_tags_masked(did, &tags, mask);
          }
        }
      }
      "fma" | "max" | "min" => {
        // Save acc tag before clearing dst in case dst aliases a source operand.
        let acc_sid = if self.track_tags && inst.dtype.is_some_and(DataType::is_float) {
          self.find_acc_src_id(inst, sc)
        } else {
          None
        };
        let saved_tags = acc_sid.map(|sid| self.state.reg_tags[sid]);
        inst.for_each_dst_reg(|d| self.write_reg(d, sc, RegSlot::default(), mask));
        if let (Some(Operand::Reg(dst)), Some(tags)) = (inst.operands.first(), saved_tags) {
          if let Some(did) = self.lookup(dst, sc) {
            self.write_tags_masked(did, &tags, mask);
          }
        }
      }
      "mad" => self.step_mad(inst, sc, mask),
      "not" => {
        if let (Some(Operand::Reg(dst)), Some(src)) = (inst.operands.first(), inst.operands.get(1)) {
          if inst.dtype == Some(DataType::Pred) {
            if let Operand::Reg(sr) = src {
              if let (Some(did), Some(sid)) = (self.lookup(dst, sc), self.lookup(sr, sc)) {
                if inst.predicate.is_none() && self.state.pred_known[sid] {
                  self.state.pred_known[did] = true;
                  self.state.pred_mask[did] = !self.state.pred_mask[sid];
                  return;
                }
              }
            }
            self.write_reg(dst, sc, RegSlot::default(), mask);
            return;
          }
          let v = self.eval_operand(src, sc);
          if v.kind == ValKind::Concrete {
            let bits = inst.dtype.map_or(32, DataType::bit_width);
            let mut l = v.lanes;
            for x in &mut l.0 {
              *x = mask_int(!*x, bits, false);
            }
            self.write_reg(dst, sc, RegSlot { kind: ValKind::Concrete, lanes: l }, mask);
          } else {
            self.write_reg(dst, sc, RegSlot::default(), mask);
          }
        }
      }
      "lop3" => self.step_lop3(inst, sc, mask),
      "prmt" => self.step_prmt(inst, sc, mask),
      "setp" => self.step_setp(inst, sc),
      "selp" => self.step_selp(inst, sc, mask),
      "shfl" => self.step_shfl(inst, sc, mask),
      "ld" => {
        if inst.state_space == StateSpace::Param {
          if let Some(Operand::Reg(dst)) = inst.operands.first() {
            let b = self.alloc_anon_base();
            self.write_reg(dst, sc, RegSlot { kind: ValKind::BasePtr(b), lanes: Lanes::splat(0) }, mask);
          } else {
            inst.for_each_dst_reg(|d| self.write_reg(d, sc, RegSlot::default(), mask));
          }
        } else {
          inst.for_each_dst_reg(|d| self.write_reg(d, sc, RegSlot::default(), mask));
        }
      }
      "elect" => {
        if let Some(op0) = inst.operands.first() {
          match op0 {
            Operand::RegPair(r0, p) => {
              self.write_reg(r0, sc, RegSlot::default(), mask);
              if let Some(id) = self.lookup(p, sc) {
                if inst.predicate.is_none() {
                  self.state.pred_known[id] = true;
                  self.state.pred_mask[id] = 1u32;
                } else {
                  self.state.pred_known[id] = false;
                }
              }
            }
            Operand::Reg(p) => {
              if let Some(id) = self.lookup(p, sc) {
                if inst.predicate.is_none() {
                  self.state.pred_known[id] = true;
                  self.state.pred_mask[id] = 1u32;
                } else {
                  self.state.pred_known[id] = false;
                }
              }
            }
            _ => {}
          }
        }
      }
      _ => {
        inst.for_each_dst_reg(|d| self.write_reg(d, sc, RegSlot::default(), mask));
      }
    }
  }

  #[inline]
  fn write_tags_masked(&mut self, did: usize, src: &RegTags, mask: u32) {
    if mask == 0xFFFF_FFFFu32 {
      self.state.reg_tags[did] = *src;
    } else {
      for (l, (dst_l, src_l)) in self.state.reg_tags[did].iter_mut().zip(src.iter()).enumerate() {
        if (mask & (1u32 << l)) != 0 {
          *dst_l = *src_l;
        }
      }
    }
  }

  fn step_cvt(&mut self, inst: &Instruction<'a>, sc: usize, mask: u32) {
    let (Some(Operand::Reg(dst)), Some(src)) = (inst.operands.first(), inst.operands.get(1)) else {
      return;
    };
    // Parse destination and source dtypes from `cvt.<rnd>.<dst>.<src>` modifiers.
    let mut dt_first: Option<DataType> = None;
    let mut dt_last: Option<DataType> = None;
    for &m in &inst.modifiers {
      if let Some(dt) = DataType::parse(m) {
        if dt_first.is_none() {
          dt_first = Some(dt);
        }
        dt_last = Some(dt);
      }
    }
    let dst_dt = dt_first.or(inst.dtype);
    let src_dt = dt_last.or(dst_dt);
    let is_fp = dst_dt.is_some_and(DataType::is_float) || src_dt.is_some_and(DataType::is_float);

    let out = if is_fp {
      RegSlot::default()
    } else {
      let v = self.eval_operand(src, sc);
      if v.kind == ValKind::Concrete {
        let src_bits = src_dt.map_or(32, DataType::bit_width);
        let src_signed = matches!(src_dt, Some(DataType::S8 | DataType::S16 | DataType::S32 | DataType::S64));
        let dst_bits = dst_dt.map_or(32, DataType::bit_width);
        let dst_signed = matches!(dst_dt, Some(DataType::S8 | DataType::S16 | DataType::S32 | DataType::S64));
        let lanes = Lanes::from_fn(|l| {
          let narrowed = if src_signed { sext(v.lanes.0[l], src_bits) as u64 } else { mask_int(v.lanes.0[l], src_bits, false) };
          mask_int(narrowed, dst_bits, dst_signed)
        });
        RegSlot { kind: ValKind::Concrete, lanes }
      } else {
        v
      }
    };

    // Compute tags before `write_reg` (which clears dst tags) so `dst == src` aliasing is safe.
    let new_tags = if self.track_tags {
      if let (Operand::Reg(s1), Some(Operand::Reg(s2))) = (src, inst.operands.get(2)) {
        if let (Some(id1), Some(id2)) = (self.lookup(s1, sc), self.lookup(s2, sc)) {
          let half_bytes = (dst_dt.map_or(32, DataType::bit_width) / 16).clamp(1, 4) as usize;
          let mut packed = [[0u64; 8]; 32];
          for (l, dst_l) in packed.iter_mut().enumerate() {
            let t1 = &self.state.reg_tags[id1][l];
            let t2 = &self.state.reg_tags[id2][l];
            dst_l[..half_bytes].copy_from_slice(&t2[..half_bytes]);
            dst_l[half_bytes..2 * half_bytes].copy_from_slice(&t1[..half_bytes]);
          }
          Some(packed)
        } else {
          None
        }
      } else if let Operand::Reg(sr) = src {
        self.lookup(sr, sc).map(|sid| self.state.reg_tags[sid])
      } else {
        None
      }
    } else {
      None
    };

    self.write_reg(dst, sc, out, mask);
    if let (Some(did), Some(tags)) = (self.lookup(dst, sc), new_tags) {
      self.write_tags_masked(did, &tags, mask);
    }
  }

  fn step_mov(&mut self, inst: &Instruction<'a>, sc: usize, mask: u32) {
    let (Some(op0), Some(op1)) = (inst.operands.first(), inst.operands.get(1)) else {
      return;
    };
    match (op0, op1) {
      (Operand::Reg(dst), src) => {
        if inst.dtype == Some(DataType::Pred) {
          if let Operand::Reg(sr) = src {
            if let (Some(did), Some(sid)) = (self.lookup(dst, sc), self.lookup(sr, sc)) {
              if inst.predicate.is_none() && self.state.pred_known[sid] {
                self.state.pred_known[did] = true;
                self.state.pred_mask[did] = self.state.pred_mask[sid];
                return;
              }
            }
          }
          self.write_reg(dst, sc, RegSlot::default(), mask);
          return;
        }
        match src {
          Operand::Vec(regs) if regs.len() == 2 || regs.len() == 4 => {
            let n_lanes = regs.len();
            let shift = (inst.dtype.map_or(32, DataType::bit_width) / (n_lanes as u32)).clamp(8, 32) as usize;
            let low_mask = (1u64 << shift) - 1;
            let mut all_concrete = true;
            let mut slots = [RegSlot::default(); 4];
            for (i, r) in regs.iter().enumerate() {
              slots[i] = self.eval_reg_name(r, sc);
              if slots[i].kind != ValKind::Concrete {
                all_concrete = false;
              }
            }
            let val = if all_concrete {
              RegSlot {
                kind: ValKind::Concrete,
                lanes: Lanes::from_fn(|l| {
                  let mut acc = 0u64;
                  for (i, s) in slots.iter().enumerate().take(n_lanes) {
                    let sh = i * shift;
                    if sh < 64 {
                      acc |= (s.lanes.0[l] & low_mask) << sh;
                    }
                  }
                  acc
                }),
              }
            } else {
              RegSlot::default()
            };
            let packed = if self.track_tags {
              let bytes_per = (shift / 8).min(8);
              let mut ids = [None; 4];
              for (i, r) in regs.iter().enumerate() {
                ids[i] = self.lookup(r, sc);
              }
              let mut out = [[0u64; 8]; 32];
              for (l, dst_t) in out.iter_mut().enumerate() {
                for (i, id_opt) in ids.iter().enumerate().take(n_lanes) {
                  for bi in 0..bytes_per {
                    let dst_bi = i * bytes_per + bi;
                    if dst_bi < 8 {
                      dst_t[dst_bi] = id_opt.map_or(0, |id| self.state.reg_tags[id][l][bi]);
                    }
                  }
                }
              }
              Some(out)
            } else {
              None
            };
            self.write_reg(dst, sc, val, mask);
            if let (Some(did), Some(tags)) = (self.lookup(dst, sc), packed) {
              self.write_tags_masked(did, &tags, mask);
            }
          }
          _ => {
            let v = self.eval_operand(src, sc);
            let src_id = if self.track_tags {
              if let Operand::Reg(sr) = src { self.lookup(sr, sc) } else { None }
            } else {
              None
            };
            let did_opt = self.lookup(dst, sc);
            let aliased = src_id.is_some() && src_id == did_opt;
            if aliased {
              // Self-move `mov %r, %r`: preserve tags without wiping or copying!
              return;
            }
            self.write_reg(dst, sc, v, mask);
            if let (Some(did), Some(sid)) = (did_opt, src_id) {
              if mask == 0xFFFF_FFFFu32 {
                self.state.reg_tags[did] = self.state.reg_tags[sid];
              } else {
                for l in 0..32 {
                  if (mask & (1u32 << l)) != 0 {
                    self.state.reg_tags[did][l] = self.state.reg_tags[sid][l];
                  }
                }
              }
            }
          }
        }
      }
      // Unpack `{lo, hi}` or `{b0, b1, b2, b3}` from one register (aliasing-safe!).
      (Operand::Vec(dsts), Operand::Reg(src)) if !dsts.is_empty() => {
        let v = self.eval_reg_name(src, sc);
        let shift = (inst.dtype.map_or(32, DataType::bit_width) / (dsts.len() as u32)).clamp(8, 32) as usize;
        let lane_mask = (1u64 << shift) - 1;
        let src_tags = if self.track_tags {
          self.lookup(src, sc).map(|sid| self.state.reg_tags[sid])
        } else {
          None
        };
        let bytes_per = (shift / 8).min(8);
        for (i, d) in dsts.iter().enumerate() {
          let sh = i * shift;
          let dv = if v.kind == ValKind::Concrete && sh < 64 {
            RegSlot {
              kind: ValKind::Concrete,
              lanes: Lanes::from_fn(|l| (v.lanes.0[l] >> sh) & lane_mask),
            }
          } else {
            RegSlot::default()
          };
          self.write_reg(d, sc, dv, mask);
          if let (Some(did), Some(src_t)) = (self.lookup(d, sc), src_tags.as_ref()) {
            for (l, src_l) in src_t.iter().enumerate() {
              if (mask & (1u32 << l)) != 0 {
                let mut lane_t = [0u64; 8];
                for (bi, slot) in lane_t.iter_mut().enumerate().take(bytes_per) {
                  let src_bi = i * bytes_per + bi;
                  if src_bi < 8 {
                    *slot = src_l[src_bi];
                  }
                }
                self.state.reg_tags[did][l] = lane_t;
              }
            }
          }
        }
      }
      _ => {}
    }
  }

  fn step_binop(&mut self, inst: &Instruction<'a>, sc: usize, mask: u32) {
    let (Some(Operand::Reg(dst)), Some(op1), Some(op2)) =
      (inst.operands.first(), inst.operands.get(1), inst.operands.get(2))
    else {
      return;
    };
    // Exact 32-lane predicate logic (`and.pred`, `or.pred`, `xor.pred`).
    if inst.dtype == Some(DataType::Pred) && matches!(inst.opcode, "and" | "or" | "xor") {
      if inst.predicate.is_none() {
        if let (Operand::Reg(r1), Operand::Reg(r2)) = (op1, op2) {
          if let (Some(did), Some(id1), Some(id2)) =
            (self.lookup(dst, sc), self.lookup(r1, sc), self.lookup(r2, sc))
          {
            if self.state.pred_known[id1] && self.state.pred_known[id2] {
              let m1 = self.state.pred_mask[id1];
              let m2 = self.state.pred_mask[id2];
              self.state.pred_known[did] = true;
              self.state.pred_mask[did] = match inst.opcode {
                "and" => m1 & m2,
                "or" => m1 | m2,
                _ => m1 ^ m2,
              };
              return;
            }
          }
        }
      }
      self.write_reg(dst, sc, RegSlot::default(), mask);
      return;
    }

    if inst.dtype.is_some_and(DataType::is_float) {
      self.write_reg(dst, sc, RegSlot::default(), mask);
      return;
    }

    let bits = inst.dtype.map_or(32, DataType::bit_width);
    if bits > 64 {
      self.write_reg(dst, sc, RegSlot::default(), mask);
      return;
    }
    let a = self.eval_operand(op1, sc);
    let b = self.eval_operand(op2, sc);
    let signed = matches!(inst.dtype, Some(DataType::S8 | DataType::S16 | DataType::S32 | DataType::S64));
    let is_wide = inst.opcode == "mul" && inst.has_exact_mod("wide");
    let is_hi = inst.opcode == "mul" && inst.has_exact_mod("hi");
    let out_bits = if is_wide { (bits * 2).min(64) } else { bits };

    let res = match (inst.opcode, a.kind, b.kind) {
      ("add", ValKind::BasePtr(base), ValKind::Concrete) => RegSlot {
        kind: ValKind::BasePtr(base),
        lanes: Lanes::zip_with(a.lanes, b.lanes, u64::wrapping_add),
      },
      ("add", ValKind::Concrete, ValKind::BasePtr(base)) => RegSlot {
        kind: ValKind::BasePtr(base),
        lanes: Lanes::zip_with(b.lanes, a.lanes, u64::wrapping_add),
      },
      ("sub", ValKind::BasePtr(base), ValKind::Concrete) => RegSlot {
        kind: ValKind::BasePtr(base),
        lanes: Lanes::zip_with(a.lanes, b.lanes, u64::wrapping_sub),
      },
      ("sub", ValKind::BasePtr(b1), ValKind::BasePtr(b2)) if b1 == b2 => RegSlot {
        kind: ValKind::Concrete,
        lanes: Lanes::zip_with(a.lanes, b.lanes, u64::wrapping_sub),
      },
      ("xor", ValKind::BasePtr(base), ValKind::Concrete)
        if b.lanes.0.iter().all(|&v| v < 4096) =>
      {
        RegSlot {
          kind: ValKind::BasePtr(base),
          lanes: Lanes::zip_with(a.lanes, b.lanes, |x, y| x ^ y),
        }
      }
      ("xor", ValKind::Concrete, ValKind::BasePtr(base))
        if a.lanes.0.iter().all(|&v| v < 4096) =>
      {
        RegSlot {
          kind: ValKind::BasePtr(base),
          lanes: Lanes::zip_with(b.lanes, a.lanes, |x, y| x ^ y),
        }
      }
      (op, ValKind::Concrete, ValKind::Concrete) => RegSlot {
        kind: ValKind::Concrete,
        lanes: Lanes::zip_with(a.lanes, b.lanes, |x, y| {
          let v = match op {
            "add" => x.wrapping_add(y),
            "sub" => x.wrapping_sub(y),
            "mul" => eval_mul(x, y, bits, signed, is_hi),
            "and" => x & y,
            "or" => x | y,
            "xor" => x ^ y,
            "shl" => {
              let sh = y & 0xFFFF_FFFF;
              if sh >= u64::from(bits) { 0 } else { mask_int(x, bits, false).wrapping_shl(sh as u32) }
            }
            "shr" => {
              let sh = y & 0xFFFF_FFFF;
              if signed {
                let sx = sext(x, bits);
                if sh >= u64::from(bits) {
                  if sx < 0 { !0u64 } else { 0u64 }
                } else {
                  (sx >> (sh as u32)) as u64
                }
              } else if sh >= u64::from(bits) {
                0
              } else {
                mask_int(x, bits, false) >> (sh as u32)
              }
            }
            "div" => {
              let denom = if signed { sext(y, bits) as u64 } else { mask_int(y, bits, false) };
              if denom == 0 {
                0
              } else if signed {
                sext(x, bits).wrapping_div(sext(y, bits)) as u64
              } else {
                mask_int(x, bits, false) / mask_int(y, bits, false)
              }
            }
            "rem" => {
              let denom = if signed { sext(y, bits) as u64 } else { mask_int(y, bits, false) };
              if denom == 0 {
                0
              } else if signed {
                sext(x, bits).wrapping_rem(sext(y, bits)) as u64
              } else {
                mask_int(x, bits, false) % mask_int(y, bits, false)
              }
            }
            _ => 0,
          };
          mask_int(v, out_bits, signed)
        }),
      },
      _ => RegSlot::default(),
    };
    self.write_reg(dst, sc, res, mask);
  }

  fn step_mad(&mut self, inst: &Instruction<'a>, sc: usize, mask: u32) {
    let (Some(Operand::Reg(dst)), Some(op1), Some(op2), Some(op3)) = (
      inst.operands.first(),
      inst.operands.get(1),
      inst.operands.get(2),
      inst.operands.get(3),
    ) else {
      return;
    };
    if inst.dtype.is_some_and(DataType::is_float) {
      let saved_tags = if self.track_tags {
        self.find_acc_src_id(inst, sc).map(|sid| self.state.reg_tags[sid])
      } else {
        None
      };
      self.write_reg(dst, sc, RegSlot::default(), mask);
      if let (Some(did), Some(tags)) = (self.lookup(dst, sc), saved_tags) {
        self.write_tags_masked(did, &tags, mask);
      }
      return;
    }
    let bits = inst.dtype.map_or(32, DataType::bit_width);
    if bits > 64 {
      self.write_reg(dst, sc, RegSlot::default(), mask);
      return;
    }
    let a = self.eval_operand(op1, sc);
    let b = self.eval_operand(op2, sc);
    let c = self.eval_operand(op3, sc);
    let signed = matches!(inst.dtype, Some(DataType::S8 | DataType::S16 | DataType::S32 | DataType::S64));
    let is_wide = inst.has_exact_mod("wide");
    let is_hi = inst.has_exact_mod("hi");
    let out_bits = if is_wide { (bits * 2).min(64) } else { bits };
    let res = match (a.kind, b.kind, c.kind) {
      (ValKind::Concrete, ValKind::Concrete, ValKind::BasePtr(base)) => RegSlot {
        kind: ValKind::BasePtr(base),
        lanes: Lanes::from_fn(|i| {
          let prod = mask_int(eval_mul(a.lanes.0[i], b.lanes.0[i], bits, signed, is_hi), out_bits, signed);
          c.lanes.0[i].wrapping_add(prod)
        }),
      },
      (ValKind::Concrete, ValKind::Concrete, ValKind::Concrete) => RegSlot {
        kind: ValKind::Concrete,
        lanes: Lanes::from_fn(|i| {
          let prod = eval_mul(a.lanes.0[i], b.lanes.0[i], bits, signed, is_hi);
          mask_int(prod.wrapping_add(c.lanes.0[i]), out_bits, signed)
        }),
      },
      _ => RegSlot::default(),
    };
    self.write_reg(dst, sc, res, mask);
  }

  fn step_lop3(&mut self, inst: &Instruction<'a>, sc: usize, mask: u32) {
    let (Some(Operand::Reg(dst)), Some(op1), Some(op2), Some(op3), Some(op4)) = (
      inst.operands.first(),
      inst.operands.get(1),
      inst.operands.get(2),
      inst.operands.get(3),
      inst.operands.get(4),
    ) else {
      return;
    };
    let Some(imm) = op4.as_i64() else {
      self.write_reg(dst, sc, RegSlot::default(), mask);
      return;
    };
    let a = self.eval_operand(op1, sc);
    let b = self.eval_operand(op2, sc);
    let c = self.eval_operand(op3, sc);
    if a.kind == ValKind::Concrete && b.kind == ValKind::Concrete && c.kind == ValKind::Concrete {
      let lut = (imm & 0xFF) as u8;
      let lanes = Lanes::from_fn(|i| {
        u64::from(eval_lop3(a.lanes.0[i] as u32, b.lanes.0[i] as u32, c.lanes.0[i] as u32, lut))
      });
      self.write_reg(dst, sc, RegSlot { kind: ValKind::Concrete, lanes }, mask);
    } else {
      self.write_reg(dst, sc, RegSlot::default(), mask);
    }
  }

  fn step_prmt(&mut self, inst: &Instruction<'a>, sc: usize, mask: u32) {
    let (Some(Operand::Reg(dst)), Some(op1), Some(op2), Some(op3)) = (
      inst.operands.first(),
      inst.operands.get(1),
      inst.operands.get(2),
      inst.operands.get(3),
    ) else {
      return;
    };
    let a = self.eval_operand(op1, sc);
    let b = self.eval_operand(op2, sc);
    let sel = self.eval_operand(op3, sc);
    let out_tags = if self.track_tags && sel.kind == ValKind::Concrete {
      let id_a = match op1 {
        Operand::Reg(r) => self.lookup(r, sc),
        _ => None,
      };
      let id_b = match op2 {
        Operand::Reg(r) => self.lookup(r, sc),
        _ => None,
      };
      let mut out = [[0u64; 8]; 32];
      for (l, dst_l) in out.iter_mut().enumerate() {
        let s = sel.lanes.0[l] as u32;
        for (bi, slot) in dst_l.iter_mut().enumerate().take(4) {
          let idx = ((s >> (bi * 4)) & 7) as usize;
          *slot = if idx < 4 {
            id_a.map_or(0, |id| self.state.reg_tags[id][l][idx])
          } else {
            id_b.map_or(0, |id| self.state.reg_tags[id][l][idx - 4])
          };
        }
      }
      Some(out)
    } else {
      None
    };

    if a.kind == ValKind::Concrete && b.kind == ValKind::Concrete && sel.kind == ValKind::Concrete {
      let lanes = Lanes::from_fn(|i| {
        u64::from(eval_prmt(a.lanes.0[i] as u32, b.lanes.0[i] as u32, sel.lanes.0[i] as u32))
      });
      self.write_reg(dst, sc, RegSlot { kind: ValKind::Concrete, lanes }, mask);
    } else {
      self.write_reg(dst, sc, RegSlot::default(), mask);
    }
    if let (Some(did), Some(tags)) = (self.lookup(dst, sc), out_tags) {
      self.write_tags_masked(did, &tags, mask);
    }
  }

  fn step_setp(&mut self, inst: &Instruction<'a>, sc: usize) {
    let (dst, secondary_pred) = match inst.operands.first() {
      Some(Operand::Reg(d)) => (*d, None),
      Some(Operand::RegPair(d, q)) => (*d, Some(*q)),
      _ => return,
    };
    if let Some(q) = secondary_pred {
      self.clear_pred(q, sc);
    }
    let Some(id) = self.lookup(dst, sc) else {
      return;
    };
    // Bail to unknown on guarded `setp`, FP comparisons, or boolean-combined `setp.*.and/or/xor`.
    if inst.predicate.is_some()
      || inst.operands.len() != 3
      || inst.dtype.is_some_and(DataType::is_float)
    {
      self.state.pred_known[id] = false;
      return;
    }
    let (Some(op1), Some(op2)) = (inst.operands.get(1), inst.operands.get(2)) else {
      self.state.pred_known[id] = false;
      return;
    };
    let cmp = if inst.has_exact_mod("eq") {
      0
    } else if inst.has_exact_mod("ne") {
      1
    } else if inst.has_exact_mod("lt") || inst.has_exact_mod("lo") {
      2
    } else if inst.has_exact_mod("le") || inst.has_exact_mod("ls") {
      3
    } else if inst.has_exact_mod("gt") || inst.has_exact_mod("hi") {
      4
    } else if inst.has_exact_mod("ge") || inst.has_exact_mod("hs") {
      5
    } else {
      self.state.pred_known[id] = false;
      return;
    };
    let a = self.eval_operand(op1, sc);
    let b = self.eval_operand(op2, sc);
    if a.kind != ValKind::Concrete || b.kind != ValKind::Concrete {
      self.state.pred_known[id] = false;
      return;
    }
    let bits = inst.dtype.map_or(32, DataType::bit_width);
    let signed = matches!(inst.dtype, Some(DataType::S8 | DataType::S16 | DataType::S32 | DataType::S64));
    let mut m = 0u32;
    for l in 0..32 {
      let cond = if signed {
        let x = sext(a.lanes.0[l], bits);
        let y = sext(b.lanes.0[l], bits);
        match cmp {
          0 => x == y,
          1 => x != y,
          2 => x < y,
          3 => x <= y,
          4 => x > y,
          _ => x >= y,
        }
      } else {
        let x = mask_int(a.lanes.0[l], bits, false);
        let y = mask_int(b.lanes.0[l], bits, false);
        match cmp {
          0 => x == y,
          1 => x != y,
          2 => x < y,
          3 => x <= y,
          4 => x > y,
          _ => x >= y,
        }
      };
      if cond {
        m |= 1u32 << l;
      }
    }
    self.state.pred_known[id] = true;
    self.state.pred_mask[id] = m;
    if let Some(q) = secondary_pred {
      if let Some(qid) = self.lookup(q, sc) {
        self.state.pred_known[qid] = true;
        self.state.pred_mask[qid] = !m;
      }
    }
  }

  fn step_selp(&mut self, inst: &Instruction<'a>, sc: usize, mask: u32) {
    let (Some(Operand::Reg(dst)), Some(op1), Some(op2), Some(Operand::Reg(pred))) = (
      inst.operands.first(),
      inst.operands.get(1),
      inst.operands.get(2),
      inst.operands.get(3),
    ) else {
      return;
    };
    let a = self.eval_operand(op1, sc);
    let b = self.eval_operand(op2, sc);
    let Some(pid) = self.lookup(pred, sc) else {
      self.write_reg(dst, sc, RegSlot::default(), mask);
      return;
    };
    if !self.state.pred_known[pid] || a.kind != b.kind || a.kind == ValKind::Unknown {
      self.write_reg(dst, sc, RegSlot::default(), mask);
      return;
    }
    let pm = self.state.pred_mask[pid];
    let lanes = Lanes::from_fn(|l| if (pm & (1u32 << l)) != 0 { a.lanes.0[l] } else { b.lanes.0[l] });
    self.write_reg(dst, sc, RegSlot { kind: a.kind, lanes }, mask);
  }

  fn step_shfl(&mut self, inst: &Instruction<'a>, sc: usize, mask: u32) {
    let (dst, opt_pred) = match inst.operands.first() {
      Some(Operand::Reg(r)) => (*r, None),
      Some(Operand::RegPair(r, p)) => (*r, Some(*p)),
      _ => return,
    };
    if let Some(p) = opt_pred {
      self.clear_pred(p, sc);
    }
    let (Some(op1), Some(op2)) = (inst.operands.get(1), inst.operands.get(2)) else {
      return;
    };
    let src = self.eval_operand(op1, sc);
    let bval = self.eval_operand(op2, sc);
    let cval = inst.operands.get(3).map(|o| self.eval_operand(o, sc));
    if bval.kind != ValKind::Concrete || cval.as_ref().is_some_and(|c| c.kind != ValKind::Concrete) {
      self.write_reg(dst, sc, RegSlot::default(), mask);
      return;
    }
    let is_bfly = inst.has_exact_mod("bfly");
    let is_idx = inst.has_exact_mod("idx");
    let is_up = inst.has_exact_mod("up");
    let is_down = inst.has_exact_mod("down");
    let mut src_lane = [0usize; 32];
    for (l, slot) in src_lane.iter_mut().enumerate() {
      let b = (bval.lanes.0[l] & 31) as usize;
      let c = cval.as_ref().map_or(if is_up { 0 } else { 31 }, |cv| cv.lanes.0[l] as usize);
      let seg_mask = (c >> 8) & 31;
      let clamp = c & 31;
      let min_lane = l & seg_mask;
      let max_lane = min_lane | (clamp & !seg_mask);
      *slot = if is_bfly {
        let j = l ^ b;
        if j <= max_lane { j } else { l }
      } else if is_idx {
        let j = min_lane | (b & !seg_mask);
        if j <= max_lane { j } else { l }
      } else if is_up {
        let j = l as isize - b as isize;
        let min_bound = (min_lane | (clamp & !seg_mask)) as isize;
        if j >= min_bound { j as usize } else { l }
      } else if is_down {
        let j = l + b;
        if j <= max_lane { j } else { l }
      } else {
        l
      };
    }

    let out_tags = if self.track_tags {
      if let Operand::Reg(sr) = op1 {
        self.lookup(sr, sc).map(|sid| {
          let mut out = [[0u64; 8]; 32];
          for (dst_l, &sl) in out.iter_mut().zip(src_lane.iter()) {
            *dst_l = self.state.reg_tags[sid][sl];
          }
          out
        })
      } else {
        None
      }
    } else {
      None
    };

    if src.kind != ValKind::Unknown {
      let lanes = Lanes::from_fn(|l| src.lanes.0[src_lane[l]]);
      self.write_reg(dst, sc, RegSlot { kind: src.kind, lanes }, mask);
    } else {
      self.write_reg(dst, sc, RegSlot::default(), mask);
    }
    if let (Some(did), Some(tags)) = (self.lookup(dst, sc), out_tags) {
      self.write_tags_masked(did, &tags, mask);
    }
  }

  fn find_acc_src_id(&self, inst: &Instruction<'a>, sc: usize) -> Option<usize> {
    for op in inst.operands.iter().skip(1) {
      if let Operand::Reg(sr) = op {
        if let Some(sid) = self.lookup(sr, sc) {
          if (self.state.reg_tags[sid][0][0] & TAG_ACC_BIT) != 0 {
            return Some(sid);
          }
        }
      }
    }
    None
  }
}

#[inline]
fn eval_mul(x: u64, y: u64, bits: u32, signed: bool, hi: bool) -> u64 {
  if signed {
    let prod = i128::from(sext(x, bits)) * i128::from(sext(y, bits));
    if hi { (prod >> bits) as u64 } else { prod as u64 }
  } else {
    let prod = u128::from(mask_int(x, bits, false)) * u128::from(mask_int(y, bits, false));
    if hi { (prod >> bits) as u64 } else { prod as u64 }
  }
}

#[inline]
fn mask_int(v: u64, bits: u32, signed: bool) -> u64 {
  if bits >= 64 {
    return v;
  }
  let m = (1u64 << bits) - 1;
  if signed && (v & (1u64 << (bits - 1))) != 0 {
    (v & m) | !m
  } else {
    v & m
  }
}

#[inline]
fn sext(v: u64, bits: u32) -> i64 {
  if bits >= 64 {
    return v as i64;
  }
  let shift = 64 - bits;
  ((v << shift) as i64) >> shift
}

#[inline]
fn eval_lop3(a: u32, b: u32, c: u32, lut: u8) -> u32 {
  let mut out = 0u32;
  for bit in 0..8u8 {
    if (lut & (1u8 << bit)) != 0 {
      let ma = if (bit & 4) != 0 { a } else { !a };
      let mb = if (bit & 2) != 0 { b } else { !b };
      let mc = if (bit & 1) != 0 { c } else { !c };
      out |= ma & mb & mc;
    }
  }
  out
}

#[inline]
fn eval_prmt(a: u32, b: u32, sel: u32) -> u32 {
  let mut bytes = [0u8; 8];
  bytes[0..4].copy_from_slice(&a.to_le_bytes());
  bytes[4..8].copy_from_slice(&b.to_le_bytes());
  let mut out = [0u8; 4];
  for (i, dst) in out.iter_mut().enumerate() {
    let nib = ((sel >> (i * 4)) & 0xF) as usize;
    let src_b = bytes[nib & 7];
    *dst = if (nib & 8) != 0 { if (src_b & 0x80) != 0 { 0xFF } else { 0x00 } } else { src_b };
  }
  u32::from_le_bytes(out)
}

/// Propagate `sim.state` along forward RPO edges from block `bid`, pruning statically dead
/// warp-specialized branch targets when the branch predicate is known uniform across all 32 lanes.
fn propagate_to_succs<'a>(
  kernel: &'a KernelIr<'a>,
  rpo_pos: &[usize],
  bid: usize,
  sim: &mut WarpSim<'a>,
  block_in: &mut [Option<WarpState>],
) {
  let b = &kernel.blocks[bid];
  if b.succs.is_empty() {
    return;
  }
  let mut taken_only: Option<&str> = None;
  let mut skip_target: Option<&str> = None;
  if let Some(last_idx) = b.inst_range.end.checked_sub(1).filter(|&i| i >= b.inst_range.start) {
    let last = &kernel.instructions[last_idx];
    if last.opcode == "bra" {
      if let (Some(p), Some(Operand::Ident(target))) = (&last.predicate, last.operands.first()) {
        if let Some(pid) = sim.lookup(p.reg, kernel.inst_scopes[last_idx]) {
          if sim.state.pred_known[pid] {
            let taken_mask = if p.negated { !sim.state.pred_mask[pid] } else { sim.state.pred_mask[pid] };
            if taken_mask == 0 {
              skip_target = Some(*target);
            } else if taken_mask == 0xFFFF_FFFFu32 {
              taken_only = Some(*target);
            }
          }
        }
      }
    }
  }

  let cur_pos = rpo_pos[bid];
  let mut live_succs = [0usize; 8];
  let mut n_live = 0usize;
  let forward_taken_exists = taken_only
    .is_some_and(|tgt| b.succs.iter().any(|&x| rpo_pos[x] > cur_pos && kernel.blocks[x].label == Some(tgt)));
  for &s in &b.succs {
    if rpo_pos[s] <= cur_pos {
      continue; // Forward RPO pass: do not merge back-edges.
    }
    let is_loop_exit = kernel.blocks[s].loop_depth < b.loop_depth;
    let s_lbl = kernel.blocks[s].label;
    if !is_loop_exit {
      if let Some(tgt) = skip_target {
        if s_lbl == Some(tgt) && b.succs.len() > 1 {
          continue;
        }
      }
      if let Some(tgt) = taken_only {
        if forward_taken_exists && s_lbl != Some(tgt) {
          continue;
        }
      }
    }
    if n_live < live_succs.len() {
      live_succs[n_live] = s;
      n_live += 1;
    } else if let Some(existing) = &mut block_in[s] {
      existing.merge_from(&sim.state, &sim.lane_pool);
    } else {
      block_in[s] = Some(sim.state.clone());
    }
  }
  for (i, &s) in live_succs[..n_live].iter().enumerate() {
    if let Some(existing) = &mut block_in[s] {
      existing.merge_from(&sim.state, &sim.lane_pool);
    } else if i + 1 == n_live {
      // Move state into the last successor without cloning!
      block_in[s] = Some(std::mem::replace(&mut sim.state, WarpState::new(0, false)));
    } else {
      block_in[s] = Some(sim.state.clone());
    }
  }
}

fn build_rpo_pos(kernel: &KernelIr<'_>) -> Vec<usize> {
  let mut pos = vec![usize::MAX; kernel.blocks.len()];
  for (i, &bid) in kernel.rpo.iter().enumerate() {
    pos[bid] = i;
  }
  pos
}

/// Run a fast CFG-aware 32-lane warp simulation over `kernel` (RPO order) to compute exact
/// SMEM bank-conflict wavefront counts and alignment for every analyzable SMEM instruction.
pub fn analyze_warp_smem(kernel: &KernelIr<'_>, warp_id: u32) -> WarpAnalysis {
  let mut report = WarpAnalysis {
    kernel: kernel.name.to_string(),
    warp_id,
    ..WarpAnalysis::default()
  };
  let has_smem_op = kernel.instructions.iter().any(|i| {
    (matches!(i.opcode, "ld" | "st") && i.state_space == StateSpace::Shared)
      || matches!(i.opcode, "ldmatrix" | "stmatrix")
  });
  if kernel.blocks.is_empty() || kernel.instructions.is_empty() || !has_smem_op {
    return report;
  }

  let mut sim = WarpSim::new(kernel, warp_id, false);
  let rpo_pos = build_rpo_pos(kernel);
  let mut block_in: Vec<Option<WarpState>> = vec![None; kernel.blocks.len()];
  let entry_bid = kernel.rpo[0];
  block_in[entry_bid] = Some(std::mem::replace(&mut sim.state, WarpState::new(0, false)));

  for &bid in &kernel.rpo {
    let Some(st) = block_in[bid].take() else {
      continue;
    };
    sim.state = st;
    for idx in kernel.blocks[bid].inst_range.clone() {
      let inst = &kernel.instructions[idx];
      let sc = kernel.inst_scopes[idx];
      let is_smem_ld_st =
        matches!(inst.opcode, "ld" | "st") && inst.state_space == StateSpace::Shared;
      let is_matrix = matches!(inst.opcode, "ldmatrix" | "stmatrix");
      if is_smem_ld_st || is_matrix {
        let mem_op = inst.operands.iter().find(|o| matches!(o, Operand::Mem { .. }));
        if let Some(mem_op) = mem_op {
          if let Some((_, addrs)) = sim.eval_mem_addr(mem_op, sc) {
            let mask = sim.active_mask_for(inst, sc);
            let (bytes, align, bank_ways, active_mask) = if is_matrix {
              let num_m = if inst.has_exact_mod("x4") {
                4
              } else if inst.has_exact_mod("x2") {
                2
              } else {
                1
              };
              let groups = (num_m * if inst.has_exact_mod("m16n16") { 2 } else { 1 }).min(4);
              let mat_mask = if groups == 4 { 0xFFFF_FFFFu32 } else { (1u32 << (groups * 8)) - 1 };
              let eff = mask & mat_mask;
              let ways = compute_matrix_bank_ways(&addrs.0, eff, groups);
              (16u32, 16u64, ways, eff)
            } else {
              let bytes = inst.transfer_bits().div_ceil(8);
              let align = u64::from(bytes.min(16));
              let ways = compute_smem_bank_ways(&addrs.0, mask, bytes);
              (bytes, align, ways, mask)
            };
            let mut misaligned = 0u32;
            if align > 1 {
              for (l, &a) in addrs.0.iter().enumerate() {
                if (active_mask & (1u32 << l)) != 0 && (a & (align - 1)) != 0 {
                  misaligned += 1;
                }
              }
            }
            report.simulated_smem_ops += 1;
            report.max_bank_ways = report.max_bank_ways.max(bank_ways);
            if inst.loop_depth >= 1 {
              report.max_loop_bank_ways = report.max_loop_bank_ways.max(bank_ways);
            }
            if misaligned > 0 {
              report.misaligned_ops += 1;
            }
            report.accesses.push(SmemAccessInfo {
              inst_idx: idx,
              line: inst.line,
              loop_depth: inst.loop_depth,
              opcode: inst.raw_opcode.to_string(),
              bytes_per_lane: bytes,
              active_lanes: active_mask.count_ones(),
              bank_ways,
              misaligned_lanes: misaligned,
              is_matrix,
              is_store: matches!(inst.opcode, "st" | "stmatrix"),
            });
          }
        }
      }
      sim.step_inst(inst, sc);
    }
    propagate_to_succs(kernel, &rpo_pos, bid, &mut sim, &mut block_in);
  }
  report
}

// ============================================================================
// Tagged-Byte Original-vs-Edited Layout-Equivalence Differ (`--diff-layout`)
// ============================================================================

#[derive(Debug, Clone)]
struct LayoutTrace {
  mma_feeds: Vec<(Vec<RegTags>, Vec<RegTags>)>,
  smem_writes: BTreeMap<(u16, u64), u64>,
}

fn trace_kernel_layout<'a>(kernel: &'a KernelIr<'a>, warp_id: u32) -> LayoutTrace {
  let mut mma_feeds = Vec::new();
  let mut smem_writes: BTreeMap<(u16, u64), u64> = BTreeMap::new();
  if kernel.blocks.is_empty() || kernel.instructions.is_empty() {
    return LayoutTrace { mma_feeds, smem_writes };
  }

  let mut sim = WarpSim::new(kernel, warp_id, true);
  let rpo_pos = build_rpo_pos(kernel);
  let mut block_in: Vec<Option<WarpState>> = vec![None; kernel.blocks.len()];
  let entry_bid = kernel.rpo[0];
  block_in[entry_bid] = Some(std::mem::replace(&mut sim.state, WarpState::new(0, false)));
  let mut next_acc_id = 1u32;

  for &bid in &kernel.rpo {
    let Some(st) = block_in[bid].take() else {
      continue;
    };
    sim.state = st;
    for idx in kernel.blocks[bid].inst_range.clone() {
      let inst = &kernel.instructions[idx];
      let sc = kernel.inst_scopes[idx];
      let mask = sim.active_mask_for(inst, sc);
      if mask == 0 {
        continue;
      }

      if inst.opcode == "ld" && inst.state_space == StateSpace::Shared {
        let mem_op = inst.operands.iter().find(|o| matches!(o, Operand::Mem { .. }));
        let addr_info = mem_op.and_then(|o| sim.eval_mem_addr(o, sc));
        sim.step_inst(inst, sc);
        if let Some((base, addrs)) = addr_info {
          let elem_bytes = inst.dtype.map_or(4, |d| d.bit_width().div_ceil(8)) as usize;
          let mut ri = 0usize;
          inst.for_each_dst_reg(|r| {
            if let Some(did) = sim.lookup(r, sc) {
              for (l, dst_l) in sim.state.reg_tags[did].iter_mut().enumerate() {
                if (mask & (1u32 << l)) != 0 {
                  *dst_l = [0u64; 8];
                  let base_off = addrs.0[l].wrapping_add((ri * elem_bytes) as u64);
                  for (bi, slot) in dst_l.iter_mut().enumerate().take(elem_bytes.min(8)) {
                    *slot = make_smem_tag(base, base_off.wrapping_add(bi as u64));
                  }
                }
              }
            }
            ri += 1;
          });
        }
        continue;
      }

      if inst.opcode == "ldmatrix" {
        let mem_op = inst.operands.iter().find(|o| matches!(o, Operand::Mem { .. }));
        let addr_info = mem_op.and_then(|o| sim.eval_mem_addr(o, sc));
        sim.step_inst(inst, sc);
        if let Some((base, addrs)) = addr_info {
          if !inst.has_exact_mod("m16n16") {
            let trans = inst.has_exact_mod("trans");
            let mut m = 0usize;
            inst.for_each_dst_reg(|r| {
              if m < 4 {
                if let Some(did) = sim.lookup(r, sc) {
                  for (l, dst_l) in sim.state.reg_tags[did].iter_mut().enumerate() {
                    if (mask & (1u32 << l)) == 0 {
                      continue;
                    }
                    *dst_l = [0u64; 8];
                    let (row_in_m, col_pair) = (l / 4, l % 4);
                    if !trans {
                      let row_addr = addrs.0[m * 8 + row_in_m];
                      let off = row_addr.wrapping_add((col_pair * 4) as u64);
                      for (bi, slot) in dst_l.iter_mut().enumerate().take(4) {
                        *slot = make_smem_tag(base, off.wrapping_add(bi as u64));
                      }
                    } else {
                      let r0 = addrs.0[m * 8 + col_pair * 2].wrapping_add((row_in_m * 2) as u64);
                      let r1 = addrs.0[m * 8 + col_pair * 2 + 1].wrapping_add((row_in_m * 2) as u64);
                      dst_l[0] = make_smem_tag(base, r0);
                      dst_l[1] = make_smem_tag(base, r0.wrapping_add(1));
                      dst_l[2] = make_smem_tag(base, r1);
                      dst_l[3] = make_smem_tag(base, r1.wrapping_add(1));
                    }
                  }
                }
              }
              m += 1;
            });
          }
        }
        continue;
      }

      if inst.opcode == "mma" && inst.operands.len() >= 4 {
        let collect_tags = |op: &Operand<'a>| -> Vec<RegTags> {
          let mut out = Vec::new();
          op.for_each_reg(|r| {
            out.push(sim.lookup(r, sc).map_or([[0u64; 8]; 32], |id| sim.state.reg_tags[id]));
          });
          out
        };
        let a_tags = collect_tags(&inst.operands[1]);
        let b_tags = collect_tags(&inst.operands[2]);
        mma_feeds.push((a_tags, b_tags));
        sim.step_inst(inst, sc);
        inst.operands[0].for_each_reg(|r| {
          if let Some(did) = sim.lookup(r, sc) {
            let aid = next_acc_id;
            next_acc_id = next_acc_id.saturating_add(1);
            for (l, dst_l) in sim.state.reg_tags[did].iter_mut().enumerate() {
              if (mask & (1u32 << l)) != 0 {
                *dst_l = [0u64; 8];
                for (bi, slot) in dst_l.iter_mut().enumerate().take(4) {
                  *slot = make_acc_tag(l, aid, bi);
                }
              }
            }
          }
        });
        continue;
      }

      if inst.opcode == "st" && inst.state_space == StateSpace::Shared {
        let mem_op = inst.operands.first().filter(|o| matches!(o, Operand::Mem { .. }));
        if let (Some((base, addrs)), Some(val_op)) =
          (mem_op.and_then(|o| sim.eval_mem_addr(o, sc)), inst.operands.get(1))
        {
          let elem_bytes = inst.dtype.map_or(4, |d| d.bit_width().div_ceil(8)) as usize;
          let mut ri = 0usize;
          val_op.for_each_reg(|r| {
            if let Some(sid) = sim.lookup(r, sc) {
              for (l, src_l) in sim.state.reg_tags[sid].iter().enumerate() {
                if (mask & (1u32 << l)) != 0 {
                  let base_off = addrs.0[l].wrapping_add((ri * elem_bytes) as u64);
                  for (bi, &tag) in src_l.iter().enumerate().take(elem_bytes.min(8)) {
                    if tag != 0 {
                      smem_writes.insert((base, base_off.wrapping_add(bi as u64) & 0xFFFF_FFFF), tag);
                    }
                  }
                }
              }
            }
            ri += 1;
          });
        }
        sim.step_inst(inst, sc);
        continue;
      }

      if inst.opcode == "stmatrix" {
        let mem_op = inst.operands.first().filter(|o| matches!(o, Operand::Mem { .. }));
        if let (Some((base, addrs)), Some(val_op)) =
          (mem_op.and_then(|o| sim.eval_mem_addr(o, sc)), inst.operands.get(1))
        {
          if !inst.has_exact_mod("m16n16") {
            let trans = inst.has_exact_mod("trans");
            let mut m = 0usize;
            val_op.for_each_reg(|r| {
              if m < 4 {
                if let Some(sid) = sim.lookup(r, sc) {
                  for (l, src_l) in sim.state.reg_tags[sid].iter().enumerate() {
                    if (mask & (1u32 << l)) == 0 {
                      continue;
                    }
                    let (row_in_m, col_pair) = (l / 4, l % 4);
                    if !trans {
                      let off = addrs.0[m * 8 + row_in_m].wrapping_add((col_pair * 4) as u64);
                      for (bi, &tag) in src_l.iter().enumerate().take(4) {
                        if tag != 0 {
                          smem_writes.insert((base, off.wrapping_add(bi as u64) & 0xFFFF_FFFF), tag);
                        }
                      }
                    } else {
                      let r0 = addrs.0[m * 8 + col_pair * 2].wrapping_add((row_in_m * 2) as u64);
                      let r1 = addrs.0[m * 8 + col_pair * 2 + 1].wrapping_add((row_in_m * 2) as u64);
                      if src_l[0] != 0 {
                        smem_writes.insert((base, r0 & 0xFFFF_FFFF), src_l[0]);
                      }
                      if src_l[1] != 0 {
                        smem_writes.insert((base, r0.wrapping_add(1) & 0xFFFF_FFFF), src_l[1]);
                      }
                      if src_l[2] != 0 {
                        smem_writes.insert((base, r1 & 0xFFFF_FFFF), src_l[2]);
                      }
                      if src_l[3] != 0 {
                        smem_writes.insert((base, r1.wrapping_add(1) & 0xFFFF_FFFF), src_l[3]);
                      }
                    }
                  }
                }
              }
              m += 1;
            });
          }
        }
        sim.step_inst(inst, sc);
        continue;
      }

      sim.step_inst(inst, sc);
    }
    propagate_to_succs(kernel, &rpo_pos, bid, &mut sim, &mut block_in);
  }

  LayoutTrace { mma_feeds, smem_writes }
}

#[derive(Debug, Clone)]
pub struct LayoutDiffMismatch {
  pub kind: String,
  pub location: String,
  pub lane: usize,
  pub expected: String,
  pub actual: String,
}

#[derive(Debug, Clone)]
pub struct LayoutDiffReport {
  pub matched: bool,
  pub mma_ops_compared: usize,
  pub smem_bytes_compared: usize,
  pub mismatches: Vec<LayoutDiffMismatch>,
}

fn format_tag(tag: u64) -> String {
  if tag == 0 {
    "unknown".into()
  } else if (tag & TAG_SMEM_BIT) != 0 {
    let base = ((tag >> 32) & 0xFFFF) as u16;
    let off = tag & 0xFFFF_FFFF;
    format!("smem(base=0x{base:04x}, +0x{off:x})")
  } else if (tag & TAG_ACC_BIT) != 0 {
    let lane = (tag >> 40) & 0x3F;
    let acc = (tag >> 8) & 0xFFFF_FFFF;
    let b = tag & 0xFF;
    format!("acc(lane={lane}, reg={acc}, byte={b})")
  } else {
    format!("0x{tag:x}")
  }
}

/// Compare two PTX kernels' 32-lane SMEM->MMA input layouts and Acc->SMEM epilogue store footprints.
pub fn diff_warp_layouts(orig_ptx: &str, edited_ptx: &str, warp_id: u32) -> Result<LayoutDiffReport, String> {
  let m1 = parse_ptx(orig_ptx).map_err(|e| format!("orig PTX: {e}"))?;
  let m2 = parse_ptx(edited_ptx).map_err(|e| format!("edited PTX: {e}"))?;
  let k1 = m1.kernels.iter().find(|k| k.is_entry).or(m1.kernels.first()).ok_or("orig PTX has no kernel")?;
  let k2 = m2.kernels.iter().find(|k| k.is_entry).or(m2.kernels.first()).ok_or("edited PTX has no kernel")?;

  let t1 = trace_kernel_layout(k1, warp_id);
  let t2 = trace_kernel_layout(k2, warp_id);
  let mut mismatches = Vec::new();

  if t1.mma_feeds.len() != t2.mma_feeds.len() {
    mismatches.push(LayoutDiffMismatch {
      kind: "mma_count".into(),
      location: "kernel".into(),
      lane: 0,
      expected: format!("{} mma ops", t1.mma_feeds.len()),
      actual: format!("{} mma ops", t2.mma_feeds.len()),
    });
  }

  let mma_compared = t1.mma_feeds.len().min(t2.mma_feeds.len());
  for m in 0..mma_compared {
    let (a1, b1) = &t1.mma_feeds[m];
    let (a2, b2) = &t2.mma_feeds[m];
    for (op_name, regs1, regs2) in [("A", a1, a2), ("B", b1, b2)] {
      if regs1.len() != regs2.len() && mismatches.len() < 16 {
        mismatches.push(LayoutDiffMismatch {
          kind: "mma_arity".into(),
          location: format!("mma[{m}].{op_name}"),
          lane: 0,
          expected: format!("{} regs", regs1.len()),
          actual: format!("{} regs", regs2.len()),
        });
      }
      for r in 0..regs1.len().min(regs2.len()) {
        for l in 0..32 {
          if regs1[r][l][..4] != regs2[r][l][..4] && mismatches.len() < 16 {
            mismatches.push(LayoutDiffMismatch {
              kind: "mma_operand".into(),
              location: format!("mma[{m}].{op_name}[{r}]"),
              lane: l,
              expected: format!(
                "[{}, {}, {}, {}]",
                format_tag(regs1[r][l][0]),
                format_tag(regs1[r][l][1]),
                format_tag(regs1[r][l][2]),
                format_tag(regs1[r][l][3])
              ),
              actual: format!(
                "[{}, {}, {}, {}]",
                format_tag(regs2[r][l][0]),
                format_tag(regs2[r][l][1]),
                format_tag(regs2[r][l][2]),
                format_tag(regs2[r][l][3])
              ),
            });
          }
        }
      }
    }
  }

  // Preserve distinct `(base, off)` keys whenever either kernel writes to >1 SMEM buffer;
  // normalize base ID to `0` only when both kernels write to at most 1 SMEM buffer.
  let bases1: BTreeSet<u16> = t1.smem_writes.keys().map(|&(b, _)| b).collect();
  let bases2: BTreeSet<u16> = t2.smem_writes.keys().map(|&(b, _)| b).collect();
  let single_base = bases1.len() <= 1 && bases2.len() <= 1;
  let norm_writes = |w: &BTreeMap<(u16, u64), u64>| -> BTreeMap<(u16, u64), u64> {
    let mut out = BTreeMap::new();
    for (&(b, off), &tag) in w {
      out.insert((if single_base { 0 } else { b }, off), tag);
    }
    out
  };
  let w1 = norm_writes(&t1.smem_writes);
  let w2 = norm_writes(&t2.smem_writes);
  let tag_lane = |tag: u64| -> usize {
    if (tag & TAG_ACC_BIT) != 0 { ((tag >> 40) & 0x3F) as usize } else { 0 }
  };
  let mut smem_compared = 0usize;
  for (&(base, off), &exp_tag) in &w1 {
    smem_compared += 1;
    let act_tag = w2.get(&(base, off)).copied().unwrap_or(0);
    if exp_tag != act_tag && mismatches.len() < 16 {
      let loc = if single_base { format!("smem[+0x{off:x}]") } else { format!("smem(0x{base:04x})[+0x{off:x}]") };
      mismatches.push(LayoutDiffMismatch {
        kind: "smem_store".into(),
        location: loc,
        lane: tag_lane(exp_tag),
        expected: format_tag(exp_tag),
        actual: format_tag(act_tag),
      });
    }
  }
  for (&(base, off), &act_tag) in &w2 {
    if !w1.contains_key(&(base, off)) && mismatches.len() < 16 {
      smem_compared += 1;
      let loc = if single_base { format!("smem[+0x{off:x}]") } else { format!("smem(0x{base:04x})[+0x{off:x}]") };
      mismatches.push(LayoutDiffMismatch {
        kind: "smem_store".into(),
        location: loc,
        lane: tag_lane(act_tag),
        expected: "unwritten".into(),
        actual: format_tag(act_tag),
      });
    }
  }

  if mma_compared == 0 && smem_compared == 0 && mismatches.is_empty() {
    mismatches.push(LayoutDiffMismatch {
      kind: "no_comparable_ops".into(),
      location: "kernel".into(),
      lane: 0,
      expected: "at least 1 tracked mma op or tagged SMEM store".into(),
      actual: "0 comparable ops (warp 0 did not reach tracked mma/SMEM stores)".into(),
    });
  }

  Ok(LayoutDiffReport {
    matched: mismatches.is_empty(),
    mma_ops_compared: mma_compared,
    smem_bytes_compared: smem_compared,
    mismatches,
  })
}

impl WarpAnalysis {
  pub fn format_pretty(&self) -> String {
    let mut out = format!(
      "Warp sim [{}] (warp {}): {} SMEM ops simulated, max_bank_ways={} (in-loop={}), misaligned={}\n",
      self.kernel,
      self.warp_id,
      self.simulated_smem_ops,
      self.max_bank_ways,
      self.max_loop_bank_ways,
      self.misaligned_ops
    );
    for a in &self.accesses {
      if a.bank_ways >= 2 || a.misaligned_lanes > 0 {
        out.push_str(&format!(
          "  L{:<5} d={} {:<28} {:>2}B active={:<2} banks={}-way misalign={}\n",
          a.line, a.loop_depth, a.opcode, a.bytes_per_lane, a.active_lanes, a.bank_ways, a.misaligned_lanes
        ));
      }
    }
    out
  }

  pub fn to_json(&self) -> String {
    let mut s = format!(
      "{{\"kernel\":{},\"warp_id\":{},\"simulated_smem_ops\":{},\"max_bank_ways\":{},\"max_loop_bank_ways\":{},\"misaligned_ops\":{},\"accesses\":[",
      json_escape(&self.kernel),
      self.warp_id,
      self.simulated_smem_ops,
      self.max_bank_ways,
      self.max_loop_bank_ways,
      self.misaligned_ops
    );
    for (idx, a) in self.accesses.iter().enumerate() {
      if idx > 0 {
        s.push(',');
      }
      s.push_str(&format!(
        "{{\"line\":{},\"loop_depth\":{},\"opcode\":{},\"bytes_per_lane\":{},\"active_lanes\":{},\"bank_ways\":{},\"misaligned_lanes\":{}}}",
        a.line,
        a.loop_depth,
        json_escape(&a.opcode),
        a.bytes_per_lane,
        a.active_lanes,
        a.bank_ways,
        a.misaligned_lanes
      ));
    }
    s.push_str("]}");
    s
  }
}

impl LayoutDiffReport {
  pub fn format_pretty(&self) -> String {
    if self.matched {
      return format!(
        "LAYOUT MATCH (32 lanes): {} mma ops and {} SMEM store bytes identical.\n",
        self.mma_ops_compared, self.smem_bytes_compared
      );
    }
    let mut out = format!(
      "LAYOUT MISMATCH ({} difference(s), compared {} mma ops and {} SMEM bytes):\n",
      self.mismatches.len(),
      self.mma_ops_compared,
      self.smem_bytes_compared
    );
    for m in &self.mismatches {
      out.push_str(&format!(
        "  [{}] {} lane={}: expected {}, got {}\n",
        m.kind, m.location, m.lane, m.expected, m.actual
      ));
    }
    out
  }

  pub fn to_json(&self) -> String {
    let mut s = format!(
      "{{\"matched\":{},\"mma_ops_compared\":{},\"smem_bytes_compared\":{},\"mismatches\":[",
      self.matched, self.mma_ops_compared, self.smem_bytes_compared
    );
    for (idx, m) in self.mismatches.iter().enumerate() {
      if idx > 0 {
        s.push(',');
      }
      s.push_str(&format!(
        "{{\"kind\":{},\"location\":{},\"lane\":{},\"expected\":{},\"actual\":{}}}",
        json_escape(&m.kind),
        json_escape(&m.location),
        m.lane,
        json_escape(&m.expected),
        json_escape(&m.actual)
      ));
    }
    s.push_str("]}");
    s
  }
}
