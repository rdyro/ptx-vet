//! High-performance 32-lane warp address evaluator, SMEM bank-conflict analyzer, and
//! tagged-byte original-vs-edited PTX layout-equivalence differ.
//!
//! Designed for maximum CPU throughput: zero heap allocations in the 32-lane hot path,
//! dense `u32` register indexing, 32-bit predicate masks, and 32-byte aligned `[u64; 32]`
//! lane vectors that auto-vectorize cleanly under LLVM.

use std::collections::BTreeMap;

use crate::cfg::strip_vec_lane;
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

  #[inline]
  pub fn tid_x(warp_id: u64) -> Self {
    let base = warp_id * 32;
    Self::from_fn(|i| base + i as u64)
  }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ValKind {
  Unknown,
  Concrete,
  /// Uniform runtime base pointer `id` + exact per-lane byte offset in `Lanes`.
  BasePtr(u16),
}

#[derive(Debug, Clone, Copy)]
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

#[derive(Debug, Clone)]
pub struct SmemAccessInfo {
  pub line: usize,
  pub loop_depth: u32,
  pub opcode: String,
  pub instruction: String,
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
  let mut phase_start = 0usize;
  while phase_start < 32 {
    // Up to 32 lanes * 4 words = 128 distinct (bank, word) pairs per phase; use tiny stack arrays!
    let mut bank_counts = [0u8; 32];
    let mut seen_words = [[0u64; 16]; 32];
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
        let mut k = 0;
        while k < cnt {
          if seen_words[bank][k] == w {
            dup = true;
            break;
          }
          k += 1;
        }
        if !dup {
          if cnt < 16 {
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
pub fn compute_matrix_bank_ways(offsets: &[u64; 32], num_matrices: usize) -> u32 {
  let mut worst = 1u32;
  for m in 0..num_matrices.min(4) {
    let base_lane = m * 8;
    let mut bank_counts = [0u8; 32];
    let mut seen_words = [[0u64; 16]; 32];
    for &addr in &offsets[base_lane..base_lane + 8] {
      let w0 = addr >> 2;
      for dw in 0..4u64 {
        let w = w0 + dw;
        let bank = (w & 31) as usize;
        let cnt = bank_counts[bank] as usize;
        let mut dup = false;
        let mut k = 0;
        while k < cnt {
          if seen_words[bank][k] == w {
            dup = true;
            break;
          }
          k += 1;
        }
        if !dup {
          if cnt < 16 {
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

/// Dense register-interned 32-lane evaluator state (single FxHash lookup, zero reg_decls scans in hot loop).
struct WarpSim<'a> {
  warp_id: u64,
  cta_threads: u64,
  reg_map: FastHashMap<(usize, &'a str), u32>,
  reg_slots: Vec<RegSlot>,
  pred_known: Vec<bool>,
  pred_mask: Vec<u32>,
  sym_bases: FastHashMap<String, u16>,
  next_base: u16,
  /// Optional byte-origin tags (allocated ONLY for `--diff-layout`, empty during normal vetting!).
  track_tags: bool,
  reg_tags: Vec<RegTags>,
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
    let mut decl_map: FastHashMap<(usize, &'a str), u32> = FastHashMap::default();
    let mut reg_map: FastHashMap<(usize, &'a str), u32> = FastHashMap::default();
    let mut intern = |r: &'a str, sc: usize| {
      if r == "_" || crate::cfg::is_ptx_special_reg(r) {
        return;
      }
      let canon = strip_vec_lane(r);
      if reg_map.contains_key(&(sc, canon)) {
        return;
      }
      let decl_sc = kernel.reg_decls.resolve(&kernel.scope_parents, sc, canon).map_or(0, |(s, _, _)| s);
      let next = decl_map.len() as u32;
      let id = *decl_map.entry((decl_sc, canon)).or_insert(next);
      reg_map.insert((sc, canon), id);
    };
    for (idx, inst) in kernel.instructions.iter().enumerate() {
      let sc = kernel.inst_scopes[idx];
      if let Some(p) = &inst.predicate {
        intern(p.reg, sc);
      }
      for r in inst.dst_regs() {
        intern(r, sc);
      }
      for r in inst.src_regs() {
        intern(r, sc);
      }
    }
    let n = decl_map.len();
    let cta_threads = u64::from(kernel.directives.threads_per_cta().unwrap_or(128));
    Self {
      warp_id: u64::from(warp_id),
      cta_threads,
      reg_map,
      reg_slots: vec![RegSlot::default(); n],
      pred_known: vec![false; n],
      pred_mask: vec![0xFFFF_FFFFu32; n],
      sym_bases: FastHashMap::default(),
      next_base: 1,
      track_tags,
      reg_tags: if track_tags { vec![[[0u64; 8]; 32]; n] } else { Vec::new() },
    }
  }

  #[inline]
  fn lookup(&self, r: &str, sc: usize) -> Option<usize> {
    if r == "_" || crate::cfg::is_ptx_special_reg(r) {
      return None;
    }
    self.reg_map.get(&(sc, strip_vec_lane(r))).map(|&id| id as usize)
  }

  #[inline]
  fn base_for_sym(&mut self, sym: &str) -> u16 {
    if let Some(&b) = self.sym_bases.get(sym) {
      return b;
    }
    let b = self.next_base;
    self.next_base = self.next_base.saturating_add(1);
    self.sym_bases.insert(sym.to_string(), b);
    b
  }

  #[inline]
  fn alloc_fresh_base(&mut self) -> u16 {
    let b = self.next_base;
    self.next_base = self.next_base.saturating_add(1);
    b
  }

  fn eval_operand(&mut self, op: &Operand<'a>, sc: usize) -> RegSlot {
    if let Some(v) = op.as_i64() {
      return RegSlot { kind: ValKind::Concrete, lanes: Lanes::splat(v as u64) };
    }
    match op {
      Operand::Reg(r) => self.eval_reg_name(r, sc),
      Operand::Ident(sym) => {
        // Bare symbol (e.g. `mov.u64 %rd1, smem_buf;` or `cvta.to.shared %rd1, smem_buf;`) -> uniform BasePtr.
        if let Some((base_sym, off_str)) = sym.split_once('+') {
          let b = self.base_for_sym(base_sym.trim());
          let off = crate::ir::parse_ptx_int(off_str.trim()).unwrap_or(0) as u64;
          RegSlot { kind: ValKind::BasePtr(b), lanes: Lanes::splat(off) }
        } else {
          let b = self.base_for_sym(sym);
          RegSlot { kind: ValKind::BasePtr(b), lanes: Lanes::splat(0) }
        }
      }
      _ => RegSlot::default(),
    }
  }

  #[inline]
  fn eval_reg_name(&self, r: &str, sc: usize) -> RegSlot {
    match r {
      "%laneid" => RegSlot { kind: ValKind::Concrete, lanes: Lanes::lane_ids() },
      "%tid.x" => RegSlot { kind: ValKind::Concrete, lanes: Lanes::tid_x(self.warp_id) },
      "%tid.y" | "%tid.z" | "%ctaid.x" | "%ctaid.y" | "%ctaid.z" => {
        RegSlot { kind: ValKind::Concrete, lanes: Lanes::splat(0) }
      }
      "%warpid" => RegSlot { kind: ValKind::Concrete, lanes: Lanes::splat(self.warp_id) },
      "%nwarpid" => RegSlot { kind: ValKind::Concrete, lanes: Lanes::splat((self.cta_threads / 32).max(1)) },
      "%ntid.x" => RegSlot { kind: ValKind::Concrete, lanes: Lanes::splat(self.cta_threads) },
      "%ntid.y" | "%ntid.z" => RegSlot { kind: ValKind::Concrete, lanes: Lanes::splat(1) },
      "%lanemask_lt" => {
        let mut a = [0u64; 32];
        for (i, slot) in a.iter_mut().enumerate() {
          *slot = (1u64 << i) - 1;
        }
        RegSlot { kind: ValKind::Concrete, lanes: Lanes(a) }
      }
      _ => self.lookup(r, sc).map_or(RegSlot::default(), |id| self.reg_slots[id]),
    }
  }

  fn eval_mem_addr(&mut self, op: &Operand<'a>, sc: usize) -> Option<(u16, Lanes)> {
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
      let b = self.base_for_sym(sym);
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
    if !self.pred_known[id] {
      return 0xFFFF_FFFFu32;
    }
    if p.negated { !self.pred_mask[id] } else { self.pred_mask[id] }
  }

  #[inline]
  fn write_reg(&mut self, r: &str, sc: usize, val: RegSlot, mask: u32) {
    let Some(id) = self.lookup(r, sc) else {
      return;
    };
    if mask == 0xFFFF_FFFFu32 {
      self.reg_slots[id] = val;
    } else if self.reg_slots[id].kind == val.kind {
      for l in 0..32 {
        if (mask & (1u32 << l)) != 0 {
          self.reg_slots[id].lanes.0[l] = val.lanes.0[l];
        }
      }
    } else if mask != 0 {
      self.reg_slots[id] = val;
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
            v = RegSlot { kind: ValKind::BasePtr(self.alloc_fresh_base()), lanes: Lanes::splat(0) };
          }
          self.write_reg(dst, sc, v, mask);
        }
      }
      "cvt" => {
        if let (Some(Operand::Reg(dst)), Some(src)) = (inst.operands.first(), inst.operands.get(1)) {
          let v = self.eval_operand(src, sc);
          let out = if v.kind == ValKind::Concrete {
            let bits = inst.dtype.map_or(32, DataType::bit_width);
            let signed = matches!(inst.dtype, Some(DataType::S8 | DataType::S16 | DataType::S32 | DataType::S64));
            let mut l = v.lanes;
            for x in &mut l.0 {
              *x = mask_int(*x, bits, signed);
            }
            RegSlot { kind: ValKind::Concrete, lanes: l }
          } else {
            v
          };
          // Compute tags before write_reg in case dst aliases a source.
          let new_tags = if self.track_tags {
            if let (Operand::Reg(s1), Some(Operand::Reg(s2))) = (src, inst.operands.get(2)) {
              let t1 = self.lookup(s1, sc).map(|id| self.reg_tags[id]);
              let t2 = self.lookup(s2, sc).map(|id| self.reg_tags[id]);
              if let (Some(t1), Some(t2)) = (t1, t2) {
                let mut packed = [[0u64; 8]; 32];
                for (l, dst_l) in packed.iter_mut().enumerate() {
                  dst_l[0] = t2[l][0];
                  dst_l[1] = t2[l][1];
                  dst_l[2] = t1[l][0];
                  dst_l[3] = t1[l][1];
                }
                Some(packed)
              } else {
                None
              }
            } else if let Operand::Reg(sr) = src {
              self.lookup(sr, sc).map(|id| self.reg_tags[id])
            } else {
              None
            }
          } else {
            None
          };
          self.write_reg(dst, sc, out, mask);
          if let (Some(did), Some(tags)) = (self.lookup(dst, sc), new_tags) {
            self.reg_tags[did] = tags;
          }
        }
      }
      "add" | "sub" | "mul" | "and" | "or" | "xor" | "shl" | "shr" | "div" | "rem" => {
        self.step_binop(inst, sc, mask);
        if self.track_tags && matches!(inst.dtype, Some(DataType::F16 | DataType::F16x2 | DataType::Bf16 | DataType::Bf16x2 | DataType::F32 | DataType::F64)) {
          self.propagate_acc_tag(inst, sc);
        }
      }
      "fma" | "max" | "min" => {
        for d in inst.dst_regs() {
          self.write_reg(d, sc, RegSlot::default(), mask);
        }
        if self.track_tags && matches!(inst.dtype, Some(DataType::F16 | DataType::F16x2 | DataType::Bf16 | DataType::Bf16x2 | DataType::F32 | DataType::F64)) {
          self.propagate_acc_tag(inst, sc);
        }
      }
      "mad" => self.step_mad(inst, sc, mask),
      "not" => {
        if let (Some(Operand::Reg(dst)), Some(src)) = (inst.operands.first(), inst.operands.get(1)) {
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
          // Kernel pointer parameters become uniform BasePtrs (so `param + lane_off` tracks SMEM/GMEM).
          if let Some(Operand::Reg(dst)) = inst.operands.first() {
            let b = self.alloc_fresh_base();
            self.write_reg(dst, sc, RegSlot { kind: ValKind::BasePtr(b), lanes: Lanes::splat(0) }, mask);
          }
        } else {
          // Clear value knowledge on memory loads (tags are handled in layout-diff hook).
          for d in inst.dst_regs() {
            self.write_reg(d, sc, RegSlot::default(), mask);
          }
        }
      }
      "elect" => {
        if let Some(Operand::RegPair(_, p) | Operand::Reg(p)) = inst.operands.first() {
          if let Some(id) = self.lookup(p, sc) {
            self.pred_known[id] = true;
            self.pred_mask[id] = 1u32; // lane 0 elected
          }
        }
      }
      _ => {
        for d in inst.dst_regs() {
          self.write_reg(d, sc, RegSlot::default(), mask);
        }
      }
    }
  }

  fn step_mov(&mut self, inst: &Instruction<'a>, sc: usize, mask: u32) {
    let (Some(op0), Some(op1)) = (inst.operands.first(), inst.operands.get(1)) else {
      return;
    };
    match (op0, op1) {
      (Operand::Reg(dst), src) => {
        match src {
          // Pack `{lo, hi}` or `{b0, b1, b2, b3}` into one register.
          Operand::Vec(regs) if regs.len() == 2 => {
            let a = self.eval_reg_name(regs[0], sc);
            let b = self.eval_reg_name(regs[1], sc);
            let shift = if inst.dtype == Some(DataType::B64) { 32 } else { 16 };
            let low_mask = (1u64 << shift) - 1;
            let val = if a.kind == ValKind::Concrete && b.kind == ValKind::Concrete {
              RegSlot {
                kind: ValKind::Concrete,
                lanes: Lanes::zip_with(a.lanes, b.lanes, |x, y| (x & low_mask) | ((y & low_mask) << shift)),
              }
            } else {
              RegSlot::default()
            };
            self.write_reg(dst, sc, val, mask);
            if self.track_tags && (shift == 16 || shift == 32) {
              if let Some(did) = self.lookup(dst, sc) {
                let ta = self.lookup(regs[0], sc).map(|id| self.reg_tags[id]);
                let tb = self.lookup(regs[1], sc).map(|id| self.reg_tags[id]);
                let half = shift / 8;
                let mut packed = [[0u64; 8]; 32];
                for (l, dst_t) in packed.iter_mut().enumerate() {
                  for bi in 0..half {
                    dst_t[bi] = ta.map_or(0, |t| t[l][bi]);
                    dst_t[half + bi] = tb.map_or(0, |t| t[l][bi]);
                  }
                }
                self.reg_tags[did] = packed;
              }
            }
          }
          Operand::Vec(regs) if regs.len() == 4 => {
            let slots = [
              self.eval_reg_name(regs[0], sc),
              self.eval_reg_name(regs[1], sc),
              self.eval_reg_name(regs[2], sc),
              self.eval_reg_name(regs[3], sc),
            ];
            let val = if slots.iter().all(|s| s.kind == ValKind::Concrete) {
              RegSlot {
                kind: ValKind::Concrete,
                lanes: Lanes::from_fn(|l| {
                  (slots[0].lanes.0[l] & 0xFF)
                    | ((slots[1].lanes.0[l] & 0xFF) << 8)
                    | ((slots[2].lanes.0[l] & 0xFF) << 16)
                    | ((slots[3].lanes.0[l] & 0xFF) << 24)
                }),
              }
            } else {
              RegSlot::default()
            };
            self.write_reg(dst, sc, val, mask);
            if self.track_tags {
              if let Some(did) = self.lookup(dst, sc) {
                for (bi, r) in regs.iter().enumerate() {
                  let src_t = self.lookup(r, sc).map(|id| self.reg_tags[id]);
                  for (l, dst_t) in self.reg_tags[did].iter_mut().enumerate() {
                    dst_t[bi] = src_t.map_or(0, |t| t[l][0]);
                  }
                }
              }
            }
          }
          _ => {
            let v = self.eval_operand(src, sc);
            self.write_reg(dst, sc, v, mask);
            if self.track_tags {
              if let (Some(did), Operand::Reg(sr)) = (self.lookup(dst, sc), src) {
                if let Some(sid) = self.lookup(sr, sc) {
                  self.reg_tags[did] = self.reg_tags[sid];
                }
              }
            }
          }
        }
      }
      // Unpack `{lo, hi}` or `{b0, b1, b2, b3}` from one register.
      (Operand::Vec(dsts), Operand::Reg(src)) => {
        let v = self.eval_reg_name(src, sc);
        let shift = if dsts.len() == 4 {
          8
        } else if inst.dtype == Some(DataType::B64) {
          32
        } else {
          16
        };
        let lane_mask = (1u64 << shift) - 1;
        for (i, d) in dsts.iter().enumerate() {
          let dv = if v.kind == ValKind::Concrete {
            let sh = i * shift;
            RegSlot {
              kind: ValKind::Concrete,
              lanes: Lanes::from_fn(|l| (v.lanes.0[l] >> sh) & lane_mask),
            }
          } else {
            RegSlot::default()
          };
          self.write_reg(d, sc, dv, mask);
          if self.track_tags {
            if let (Some(did), Some(sid)) = (self.lookup(d, sc), self.lookup(src, sc)) {
              let src_t = self.reg_tags[sid];
              let bytes_per = (shift / 8).min(8);
              for (dst_l, src_l) in self.reg_tags[did].iter_mut().zip(src_t.iter()) {
                *dst_l = [0; 8];
                for (bi, slot) in dst_l.iter_mut().enumerate().take(bytes_per) {
                  let src_bi = i * bytes_per + bi;
                  if src_bi < 8 {
                    *slot = src_l[src_bi];
                  }
                }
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
    let a = self.eval_operand(op1, sc);
    let b = self.eval_operand(op2, sc);
    let bits = inst.dtype.map_or(32, DataType::bit_width);
    let signed = matches!(inst.dtype, Some(DataType::S8 | DataType::S16 | DataType::S32 | DataType::S64));
    let out_bits = if inst.opcode == "mul" && inst.has_exact_mod("wide") { bits * 2 } else { bits };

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
        // Swizzle XOR on a 128B/4KB-aligned SMEM base pointer preserves relative alignment & banks.
        RegSlot {
          kind: ValKind::BasePtr(base),
          lanes: Lanes::zip_with(a.lanes, b.lanes, |x, y| x ^ y),
        }
      }
      (op, ValKind::Concrete, ValKind::Concrete) => RegSlot {
        kind: ValKind::Concrete,
        lanes: Lanes::zip_with(a.lanes, b.lanes, |x, y| {
          let v = match op {
            "add" => x.wrapping_add(y),
            "sub" => x.wrapping_sub(y),
            "mul" => {
              if signed {
                (sext(x, bits).wrapping_mul(sext(y, bits))) as u64
              } else {
                x.wrapping_mul(y)
              }
            }
            "and" => x & y,
            "or" => x | y,
            "xor" => x ^ y,
            "shl" => x.wrapping_shl((y & 63) as u32),
            "shr" => {
              let sh = (y & 63) as u32;
              if signed {
                (sext(x, bits) >> sh) as u64
              } else {
                mask_int(x, bits, false) >> sh
              }
            }
            "div" => {
              if y == 0 {
                0
              } else if signed {
                sext(x, bits).wrapping_div(sext(y, bits)) as u64
              } else {
                mask_int(x, bits, false) / mask_int(y, bits, false)
              }
            }
            "rem" => {
              if y == 0 {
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
    let a = self.eval_operand(op1, sc);
    let b = self.eval_operand(op2, sc);
    let c = self.eval_operand(op3, sc);
    let bits = inst.dtype.map_or(32, DataType::bit_width);
    let out_bits = if inst.has_exact_mod("wide") { bits * 2 } else { bits };
    let res = match (a.kind, b.kind, c.kind) {
      (ValKind::Concrete, ValKind::Concrete, ValKind::BasePtr(base)) => RegSlot {
        kind: ValKind::BasePtr(base),
        lanes: Lanes::from_fn(|i| c.lanes.0[i].wrapping_add(a.lanes.0[i].wrapping_mul(b.lanes.0[i]))),
      },
      (ValKind::Concrete, ValKind::Concrete, ValKind::Concrete) => RegSlot {
        kind: ValKind::Concrete,
        lanes: Lanes::from_fn(|i| {
          mask_int(a.lanes.0[i].wrapping_mul(b.lanes.0[i]).wrapping_add(c.lanes.0[i]), out_bits, false)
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
    if a.kind == ValKind::Concrete && b.kind == ValKind::Concrete && sel.kind == ValKind::Concrete {
      let lanes = Lanes::from_fn(|i| {
        u64::from(eval_prmt(a.lanes.0[i] as u32, b.lanes.0[i] as u32, sel.lanes.0[i] as u32))
      });
      self.write_reg(dst, sc, RegSlot { kind: ValKind::Concrete, lanes }, mask);
    } else {
      self.write_reg(dst, sc, RegSlot::default(), mask);
    }
    if self.track_tags && sel.kind == ValKind::Concrete {
      if let Some(did) = self.lookup(dst, sc) {
        let ta = match op1 {
          Operand::Reg(r) => self.lookup(r, sc).map(|id| self.reg_tags[id]),
          _ => None,
        };
        let tb = match op2 {
          Operand::Reg(r) => self.lookup(r, sc).map(|id| self.reg_tags[id]),
          _ => None,
        };
        let mut out = [[0u64; 8]; 32];
        for (l, dst_l) in out.iter_mut().enumerate() {
          let s = sel.lanes.0[l] as u32;
          for (bi, slot) in dst_l.iter_mut().enumerate().take(4) {
            let idx = ((s >> (bi * 4)) & 7) as usize;
            *slot = if idx < 4 {
              ta.map_or(0, |t| t[l][idx])
            } else {
              tb.map_or(0, |t| t[l][idx - 4])
            };
          }
        }
        self.reg_tags[did] = out;
      }
    }
  }

  fn step_setp(&mut self, inst: &Instruction<'a>, sc: usize) {
    let (Some(Operand::Reg(dst)), Some(op1), Some(op2)) =
      (inst.operands.first(), inst.operands.get(1), inst.operands.get(2))
    else {
      return;
    };
    let Some(id) = self.lookup(dst, sc) else {
      return;
    };
    let a = self.eval_operand(op1, sc);
    let b = self.eval_operand(op2, sc);
    if a.kind != ValKind::Concrete || b.kind != ValKind::Concrete {
      self.pred_known[id] = false;
      return;
    }
    let bits = inst.dtype.map_or(32, DataType::bit_width);
    let signed = matches!(inst.dtype, Some(DataType::S8 | DataType::S16 | DataType::S32 | DataType::S64));
    let mut m = 0u32;
    for l in 0..32 {
      let cond = if signed {
        let x = sext(a.lanes.0[l], bits);
        let y = sext(b.lanes.0[l], bits);
        if inst.has_exact_mod("eq") {
          x == y
        } else if inst.has_exact_mod("ne") {
          x != y
        } else if inst.has_exact_mod("lt") {
          x < y
        } else if inst.has_exact_mod("le") {
          x <= y
        } else if inst.has_exact_mod("gt") {
          x > y
        } else if inst.has_exact_mod("ge") {
          x >= y
        } else {
          false
        }
      } else {
        let x = mask_int(a.lanes.0[l], bits, false);
        let y = mask_int(b.lanes.0[l], bits, false);
        if inst.has_exact_mod("eq") {
          x == y
        } else if inst.has_exact_mod("ne") {
          x != y
        } else if inst.has_exact_mod("lt") {
          x < y
        } else if inst.has_exact_mod("le") {
          x <= y
        } else if inst.has_exact_mod("gt") {
          x > y
        } else if inst.has_exact_mod("ge") {
          x >= y
        } else {
          false
        }
      };
      if cond {
        m |= 1u32 << l;
      }
    }
    self.pred_known[id] = true;
    self.pred_mask[id] = m;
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
    if !self.pred_known[pid] || a.kind != b.kind || a.kind == ValKind::Unknown {
      self.write_reg(dst, sc, RegSlot::default(), mask);
      return;
    }
    let pm = self.pred_mask[pid];
    let lanes = Lanes::from_fn(|l| if (pm & (1u32 << l)) != 0 { a.lanes.0[l] } else { b.lanes.0[l] });
    self.write_reg(dst, sc, RegSlot { kind: a.kind, lanes }, mask);
  }

  fn step_shfl(&mut self, inst: &Instruction<'a>, sc: usize, mask: u32) {
    let dst = match inst.operands.first() {
      Some(Operand::Reg(r) | Operand::RegPair(r, _)) => *r,
      _ => return,
    };
    let (Some(op1), Some(op2)) = (inst.operands.get(1), inst.operands.get(2)) else {
      return;
    };
    let src = self.eval_operand(op1, sc);
    let bval = self.eval_operand(op2, sc);
    if bval.kind != ValKind::Concrete {
      self.write_reg(dst, sc, RegSlot::default(), mask);
      return;
    }
    let mut src_lane = [0usize; 32];
    for (l, slot) in src_lane.iter_mut().enumerate() {
      let b = (bval.lanes.0[l] & 31) as usize;
      *slot = if inst.has_exact_mod("bfly") {
        l ^ b
      } else if inst.has_exact_mod("idx") {
        b
      } else if inst.has_exact_mod("up") {
        l.saturating_sub(b)
      } else if inst.has_exact_mod("down") {
        (l + b).min(31)
      } else {
        l
      };
    }
    if src.kind != ValKind::Unknown {
      let lanes = Lanes::from_fn(|l| src.lanes.0[src_lane[l]]);
      self.write_reg(dst, sc, RegSlot { kind: src.kind, lanes }, mask);
    } else {
      self.write_reg(dst, sc, RegSlot::default(), mask);
    }
    if self.track_tags {
      if let (Some(did), Operand::Reg(sr)) = (self.lookup(dst, sc), op1) {
        if let Some(sid) = self.lookup(sr, sc) {
          let src_t = self.reg_tags[sid];
          let mut out = [[0u64; 8]; 32];
          for (dst_l, &sl) in out.iter_mut().zip(src_lane.iter()) {
            *dst_l = src_t[sl];
          }
          self.reg_tags[did] = out;
        }
      }
    }
  }

  fn propagate_acc_tag(&mut self, inst: &Instruction<'a>, sc: usize) {
    let Some(Operand::Reg(dst)) = inst.operands.first() else {
      return;
    };
    let Some(did) = self.lookup(dst, sc) else {
      return;
    };
    for op in inst.operands.iter().skip(1) {
      if let Operand::Reg(sr) = op {
        if let Some(sid) = self.lookup(sr, sc) {
          if (self.reg_tags[sid][0][0] & TAG_ACC_BIT) != 0 {
            self.reg_tags[did] = self.reg_tags[sid];
            return;
          }
        }
      }
    }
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

/// Run a fast single-pass 32-lane warp simulation over `kernel` (RPO order) to compute exact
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
  for &bid in &kernel.rpo {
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
              let mat_mask = if num_m == 4 { 0xFFFF_FFFFu32 } else { (1u32 << (num_m * 8)) - 1 };
              let eff = mask & mat_mask;
              let ways = compute_matrix_bank_ways(&addrs.0, num_m);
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
              line: inst.line,
              loop_depth: inst.loop_depth,
              opcode: inst.raw_opcode.to_string(),
              instruction: inst.format_short(),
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
  }
  report
}

// ============================================================================
// Tagged-Byte Original-vs-Edited Layout-Equivalence Differ (`--diff-layout`)
// ============================================================================

#[derive(Debug, Clone)]
struct LayoutTrace {
  /// Per-MMA `(a_tags, b_tags)`: each reg slot holds `RegTags` (4 byte-origin tags per lane).
  mma_feeds: Vec<(Vec<RegTags>, Vec<RegTags>)>,
  /// Final SMEM byte writes keyed by `(base_id, byte_offset) -> byte_origin_tag`.
  smem_writes: BTreeMap<(u16, u64), u64>,
}

fn trace_kernel_layout<'a>(kernel: &'a KernelIr<'a>, warp_id: u32) -> LayoutTrace {
  let mut sim = WarpSim::new(kernel, warp_id, true);
  let mut mma_feeds = Vec::new();
  let mut smem_writes: BTreeMap<(u16, u64), u64> = BTreeMap::new();
  let mut next_acc_id = 1u32;

  for &bid in &kernel.rpo {
    for idx in kernel.blocks[bid].inst_range.clone() {
      let inst = &kernel.instructions[idx];
      let sc = kernel.inst_scopes[idx];
      let mask = sim.active_mask_for(inst, sc);

      if inst.opcode == "ld" && inst.state_space == StateSpace::Shared {
        let mem_op = inst.operands.iter().find(|o| matches!(o, Operand::Mem { .. }));
        let addr_info = mem_op.and_then(|o| sim.eval_mem_addr(o, sc));
        sim.step_inst(inst, sc);
        if let Some((base, addrs)) = addr_info {
          let elem_bytes = inst.dtype.map_or(4, |d| d.bit_width().div_ceil(8)) as usize;
          let dsts = inst.dst_regs();
          for (ri, r) in dsts.iter().enumerate() {
            if let Some(did) = sim.lookup(r, sc) {
              let mut tags = [[0u64; 8]; 32];
              for (l, dst_l) in tags.iter_mut().enumerate() {
                if (mask & (1u32 << l)) != 0 {
                  let base_off = addrs.0[l].wrapping_add((ri * elem_bytes) as u64);
                  for (bi, slot) in dst_l.iter_mut().enumerate().take(elem_bytes.min(8)) {
                    *slot = make_smem_tag(base, base_off.wrapping_add(bi as u64));
                  }
                }
              }
              sim.reg_tags[did] = tags;
            }
          }
        }
        continue;
      }

      if inst.opcode == "ldmatrix" {
        let mem_op = inst.operands.iter().find(|o| matches!(o, Operand::Mem { .. }));
        let addr_info = mem_op.and_then(|o| sim.eval_mem_addr(o, sc));
        sim.step_inst(inst, sc);
        if let Some((base, addrs)) = addr_info {
          let trans = inst.has_exact_mod("trans");
          let dsts = inst.dst_regs();
          for (m, r) in dsts.iter().enumerate() {
            if let Some(did) = sim.lookup(r, sc) {
              let mut tags = [[0u64; 8]; 32];
              for (l, dst_l) in tags.iter_mut().enumerate() {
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
              sim.reg_tags[did] = tags;
            }
          }
        }
        continue;
      }

      if inst.opcode == "mma" && inst.operands.len() >= 4 {
        let collect_tags = |op: &Operand<'a>| -> Vec<RegTags> {
          op.regs()
            .into_iter()
            .map(|r| sim.lookup(r, sc).map_or([[0u64; 8]; 32], |id| sim.reg_tags[id]))
            .collect()
        };
        let a_tags = collect_tags(&inst.operands[1]);
        let b_tags = collect_tags(&inst.operands[2]);
        mma_feeds.push((a_tags, b_tags));
        sim.step_inst(inst, sc);
        // Seed unique accumulator tags on D registers so epilogue SMEM stores can be compared!
        for r in inst.operands[0].regs() {
          if let Some(did) = sim.lookup(r, sc) {
            let aid = next_acc_id;
            next_acc_id = next_acc_id.saturating_add(1);
            for (l, dst_l) in sim.reg_tags[did].iter_mut().enumerate() {
              *dst_l = [0; 8];
              for (bi, slot) in dst_l.iter_mut().enumerate().take(4) {
                *slot = make_acc_tag(l, aid, bi);
              }
            }
          }
        }
        continue;
      }

      if inst.opcode == "st" && inst.state_space == StateSpace::Shared {
        let mem_op = inst.operands.first().filter(|o| matches!(o, Operand::Mem { .. }));
        if let (Some((base, addrs)), Some(val_op)) =
          (mem_op.and_then(|o| sim.eval_mem_addr(o, sc)), inst.operands.get(1))
        {
          let elem_bytes = inst.dtype.map_or(4, |d| d.bit_width().div_ceil(8)) as usize;
          for (ri, r) in val_op.regs().into_iter().enumerate() {
            let src_t = sim.lookup(r, sc).map_or([[0u64; 8]; 32], |id| sim.reg_tags[id]);
            for (l, src_l) in src_t.iter().enumerate() {
              if (mask & (1u32 << l)) != 0 {
                let base_off = addrs.0[l].wrapping_add((ri * elem_bytes) as u64);
                for (bi, &tag) in src_l.iter().enumerate().take(elem_bytes.min(8)) {
                  if tag != 0 {
                    smem_writes.insert((base, base_off.wrapping_add(bi as u64)), tag);
                  }
                }
              }
            }
          }
        }
        sim.step_inst(inst, sc);
        continue;
      }

      if inst.opcode == "stmatrix" {
        let mem_op = inst.operands.first().filter(|o| matches!(o, Operand::Mem { .. }));
        if let (Some((base, addrs)), Some(val_op)) =
          (mem_op.and_then(|o| sim.eval_mem_addr(o, sc)), inst.operands.get(1))
        {
          let trans = inst.has_exact_mod("trans");
          for (m, r) in val_op.regs().into_iter().enumerate() {
            let src_t = sim.lookup(r, sc).map_or([[0u64; 8]; 32], |id| sim.reg_tags[id]);
            for (l, src_l) in src_t.iter().enumerate() {
              let (row_in_m, col_pair) = (l / 4, l % 4);
              if !trans {
                let off = addrs.0[m * 8 + row_in_m].wrapping_add((col_pair * 4) as u64);
                for (bi, &tag) in src_l.iter().enumerate().take(4) {
                  if tag != 0 {
                    smem_writes.insert((base, off.wrapping_add(bi as u64)), tag);
                  }
                }
              } else {
                let r0 = addrs.0[m * 8 + col_pair * 2].wrapping_add((row_in_m * 2) as u64);
                let r1 = addrs.0[m * 8 + col_pair * 2 + 1].wrapping_add((row_in_m * 2) as u64);
                if src_l[0] != 0 {
                  smem_writes.insert((base, r0), src_l[0]);
                }
                if src_l[1] != 0 {
                  smem_writes.insert((base, r0.wrapping_add(1)), src_l[1]);
                }
                if src_l[2] != 0 {
                  smem_writes.insert((base, r1), src_l[2]);
                }
                if src_l[3] != 0 {
                  smem_writes.insert((base, r1.wrapping_add(1)), src_l[3]);
                }
              }
            }
          }
        }
        sim.step_inst(inst, sc);
        continue;
      }

      sim.step_inst(inst, sc);
    }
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
    format!("smem(base={base}, +0x{off:x})")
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

  // Compare SMEM store footprints (normalize base IDs by comparing offset -> tag when single store base).
  let norm_writes = |w: &BTreeMap<(u16, u64), u64>| -> BTreeMap<u64, u64> {
    let mut out = BTreeMap::new();
    for (&(_, off), &tag) in w {
      out.insert(off, tag);
    }
    out
  };
  let w1 = norm_writes(&t1.smem_writes);
  let w2 = norm_writes(&t2.smem_writes);
  let mut smem_compared = 0usize;
  for (&off, &exp_tag) in &w1 {
    smem_compared += 1;
    let act_tag = w2.get(&off).copied().unwrap_or(0);
    if exp_tag != act_tag && mismatches.len() < 16 {
      mismatches.push(LayoutDiffMismatch {
        kind: "smem_store".into(),
        location: format!("smem[+0x{off:x}]"),
        lane: ((exp_tag >> 40) & 0x3F) as usize,
        expected: format_tag(exp_tag),
        actual: format_tag(act_tag),
      });
    }
  }
  for (&off, &act_tag) in &w2 {
    if !w1.contains_key(&off) && mismatches.len() < 16 {
      smem_compared += 1;
      mismatches.push(LayoutDiffMismatch {
        kind: "smem_store".into(),
        location: format!("smem[+0x{off:x}]"),
        lane: ((act_tag >> 40) & 0x3F) as usize,
        expected: "unwritten".into(),
        actual: format_tag(act_tag),
      });
    }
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
