//! High-performance 32-lane warp address evaluator, SMEM bank-conflict analyzer, and
//! tagged-byte original-vs-edited PTX layout-equivalence differ.
//!
//! Designed for maximum CPU throughput: zero heap allocations in the 32-lane hot path,
//! pre-interned `ScopedRegIndex` borrowing, 32-bit predicate masks, CFG-aware branch propagation,
//! and 32-byte aligned `[u64; 32]` lane vectors that auto-vectorize cleanly under LLVM.

mod eval;
mod layout_diff;

pub use layout_diff::{diff_warp_layouts, diff_warp_layouts_jobs, LayoutDiffMismatch, LayoutDiffReport};

use crate::ir::{KernelIr, Operand, ScopedRegIndex, StateSpace};
use crate::report::json_escape;

pub(super) type RegTags = [[u64; 8]; 32];

pub(super) const TAG_SMEM_BIT: u64 = 1u64 << 63;
pub(super) const TAG_ACC_BIT: u64 = 1u64 << 62;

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
pub(super) enum ValKind {
  Unknown,
  Concrete,
  /// Uniform runtime base pointer `id` + exact per-lane byte offset in `Lanes`.
  BasePtr(u16),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct RegSlot {
  pub(super) kind: ValKind,
  pub(super) lanes: Lanes,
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
pub(super) enum RegVal {
  #[default]
  Unknown,
  Uniform(u64),
  UniformBase(u16, u64),
  LaneVec(u32),
  LaneBase(u16, u32),
}

impl RegVal {
  #[inline]
  pub(super) fn expand(self, pool: &[Lanes]) -> RegSlot {
    match self {
      Self::Unknown => RegSlot::default(),
      Self::Uniform(x) => RegSlot { kind: ValKind::Concrete, lanes: Lanes::splat(x) },
      Self::UniformBase(b, x) => RegSlot { kind: ValKind::BasePtr(b), lanes: Lanes::splat(x) },
      Self::LaneVec(idx) => RegSlot { kind: ValKind::Concrete, lanes: pool[idx as usize] },
      Self::LaneBase(b, idx) => RegSlot { kind: ValKind::BasePtr(b), lanes: pool[idx as usize] },
    }
  }

  #[inline]
  pub(super) fn intern(slot: RegSlot, pool: &mut Vec<Lanes>) -> Self {
    match slot.kind {
      ValKind::Unknown => Self::Unknown,
      ValKind::Concrete => {
        let v0 = slot.lanes.0[0];
        if slot.lanes.0[1..].iter().all(|&x| x == v0) {
          Self::Uniform(v0)
        } else {
          let idx = pool.len() as u32;
          pool.push(slot.lanes);
          Self::LaneVec(idx)
        }
      }
      ValKind::BasePtr(b) => {
        let v0 = slot.lanes.0[0];
        if slot.lanes.0[1..].iter().all(|&x| x == v0) {
          Self::UniformBase(b, v0)
        } else {
          let idx = pool.len() as u32;
          pool.push(slot.lanes);
          Self::LaneBase(b, idx)
        }
      }
    }
  }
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

/// Return the representative warp IDs to probe for a CTA of `cta_threads` threads
/// (covers warp-0 producer, warp-4 / warp-1 consumer, and warp-8 3rd-warpgroup epilogue).
pub(crate) fn probe_warps(cta_threads: u32) -> ([u32; 3], usize) {
  let mut probes = [0u32; 3];
  let mut n = 1usize;
  if cta_threads >= 160 {
    probes[n] = 4;
    n += 1;
    if cta_threads >= 384 {
      probes[n] = 8;
      n += 1;
    }
  } else if cta_threads >= 64 {
    probes[n] = 1;
    n += 1;
  }
  (probes, n)
}

/// Matrix SMEM row geometry for `ldmatrix`/`stmatrix`: `(row_bytes, align, active_lane_mask, groups_8lane)`.
pub(crate) fn matrix_smem_geometry(inst: &crate::ir::Instruction<'_>) -> (u32, u64, u32, usize) {
  let x_mult: usize = if inst.has_exact_mod("x4") {
    4
  } else if inst.has_exact_mod("x2") {
    2
  } else {
    1
  };
  let is_8b_row = inst.has_exact_mod("b4x16_p64");
  let row_bytes = if is_8b_row { 8u32 } else { 16u32 };
  let align = u64::from(row_bytes);
  let lanes_per_x = if inst.has_exact_mod("m16n16") { 16usize } else { 8usize };
  let total_lanes = (x_mult * lanes_per_x).min(32);
  let mat_mask = if total_lanes >= 32 { 0xFFFF_FFFFu32 } else { (1u32 << total_lanes) - 1 };
  let groups = total_lanes.div_ceil(8).min(4);
  (row_bytes, align, mat_mask, groups)
}

/// Compute exact NVIDIA SMEM bank-conflict wavefront count for `ld.shared`/`st.shared`/`ldmatrix`/`stmatrix`
/// (32 banks, 4-byte bank width, broadcast coalescing for identical 4B word addresses,
/// 32-lane phase for <=4B, 16-lane phases for 8B, 8-lane phases for 16B, 4-lane phases for 32B).
#[inline]
pub fn compute_smem_bank_ways(offsets: &[u64; 32], active_mask: u32, bytes: u32) -> u32 {
  if active_mask == 0 || bytes == 0 {
    return 1;
  }
  let phase_lanes: usize = match bytes {
    1..=4 => 32,
    5..=8 => 16,
    9..=16 => 8,
    _ => 4,
  };
  let mut worst = 1u32;
  let mut seen_words = [0u64; 128];
  let mut next = [0xFFu8; 128];
  let mut phase_start = 0usize;
  while phase_start < 32 {
    let mut bank_head = [0xFFu8; 32];
    let mut bank_counts = [0u8; 32];
    let mut used = 0usize;
    for (lane, &addr) in offsets[phase_start..phase_start + phase_lanes].iter().enumerate() {
      if (active_mask & (1u32 << (phase_start + lane))) == 0 {
        continue;
      }
      let w_start = addr >> 2;
      let w_end = addr.saturating_add(u64::from(bytes) - 1) >> 2;
      let mut w = w_start;
      while w <= w_end {
        let bank = (w & 31) as usize;
        let mut dup = false;
        let mut idx = bank_head[bank];
        while idx != 0xFF {
          if seen_words[idx as usize] == w {
            dup = true;
            break;
          }
          idx = next[idx as usize];
        }
        if !dup {
          if used < 128 {
            seen_words[used] = w;
            next[used] = bank_head[bank];
            bank_head[bank] = used as u8;
            used += 1;
          }
          let new_cnt = (bank_counts[bank] as usize) + 1;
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

#[inline]
pub(super) fn canonical_sym_base(sym: &str) -> u16 {
  let mut h: u64 = 0x517cc1b727220a95;
  for &b in sym.as_bytes() {
    h = (h.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517cc1b727220a95);
  }
  let lo = ((h ^ (h >> 32)) & 0x7FFF) as u16;
  0x8000u16 | lo.max(1)
}

#[inline]
pub(super) fn make_smem_tag(base: u16, off: u64) -> u64 {
  TAG_SMEM_BIT | (u64::from(base) << 32) | (off & 0xFFFF_FFFF)
}

#[inline]
pub(super) fn make_acc_tag(lane: usize, acc_id: u32, byte: usize) -> u64 {
  TAG_ACC_BIT | ((lane as u64) << 40) | ((u64::from(acc_id) & 0xFFFF_FFFF) << 8) | (byte as u64)
}

#[derive(Clone)]
pub(crate) struct WarpState {
  pub(super) reg_vals: Vec<RegVal>,
  /// Per-lane 3-valued predicate masks: bit `l` in `pred_known` means lane `l` has a known
  /// boolean value given by bit `l` in `pred_val` (invariant: `pred_val & !pred_known == 0`).
  pub(super) pred_known: Vec<u32>,
  pub(super) pred_val: Vec<u32>,
  pub(super) active_mask: u32,
  pub(super) reg_tags: Vec<RegTags>,
}

impl WarpState {
  pub(crate) fn new(n: usize, track_tags: bool) -> Self {
    Self {
      reg_vals: vec![RegVal::Unknown; n],
      pred_known: vec![0u32; n],
      pred_val: vec![0u32; n],
      active_mask: 0xFFFF_FFFFu32,
      reg_tags: if track_tags { vec![[[0u64; 8]; 32]; n] } else { Vec::new() },
    }
  }

  pub(super) fn merge_from(&mut self, other: &Self, pool: &mut Vec<Lanes>) {
    let am = self.active_mask;
    let bm = other.active_mask;
    let only_a = am & !bm;
    let only_b = bm & !am;
    let both = am & bm;
    self.active_mask = am | bm;

    for (a, &b) in self.reg_vals.iter_mut().zip(other.reg_vals.iter()) {
      if *a == b {
        continue;
      }
      if only_a == 0 && both == 0 {
        *a = b;
        continue;
      }
      if only_b == 0 && both == 0 {
        continue;
      }
      let sa = a.expand(pool);
      let sb = b.expand(pool);
      if sa.kind == sb.kind && sa.kind != ValKind::Unknown {
        let mut ok = true;
        let mut merged = sa.lanes;
        for l in 0..32 {
          let bit = 1u32 << l;
          if (both & bit) != 0 && sa.lanes.0[l] != sb.lanes.0[l] {
            ok = false;
            break;
          }
          if (only_b & bit) != 0 {
            merged.0[l] = sb.lanes.0[l];
          }
        }
        if ok {
          *a = RegVal::intern(RegSlot { kind: sa.kind, lanes: merged }, pool);
          continue;
        }
      }
      *a = RegVal::Unknown;
    }
    for ((ak, av), (&bk, &bv)) in self
      .pred_known
      .iter_mut()
      .zip(self.pred_val.iter_mut())
      .zip(other.pred_known.iter().zip(other.pred_val.iter()))
    {
      let agree = !(*av ^ bv);
      let new_k = (*ak & only_a) | (bk & only_b) | (*ak & bk & agree & both);
      let new_v = ((*av & only_a) | (bv & only_b) | (*av & both)) & new_k;
      *ak = new_k;
      *av = new_v;
    }
    for (at, bt) in self.reg_tags.iter_mut().zip(other.reg_tags.iter()) {
      for (l, (al, bl)) in at.iter_mut().zip(bt.iter()).enumerate() {
        let bit = 1u32 << l;
        if (only_b & bit) != 0 {
          *al = *bl;
        } else if (both & bit) != 0 && *al != *bl {
          *al = [0u64; 8];
        }
      }
    }
  }
}

/// Precomputed backward-sliced register compaction map for `!track_tags` warp simulations.
/// Only registers in the backward slice of SMEM addresses, branch/exit predicates (and optionally TC ops)
/// that can ever hold a non-`Unknown` value or known predicate get a slot in `WarpState`.
pub(crate) struct WarpCompactPlan {
  pub(super) reg_map: Vec<u32>,
  pub(super) num_slots: usize,
  pub(super) rpo_pos: Vec<usize>,
  pub(crate) inst_active: Vec<bool>,
}

/// Dense register-interned 32-lane evaluator state borrowing `kernel.scoped_regs` (zero re-interning).
pub(crate) struct WarpSim<'a> {
  pub(super) warp_id: u64,
  pub(super) cta_dims: [u64; 3],
  pub(super) scoped_regs: &'a ScopedRegIndex<'a>,
  pub(super) reg_map: Option<&'a [u32]>,
  pub(super) lane_pool: Vec<Lanes>,
  pub(crate) state: WarpState,
  pub(super) next_anon_base: u16,
  pub(super) track_tags: bool,
}

/// Propagate `sim.state` along forward RPO edges from block `bid`, pruning statically dead
/// warp-specialized branch targets, narrowing per-lane `active_mask` across lane-divergent
/// branches, and handling predicated early `ret/exit/trap`.
/// Returns the list of live forward successor block IDs.
pub(crate) fn propagate_to_succs<'a>(
  kernel: &'a KernelIr<'a>,
  rpo_pos: &[usize],
  bid: usize,
  sim: &mut WarpSim<'a>,
  block_in: &mut [Option<WarpState>],
  mut out_ids: Option<&mut Vec<usize>>,
) {
  if let Some(out) = out_ids.as_deref_mut() {
    out.clear();
  }
  let b = &kernel.blocks[bid];
  if b.succs.is_empty() || sim.state.active_mask == 0 {
    return;
  }
  let mut bra_split: Option<(&str, u32, u32)> = None;
  if let Some(last_idx) = b.inst_range.end.checked_sub(1).filter(|&i| i >= b.inst_range.start) {
    let last = &kernel.instructions[last_idx];
    let sc = kernel.inst_scopes[last_idx];
    if matches!(last.opcode, "ret" | "exit" | "trap") {
      let must_exit = match &last.predicate {
        None => sim.state.active_mask,
        Some(p) => sim.pred_must_true_false(p, sc).0,
      };
      sim.state.active_mask &= !must_exit;
      if sim.state.active_mask == 0 {
        return;
      }
    }
    if last.opcode == "bra" {
      if let (Some(p), Some(target)) = (&last.predicate, last.branch_target()) {
        let (must_taken, must_fall) = sim.pred_must_true_false(p, sc);
        if (must_taken | must_fall) != 0 {
          bra_split = Some((target, must_taken, must_fall));
        }
      }
    }
  }

  let cur_pos = rpo_pos[bid];
  let base_active = sim.state.active_mask;
  let forward_taken_exists = bra_split
    .is_some_and(|(tgt, _, _)| b.succs.iter().any(|&x| rpo_pos[x] > cur_pos && kernel.blocks[x].label == Some(tgt)));
  let mut stack_succs: [(usize, u32); 4] = [(0, 0); 4];
  let mut n_stack = 0usize;
  let mut heap_succs: Vec<(usize, u32)> = Vec::new();
  for &s in &b.succs {
    if rpo_pos[s] <= cur_pos {
      continue;
    }
    let is_loop_exit = kernel.blocks[s].loop_depth < b.loop_depth;
    let mut edge_mask = base_active;
    if !is_loop_exit && b.succs.len() > 1 {
      if let Some((tgt, must_taken, must_fall)) = bra_split {
        if kernel.blocks[s].label == Some(tgt) {
          edge_mask = base_active & !must_fall;
        } else if forward_taken_exists {
          edge_mask = base_active & !must_taken;
        }
      }
    }
    if edge_mask == 0 {
      continue;
    }
    if heap_succs.is_empty() && n_stack < 4 {
      stack_succs[n_stack] = (s, edge_mask);
      n_stack += 1;
    } else {
      if heap_succs.is_empty() {
        heap_succs.extend_from_slice(&stack_succs[..n_stack]);
      }
      heap_succs.push((s, edge_mask));
    }
  }
  let live_slice: &[(usize, u32)] = if heap_succs.is_empty() { &stack_succs[..n_stack] } else { &heap_succs };
  let n_live = live_slice.len();
  for (i, &(s, edge_mask)) in live_slice.iter().enumerate() {
    if let Some(out) = out_ids.as_deref_mut() {
      out.push(s);
    }
    let mut edge_state = if i + 1 == n_live {
      std::mem::replace(&mut sim.state, WarpState::new(0, false))
    } else {
      sim.state.clone()
    };
    edge_state.active_mask = edge_mask;
    if let Some(existing) = &mut block_in[s] {
      existing.merge_from(&edge_state, &mut sim.lane_pool);
    } else {
      block_in[s] = Some(edge_state);
    }
  }
}

pub(crate) fn build_rpo_pos(kernel: &KernelIr<'_>) -> Vec<usize> {
  let mut pos = vec![usize::MAX; kernel.blocks.len()];
  for (i, &bid) in kernel.rpo.iter().enumerate() {
    pos[bid] = i;
  }
  pos
}

/// Run a fast CFG-aware 32-lane warp simulation over `kernel` (RPO order) to compute exact
/// SMEM bank-conflict wavefront counts and alignment for every analyzable SMEM instruction.
pub fn analyze_warp_smem(kernel: &KernelIr<'_>, warp_id: u32) -> WarpAnalysis {
  let has_smem_op = kernel.instructions.iter().any(|i| {
    (matches!(i.opcode, "ld" | "st") && i.state_space == StateSpace::Shared)
      || matches!(i.opcode, "ldmatrix" | "stmatrix")
  });
  if kernel.blocks.is_empty() || kernel.instructions.is_empty() || !has_smem_op {
    return WarpAnalysis {
      kernel: kernel.name.to_string(),
      warp_id,
      ..WarpAnalysis::default()
    };
  }
  let plan = WarpCompactPlan::build(kernel, false);
  analyze_warp_smem_with_plan(kernel, &plan, warp_id, true)
}

pub(crate) fn analyze_warp_smem_with_plan(
  kernel: &KernelIr<'_>,
  plan: &WarpCompactPlan,
  warp_id: u32,
  collect_opcodes: bool,
) -> WarpAnalysis {
  let mut report = WarpAnalysis {
    kernel: if collect_opcodes { kernel.name.to_string() } else { String::new() },
    warp_id,
    ..WarpAnalysis::default()
  };
  let mut sim = WarpSim::new_compact(kernel, plan, warp_id);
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
        let mask = sim.active_mask_for(inst, sc);
        if mask == 0 {
          continue;
        }
        let mem_op = inst.operands.iter().find(|o| matches!(o, Operand::Mem(_)));
        if let Some(mem_op) = mem_op {
          if let Some((_, addrs)) = sim.eval_mem_addr(mem_op, sc) {
            let need_ways = collect_opcodes || inst.loop_depth >= 1;
            let (bytes, align, bank_ways, active_mask) = if is_matrix {
              let (row_bytes, align, mat_mask, _) = matrix_smem_geometry(inst);
              let eff = mask & mat_mask;
              let ways = if need_ways { compute_smem_bank_ways(&addrs.0, eff, row_bytes) } else { 1 };
              (row_bytes, align, ways, eff)
            } else {
              let bytes = inst.transfer_bits().div_ceil(8);
              let align = u64::from(bytes.min(16));
              let ways = if need_ways { compute_smem_bank_ways(&addrs.0, mask, bytes) } else { 1 };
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
            if collect_opcodes || misaligned > 0 || (inst.loop_depth >= 1 && bank_ways >= 4) {
              report.accesses.push(SmemAccessInfo {
                inst_idx: idx,
                line: inst.line,
                loop_depth: inst.loop_depth,
                opcode: if collect_opcodes { inst.raw_opcode.to_string() } else { String::new() },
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
      }
      if plan.inst_active[idx] {
        sim.step_inst(inst, sc);
      }
    }
    propagate_to_succs(kernel, &plan.rpo_pos, bid, &mut sim, &mut block_in, None);
  }
  report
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
