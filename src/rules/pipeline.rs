use std::collections::{BTreeSet, VecDeque};

use crate::ir::{FastHashMap, Instruction, KernelIr, NaturalLoop};
use crate::rules::{ArchContext, Finding, Rule, Severity};

pub(crate) fn is_cp_async_commit(i: &Instruction<'_>) -> bool {
  i.opcode == "cp" && i.has_mod("async") && !i.has_mod("bulk") && i.has_mod("commit_group")
}

pub(crate) fn cp_async_wait_group_n(i: &Instruction<'_>) -> Option<usize> {
  if i.opcode != "cp" || !i.has_mod("async") || i.has_mod("bulk") {
    return None;
  }
  if i.has_mod("wait_all") {
    return Some(0);
  }
  if i.has_mod("wait_group") {
    return i.operands.first().and_then(|o| o.as_i64()).and_then(|n| usize::try_from(n).ok());
  }
  None
}

pub(crate) fn is_mbarrier_wait(i: &Instruction<'_>) -> bool {
  i.opcode == "mbarrier" && (i.has_mod("try_wait") || i.has_mod("test_wait"))
}

#[inline]
pub(crate) fn is_full_cta_barrier(i: &Instruction<'_>, cta_threads: Option<u32>) -> bool {
  if !matches!(i.opcode, "bar" | "barrier")
    || !i.has_mod("sync")
    || i.has_exact_mod("warp")
    || i.has_exact_mod("cluster")
  {
    return false;
  }
  if i.operands.len() <= 1 {
    return true;
  }
  let id_const = i.operands.first().and_then(|o| o.as_i64());
  let cnt = i.operands.get(1).and_then(|o| o.as_i64());
  matches!((id_const, cnt, cta_threads), (Some(_), Some(c), Some(cta)) if c == i64::from(cta))
}

pub(crate) fn classify_cta_barrier(i: &Instruction<'_>, cta_threads: Option<u32>) -> Option<(String, bool)> {
  if !matches!(i.opcode, "bar" | "barrier")
    || !i.has_mod("sync")
    || i.has_exact_mod("warp")
    || i.has_exact_mod("cluster")
  {
    return None;
  }
  let id_str = i.operands.first().map_or_else(
    || "0".to_string(),
    |o| {
      let mut s = String::new();
      o.format(&mut s);
      s
    },
  );
  if i.operands.len() <= 1 {
    return Some((format!("bar.sync({id_str})"), true));
  }
  let full_cta = is_full_cta_barrier(i, cta_threads);
  let cnt = i.operands.get(1).and_then(|o| o.as_i64());
  let label = match cnt {
    Some(c) => format!("bar.sync({id_str},{c})"),
    None => format!("bar.sync({id_str},dyn)"),
  };
  Some((label, full_cta))
}

pub(crate) fn innermost_compute_loop<'a>(
  kernel: &'a KernelIr<'_>,
  block_id: usize,
) -> Option<&'a NaturalLoop> {
  kernel
    .loops
    .iter()
    .filter(|lp| !lp.is_mbarrier_spin && lp.body.contains(&block_id))
    .max_by_key(|lp| lp.depth)
}

/// True if `inst` sits inside a non-spin loop whose innermost enclosing loop itself contains
/// a real nested compute loop (e.g. a persistent outer tile loop around a K-loop).
pub(crate) fn is_in_outer_loop_only(kernel: &KernelIr<'_>, inst: &Instruction<'_>) -> bool {
  innermost_compute_loop(kernel, inst.block_id).is_some_and(|lp| lp.has_nested_compute)
}

fn nested_loop_has<'a, F: Fn(&Instruction<'a>) -> bool>(
  kernel: &KernelIr<'a>,
  lp: &NaturalLoop,
  pred: F,
) -> bool {
  kernel.loops.iter().any(|other| {
    other.header != lp.header
      && !other.is_mbarrier_spin
      && lp.body.contains(&other.header)
      && other.body.iter().any(|&bid| {
        kernel.instructions[kernel.blocks[bid].inst_range.clone()].iter().any(&pred)
      })
  })
}

pub struct UnpipelinedAsyncWaitRule;

impl Rule for UnpipelinedAsyncWaitRule {
  fn id(&self) -> &str {
    "unpipelined-async-wait"
  }
  fn summary(&self) -> &str {
    "Rejects wait_all or wait_group 0 inside innermost/producer loops (draining the async pipeline every iteration)"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }
  fn min_sm(&self) -> u32 {
    80
  }
  fn is_memory_or_pipeline(&self) -> bool {
    true
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    let mut hits: Vec<(&Instruction<'_>, Severity)> = Vec::new();

    for lp in &kernel.loops {
      if lp.is_mbarrier_spin {
        continue;
      }
      let has_nested_loop = lp.has_nested_compute;
      let mut has_own_cp_async = false;
      let mut has_own_tma_store = false;
      let mut has_own_wgmma = false;
      let mut has_softmax_ops = false;
      let mut release_signals: Vec<(usize, usize)> = Vec::new();
      let mut pipelined_cp_wait_blocks: Vec<usize> = Vec::new();
      let mut lp_waits: Vec<(usize, &Instruction<'_>, WaitKind)> = Vec::new();

      for &bid in &lp.body {
        if kernel.blocks[bid].loop_depth != lp.depth {
          continue;
        }
        for idx in kernel.blocks[bid].inst_range.clone() {
          let inst = &kernel.instructions[idx];
          if inst.is_cp_async() {
            has_own_cp_async = true;
          } else if inst.is_tma_smem_to_gmem() {
            has_own_tma_store = true;
          } else if inst.opcode == "wgmma" && inst.has_mod("mma_async") {
            has_own_wgmma = true;
          } else if inst.opcode == "ex2" {
            has_softmax_ops = true;
          } else {
            let is_inter_cta_scope =
              inst.has_exact_mod("gpu") || inst.has_exact_mod("sys") || inst.has_exact_mod("cluster");
            let is_release_op = matches!(inst.opcode, "red" | "atom" | "st")
              && matches!(inst.state_space, crate::ir::StateSpace::Global | crate::ir::StateSpace::Generic)
              && (inst.has_exact_mod("release") || inst.has_exact_mod("acq_rel"));
            let is_release_fence = inst.opcode == "fence" && inst.has_exact_mod("acq_rel");
            if is_inter_cta_scope && (is_release_op || is_release_fence) {
              release_signals.push((bid, idx));
            }
          }

          let is_cp_bulk_wait_zero = inst.opcode == "cp"
            && inst.has_mod("async")
            && inst.has_mod("bulk")
            && inst.has_mod("wait_group")
            && inst.operands.first().and_then(|o| o.as_i64()) == Some(0);
          let is_wgmma_wait_zero = inst.opcode == "wgmma"
            && inst.has_mod("wait_group")
            && inst.operands.first().and_then(|o| o.as_i64()) == Some(0);

          if let Some(n) = cp_async_wait_group_n(inst) {
            if n >= 1 {
              pipelined_cp_wait_blocks.push(inst.block_id);
            } else {
              lp_waits.push((idx, inst, WaitKind::CpAsync));
            }
          } else if is_cp_bulk_wait_zero {
            lp_waits.push((idx, inst, WaitKind::TmaBulk));
          } else if is_wgmma_wait_zero {
            lp_waits.push((idx, inst, WaitKind::Wgmma));
          }
        }
      }

      let inner_has_cp_async = has_nested_loop && nested_loop_has(kernel, lp, Instruction::is_cp_async);
      let inner_has_wgmma = has_nested_loop
        && nested_loop_has(kernel, lp, |i| i.opcode == "wgmma" && i.has_mod("mma_async"));

      for (w_idx, inst, kind) in lp_waits {
        match kind {
          WaitKind::CpAsync => {
            if !inner_has_cp_async && has_own_cp_async {
              let is_sibling_drain = pipelined_cp_wait_blocks.iter().any(|&pb| {
                pb != inst.block_id
                  && !reachable_within_loop(kernel, &lp.body, lp.header, pb).contains(&inst.block_id)
                  && !reachable_within_loop(kernel, &lp.body, lp.header, inst.block_id).contains(&pb)
              });
              if is_sibling_drain || is_two_stage_pingpong_cp_async(kernel, lp, inst) {
                continue;
              }
              hits.push((inst, Severity::Reject));
            }
          }
          WaitKind::TmaBulk => {
            // A full global-visibility TMA store drain (`cp.async.bulk.wait_group 0`, without `.read`)
            // is required for memory ordering before a reachable inter-SM release barrier arrival.
            let is_publish_drain = !inst.has_exact_mod("read")
              && !release_signals.is_empty()
              && (release_signals.iter().any(|&(sb, si)| sb == inst.block_id && si > w_idx) || {
                let reach = reachable_within_loop(kernel, &lp.body, lp.header, inst.block_id);
                release_signals.iter().any(|&(sb, _)| sb != inst.block_id && reach.contains(&sb))
              });
            if !has_nested_loop && has_own_tma_store && !is_publish_drain {
              hits.push((inst, Severity::Reject));
            }
          }
          WaitKind::Wgmma => {
            if !inner_has_wgmma && has_own_wgmma {
              // Single-warpgroup FlashAttention legitimately drains QK wgmma before online softmax.
              let sev = if has_softmax_ops { Severity::Warn } else { Severity::Reject };
              hits.push((inst, sev));
            }
          }
        }
      }
    }

    if !hits.is_empty() {
      let sev = if hits.iter().any(|&(_, s)| s == Severity::Reject) {
        Severity::Reject
      } else {
        Severity::Warn
      };
      let first = hits.iter().find(|&&(_, s)| s == sev).map_or(hits[0].0, |&(i, _)| i);
      return vec![Finding {
        rule_id: self.id().into(),
        severity: sev,
        kernel: kernel.name.to_string(),
        line: first.line,
        loop_depth: first.loop_depth,
        instruction: first.format_short(),
        count: hits.len(),
        why_slow: "Waiting for 0 in-flight async groups inside a loop completely drains the cp.async/TMA/WGMMA pipeline each iteration, exposing full memory/MMA latency instead of overlapping stages.".into(),
        mgpu_fix: "Enable software pipelining with max_concurrent_steps >= 2 (or plgpu.emit_pipeline with multi-buffered SMEM slots) so loops wait on N >= 1 in-flight groups.".into(),
      }];
    }
    Vec::new()
  }
}

enum WaitKind {
  CpAsync,
  TmaBulk,
  Wgmma,
}

/// True when `wait_inst` (`cp.async.wait_group 0`) closes a genuine 2-stage ping-pong loop:
/// a prologue `cp.async` reaches `lp.header` before entering the loop, and within `lp` there is
/// substantial compute (MMA or >= 8 FP/ALU ops) separating the loop's `cp.async`/`commit_group`
/// from `wait_inst`, proving the wait overlaps the previous stage's compute with the next stage's fetch.
fn is_two_stage_pingpong_cp_async(
  kernel: &KernelIr<'_>,
  lp: &NaturalLoop,
  wait_inst: &Instruction<'_>,
) -> bool {
  let pre_header_blocks = blocks_reaching_header_outside_loop(kernel, &lp.body, lp.header);
  let has_prologue_cp = pre_header_blocks.iter().any(|&bid| {
    kernel.instructions[kernel.blocks[bid].inst_range.clone()]
      .iter()
      .any(Instruction::is_cp_async)
  });
  if !has_prologue_cp {
    return false;
  }
  let (pro_in_flight, pro_loop) = crate::stage_timeline::estimate_prologue_in_flight(kernel, lp);

  let Some(w_idx) = kernel
    .blocks[wait_inst.block_id]
    .inst_range
    .clone()
    .find(|&idx| std::ptr::eq(&kernel.instructions[idx], wait_inst))
  else {
    return false;
  };

  let mut producer_idxs: Vec<usize> = Vec::new();
  for &bid in &lp.body {
    if kernel.blocks[bid].loop_depth != lp.depth {
      continue;
    }
    for idx in kernel.blocks[bid].inst_range.clone() {
      let i = &kernel.instructions[idx];
      if i.is_cp_async() || is_cp_async_commit(i) {
        producer_idxs.push(idx);
      }
    }
  }
  if producer_idxs.is_empty() {
    return false;
  }

  // Check if any loop cp.async / commit_group reaches `w_idx` (either within the same iteration or
  // across the loop backedge when `w_idx` sits at the top of `lp.header` and prologue left a stage
  // in flight) across intervening MMA or >= 8 FP compute instructions.
  for prod_idx in producer_idxs {
    let intra = intervening_path_ranges(kernel, &lp.body, lp.header, prod_idx, w_idx);
    let ranges = if !intra.is_empty() {
      intra
    } else if pro_in_flight > 0 || pro_loop {
      backedge_path_ranges(kernel, &lp.body, lp.header, prod_idx, w_idx)
    } else {
      Vec::new()
    };
    if ranges.is_empty() {
      continue;
    }
    let mut has_mma = false;
    let mut fp_ops = 0usize;
    let mut drained_early = false;
    'scan: for &(start, end) in &ranges {
      for k in start..end {
        let i = &kernel.instructions[k];
        if cp_async_wait_group_n(i) == Some(0) {
          drained_early = true;
          break 'scan;
        }
        if i.is_cp_async() || is_cp_async_commit(i) || cp_async_wait_group_n(i).is_some() {
          has_mma = false;
          fp_ops = 0;
        } else if matches!(i.opcode, "mma" | "wgmma" | "tcgen05" | "tcgen06") {
          has_mma = true;
        } else if matches!(i.opcode, "fma" | "mad" | "mul" | "add" | "ex2" | "sin" | "cos")
          && i.dtype.is_some_and(crate::ir::DataType::is_float)
        {
          fp_ops += 1;
        }
      }
    }
    if !drained_early && (has_mma || fp_ops >= 8) {
      return true;
    }
  }
  false
}

/// Shortest path ranges from `prod_idx` to `w_idx` wrapping once across the loop backedge into `header`:
/// `prod_idx -> ... -> latch -> header -> ... -> w_idx`.
fn backedge_path_ranges(
  kernel: &KernelIr<'_>,
  loop_body: &BTreeSet<usize>,
  header: usize,
  prod_idx: usize,
  w_idx: usize,
) -> Vec<(usize, usize)> {
  let tb = kernel.instructions[prod_idx].block_id;
  let wb = kernel.instructions[w_idx].block_id;
  // 1. Shortest path inside `loop_body` from `tb` to a latch block whose succs contain `header`.
  let mut parent: FastHashMap<usize, usize> = FastHashMap::default();
  let mut q = VecDeque::new();
  let mut latch = if kernel.blocks[tb].succs.contains(&header) { Some(tb) } else { None };
  if latch.is_none() {
    q.push_back(tb);
    while let Some(u) = q.pop_front() {
      for &s in &kernel.blocks[u].succs {
        if s == header {
          latch = Some(u);
          break;
        }
        if loop_body.contains(&s) && s != tb && !parent.contains_key(&s) {
          parent.insert(s, u);
          q.push_back(s);
        }
      }
      if latch.is_some() {
        break;
      }
    }
  }
  let Some(latch_bid) = latch else {
    return Vec::new();
  };
  let mut seg1 = vec![latch_bid];
  let mut cur = latch_bid;
  while cur != tb {
    let Some(&p) = parent.get(&cur) else {
      return Vec::new();
    };
    seg1.push(p);
    cur = p;
  }
  seg1.reverse();

  let mut ranges = Vec::with_capacity(seg1.len() + 2);
  for (pos, &bid) in seg1.iter().enumerate() {
    let r = &kernel.blocks[bid].inst_range;
    if pos == 0 {
      ranges.push((prod_idx + 1, r.end));
    } else {
      ranges.push((r.start, r.end));
    }
  }

  // 2. Shortest path inside `loop_body` from `header` to `wb` (stopping before `w_idx`).
  if wb == header {
    ranges.push((kernel.blocks[header].inst_range.start, w_idx));
    return ranges;
  }
  let mut parent2: FastHashMap<usize, usize> = FastHashMap::default();
  let mut q2 = VecDeque::new();
  q2.push_back(header);
  while let Some(u) = q2.pop_front() {
    if u == wb {
      break;
    }
    for &s in &kernel.blocks[u].succs {
      if s != header && loop_body.contains(&s) && !parent2.contains_key(&s) {
        parent2.insert(s, u);
        q2.push_back(s);
      }
    }
  }
  if !parent2.contains_key(&wb) {
    return Vec::new();
  }
  let mut seg2 = vec![wb];
  let mut cur2 = wb;
  while cur2 != header {
    let Some(&p) = parent2.get(&cur2) else {
      return Vec::new();
    };
    seg2.push(p);
    cur2 = p;
  }
  seg2.reverse();
  for (pos, &bid) in seg2.iter().enumerate() {
    let r = &kernel.blocks[bid].inst_range;
    if pos + 1 == seg2.len() {
      ranges.push((r.start, w_idx));
    } else {
      ranges.push((r.start, r.end));
    }
  }
  ranges
}

pub struct UnpipelinedTmaLoopRule;

impl Rule for UnpipelinedTmaLoopRule {
  fn id(&self) -> &str {
    "unpipelined-tma-loop"
  }
  fn summary(&self) -> &str {
    "Rejects single-stage TMA global->shared load immediately followed by mbarrier.try_wait in the same loop with no prologue prefetch"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }
  fn min_sm(&self) -> u32 {
    90
  }
  fn is_memory_or_pipeline(&self) -> bool {
    true
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    if !kernel.caps.has_tma_gmem_to_smem {
      return Vec::new();
    }

    for lp in &kernel.loops {
      if lp.is_mbarrier_spin {
        continue;
      }
      let has_nested_tma_loop = nested_loop_has(kernel, lp, Instruction::is_tma_gmem_to_smem);
      if has_nested_tma_loop {
        continue;
      }

      // Check whether any unawaited TMA global->shared prefetch exists in a block reaching `lp.header`
      // from outside `lp.body` (handles both straight-line prologues and prologue prefetch loops,
      // while ignoring unrelated already-awaited loads such as FlashAttention's pre-loop Q load).
      let pre_header_blocks = blocks_reaching_header_outside_loop(kernel, &lp.body, lp.header);
      let has_prologue_prefetch = has_unawaited_prologue_tma(kernel, &pre_header_blocks, lp.header);
      if has_prologue_prefetch {
        continue;
      }
      let has_any_prologue_tma = pre_header_blocks.iter().any(|&bid| {
        kernel.instructions[kernel.blocks[bid].inst_range.clone()]
          .iter()
          .any(Instruction::is_tma_gmem_to_smem)
      });

      let mut tma_loads: Vec<(usize, &Instruction<'_>)> = Vec::new();
      let mut waits: Vec<(usize, &Instruction<'_>)> = Vec::new();
      for &bid in &lp.body {
        for idx in kernel.blocks[bid].inst_range.clone() {
          let inst = &kernel.instructions[idx];
          if inst.is_tma_gmem_to_smem() {
            tma_loads.push((idx, inst));
          } else if inst.opcode == "mbarrier"
            && (inst.has_mod("try_wait") || inst.has_mod("test_wait"))
          {
            waits.push((idx, inst));
          }
        }
      }
      if tma_loads.is_empty() || waits.is_empty() {
        continue;
      }

      for &(tma_idx, tma) in &tma_loads {
        let reachable = reachable_within_loop(kernel, &lp.body, lp.header, tma.block_id);
        let tma_bar = tma.barrier_operand_key();
        let tma_bar_regs: Vec<&str> = tma
          .operands
          .iter()
          .rev()
          .find(|op| matches!(op, crate::ir::Operand::Mem(_)))
          .map_or_else(Vec::new, crate::ir::Operand::regs);
        for &(w_idx, w) in &waits {
          let same_iter_after = if w.block_id == tma.block_id {
            w_idx > tma_idx
          } else {
            reachable.contains(&w.block_id)
          };
          if !same_iter_after {
            continue;
          }
          let w_bar = w.barrier_operand_key();
          let bar_matches = match (tma_bar.as_deref(), w_bar.as_deref()) {
            (Some(a), Some(b)) => {
              barrier_matches_at_wait(kernel, &lp.body, lp.header, tma_idx, w_idx, a, b, &tma_bar_regs)
            }
            _ => true,
          };
          if bar_matches {
            if has_any_prologue_tma {
              let ranges = intervening_path_ranges(kernel, &lp.body, lp.header, tma_idx, w_idx);
              let mut has_mma = false;
              let mut fp_ops = 0usize;
              for &(start, end) in &ranges {
                for k in start..end {
                  let i = &kernel.instructions[k];
                  if matches!(i.opcode, "mma" | "wgmma" | "tcgen05" | "tcgen06") {
                    has_mma = true;
                  } else if matches!(i.opcode, "fma" | "mad" | "mul" | "add" | "ex2" | "sin" | "cos")
                    && i.dtype.is_some_and(crate::ir::DataType::is_float)
                  {
                    fp_ops += 1;
                  }
                }
              }
              if has_mma || fp_ops >= 8 {
                continue;
              }
            }
            return vec![Finding {
              rule_id: self.id().into(),
              severity: Severity::Reject,
              kernel: kernel.name.to_string(),
              line: w.line,
              loop_depth: lp.depth,
              instruction: w.format_short(),
              count: 1,
              why_slow: "Loop issues TMA global->shared load and immediately waits on the same mbarrier in the same iteration with zero prologue prefetch, exposing full HBM/L2 latency every step.".into(),
              mgpu_fix: "Prefetch >= 1 tile before the loop or use plgpu.emit_pipeline(..., max_concurrent_steps=2) with multi-buffered SMEM slots and barriers.".into(),
            }];
          }
        }
      }
    }
    Vec::new()
  }
}

/// True if `pre_blocks` contains a TMA global->shared load with a path to `header` that does NOT
/// pass through a matching `mbarrier.try_wait`/`test_wait`.
fn has_unawaited_prologue_tma(
  kernel: &KernelIr<'_>,
  pre_blocks: &BTreeSet<usize>,
  header: usize,
) -> bool {
  for &bid in pre_blocks {
    let range = kernel.blocks[bid].inst_range.clone();
    for idx in range.clone() {
      let inst = &kernel.instructions[idx];
      if !inst.is_tma_gmem_to_smem() {
        continue;
      }
      let tma_bar = inst.barrier_operand_key();
      let is_matching_wait = |w: &Instruction<'_>| {
        w.opcode == "mbarrier"
          && (w.has_mod("try_wait") || w.has_mod("test_wait"))
          && match (tma_bar.as_deref(), w.barrier_operand_key().as_deref()) {
            (Some(a), Some(b)) => a == b,
            _ => false,
          }
      };
      if (idx + 1..range.end).any(|k| is_matching_wait(&kernel.instructions[k])) {
        continue;
      }
      let mut visited = BTreeSet::new();
      let mut queue = VecDeque::new();
      for &s in &kernel.blocks[bid].succs {
        if s == header {
          return true;
        }
        if pre_blocks.contains(&s) && visited.insert(s) {
          queue.push_back(s);
        }
      }
      while let Some(u) = queue.pop_front() {
        if kernel.instructions[kernel.blocks[u].inst_range.clone()].iter().any(&is_matching_wait) {
          continue;
        }
        for &s in &kernel.blocks[u].succs {
          if s == header {
            return true;
          }
          if pre_blocks.contains(&s) && visited.insert(s) {
            queue.push_back(s);
          }
        }
      }
    }
  }
  false
}

/// Instruction index ranges `(start, end)` along a shortest intra-iteration path from `tma_idx` to `w_idx`
/// inside `loop_body` (handling 0-hop same-block, 1-hop spin-wait, and multi-hop `elect.sync` merge paths).
fn intervening_path_ranges(
  kernel: &KernelIr<'_>,
  loop_body: &BTreeSet<usize>,
  header: usize,
  tma_idx: usize,
  w_idx: usize,
) -> Vec<(usize, usize)> {
  let tb = kernel.instructions[tma_idx].block_id;
  let wb = kernel.instructions[w_idx].block_id;
  if tb == wb {
    return if w_idx > tma_idx { vec![(tma_idx + 1, w_idx)] } else { Vec::new() };
  }
  let mut parent: FastHashMap<usize, usize> = FastHashMap::default();
  let mut q = VecDeque::new();
  q.push_back(tb);
  while let Some(u) = q.pop_front() {
    if u == wb {
      break;
    }
    for &s in &kernel.blocks[u].succs {
      if s != header && loop_body.contains(&s) && s != tb && !parent.contains_key(&s) {
        parent.insert(s, u);
        q.push_back(s);
      }
    }
  }
  if !parent.contains_key(&wb) {
    return Vec::new();
  }
  let mut path = vec![wb];
  let mut cur = wb;
  while let Some(&p) = parent.get(&cur) {
    path.push(p);
    if p == tb {
      break;
    }
    cur = p;
  }
  path.reverse();
  let mut ranges = Vec::with_capacity(path.len());
  for (pos, &bid) in path.iter().enumerate() {
    let r = &kernel.blocks[bid].inst_range;
    if pos == 0 {
      ranges.push((tma_idx + 1, r.end));
    } else if pos + 1 == path.len() {
      ranges.push((r.start, w_idx));
    } else {
      ranges.push((r.start, r.end));
    }
  }
  ranges
}

/// True if `mbarrier.try_wait` operand `b` still refers to the same barrier value as TMA operand `a`
/// after propagating `mov` aliases and killing overwritten registers along the intra-iteration path.
#[allow(clippy::too_many_arguments)]
fn barrier_matches_at_wait<'a>(
  kernel: &KernelIr<'a>,
  loop_body: &BTreeSet<usize>,
  header: usize,
  tma_idx: usize,
  w_idx: usize,
  a: &'a str,
  b: &'a str,
  tma_bar_regs: &[&'a str],
) -> bool {
  let ranges = intervening_path_ranges(kernel, loop_body, header, tma_idx, w_idx);
  let propagate = |mut aliases: BTreeSet<&'a str>| {
    for &(start, end) in &ranges {
      for k in start..end {
        let inst = &kernel.instructions[k];
        let mut copied_alias = false;
        if inst.opcode == "mov" {
          if let Some(src) = inst.operands.get(1) {
            src.for_each_reg(|r| {
              if aliases.contains(r) {
                copied_alias = true;
              }
            });
          }
        }
        if copied_alias {
          inst.for_each_dst_reg(|d| {
            aliases.insert(d);
          });
        } else if inst.predicate.is_none() {
          inst.for_each_dst_reg(|d| {
            aliases.remove(d);
          });
        }
      }
    }
    aliases
  };
  if a == b {
    if tma_bar_regs.is_empty() {
      return true;
    }
    let live = propagate(tma_bar_regs.iter().copied().collect());
    return tma_bar_regs.iter().all(|r| live.contains(r));
  }
  let Some(a_reg) = a.strip_prefix('[').and_then(|s| s.strip_suffix(']')) else {
    return false;
  };
  let Some(b_reg) = b.strip_prefix('[').and_then(|s| s.strip_suffix(']')) else {
    return false;
  };
  propagate(BTreeSet::from([a_reg])).contains(b_reg)
}

/// Blocks outside `loop_body` that can reach `header` via predecessors without re-entering `loop_body`.
pub(crate) fn blocks_reaching_header_outside_loop(
  kernel: &KernelIr<'_>,
  loop_body: &BTreeSet<usize>,
  header: usize,
) -> BTreeSet<usize> {
  let mut visited = BTreeSet::new();
  let mut queue = VecDeque::new();
  for &p in &kernel.blocks[header].preds {
    if !loop_body.contains(&p) && visited.insert(p) {
      queue.push_back(p);
    }
  }
  while let Some(u) = queue.pop_front() {
    for &p in &kernel.blocks[u].preds {
      if !loop_body.contains(&p) && visited.insert(p) {
        queue.push_back(p);
      }
    }
  }
  visited
}

fn reachable_within_loop(
  kernel: &KernelIr<'_>,
  loop_body: &BTreeSet<usize>,
  header: usize,
  start: usize,
) -> BTreeSet<usize> {
  let mut visited = BTreeSet::new();
  let mut queue = VecDeque::new();
  for &s in &kernel.blocks[start].succs {
    if s != header && loop_body.contains(&s) && visited.insert(s) {
      queue.push_back(s);
    }
  }
  while let Some(u) = queue.pop_front() {
    for &s in &kernel.blocks[u].succs {
      if s != header && loop_body.contains(&s) && visited.insert(s) {
        queue.push_back(s);
      }
    }
  }
  visited
}

pub struct ExcessiveBarSyncRule;

impl Rule for ExcessiveBarSyncRule {
  fn id(&self) -> &str {
    "excessive-bar-sync"
  }
  fn summary(&self) -> &str {
    "Flags back-to-back redundant bar.sync or excessive CTA barriers inside loops"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }
  fn is_memory_or_pipeline(&self) -> bool {
    true
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    let cta_threads = kernel.directives.threads_per_cta();
    let is_cta_bar = |i: &Instruction<'_>| is_full_cta_barrier(i, cta_threads);
    if !kernel.instructions.iter().any(is_cta_bar) {
      return Vec::new();
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum BarId<'a> {
      Empty,
      Const(i64),
      Reg(&'a str),
      Other(&'a str),
    }
    type BarKey<'a> = (BarId<'a>, Option<(&'a str, bool)>);

    fn bar_key<'a>(inst: &Instruction<'a>) -> BarKey<'a> {
      let cur_id = match inst.operands.first() {
        None => BarId::Empty,
        Some(op) if op.as_i64().is_some() => BarId::Const(op.as_i64().unwrap()),
        Some(crate::ir::Operand::Reg(r)) => BarId::Reg(r),
        Some(
          crate::ir::Operand::Ident(s)
          | crate::ir::Operand::Imm(s)
          | crate::ir::Operand::NegImm(s)
          | crate::ir::Operand::SymExpr(s),
        ) => BarId::Other(s),
        Some(_) => BarId::Empty,
      };
      let cur_pred = inst.predicate.as_ref().map(|p| (p.reg, p.negated));
      (cur_id, cur_pred)
    }
    let resets_bar = |inst: &Instruction<'_>, cur: BarKey<'_>| -> bool {
      let id_reg = match cur.0 {
        BarId::Reg(r) => Some(r),
        _ => None,
      };
      if id_reg.is_some() || cur.1.is_some() {
        let mut clobbers_key = false;
        inst.for_each_dst_reg(|d| {
          if id_reg == Some(d) || cur.1.is_some_and(|(preg, _)| d == preg) {
            clobbers_key = true;
          }
        });
        if clobbers_key {
          return true;
        }
      }
      matches!(
        inst.opcode,
        "ld"
          | "st"
          | "cp"
          | "atom"
          | "red"
          | "mma"
          | "wgmma"
          | "tcgen05"
          | "tcgen06"
          | "ldmatrix"
          | "stmatrix"
          | "mbarrier"
          | "fence"
          | "membar"
          | "call"
          | "tensormap"
          | "multimem"
          | "bar"
          | "barrier"
          | "setmaxnreg"
          | "clusterlaunchcontrol"
          | "griddepcontrol"
      )
    };

    // Forward CFG must-analysis: tracks whether ALL incoming paths from entry have already
    // executed an identical full-CTA `bar.sync` with zero intervening memory/shared/async/call ops.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum BarState<'a> {
      Top,
      None,
      Bar(BarKey<'a>),
    }
    let nb = kernel.blocks.len();
    let mut reachable = vec![false; nb];
    for &bid in &kernel.rpo {
      reachable[bid] = true;
    }
    let mut out_state = vec![BarState::Top; nb];
    fn meet<'a>(a: BarState<'a>, b: BarState<'a>) -> BarState<'a> {
      match (a, b) {
        (BarState::Top, x) | (x, BarState::Top) => x,
        (BarState::Bar(k1), BarState::Bar(k2)) if k1 == k2 => BarState::Bar(k1),
        _ => BarState::None,
      }
    }
    let transfer_block = |bid: usize, init| {
      let mut st = init;
      for inst in &kernel.instructions[kernel.blocks[bid].inst_range.clone()] {
        if is_cta_bar(inst) {
          st = BarState::Bar(bar_key(inst));
        } else if let BarState::Bar(key) = st {
          if resets_bar(inst, key) {
            st = BarState::None;
          }
        }
      }
      st
    };
    let compute_in = |bid: usize, out_st: &[_]| {
      if bid == 0 || kernel.blocks[bid].preds.is_empty() {
        return BarState::None;
      }
      let mut acc = BarState::Top;
      let mut any_pred = false;
      for &p in &kernel.blocks[bid].preds {
        if !reachable[p] {
          continue;
        }
        any_pred = true;
        acc = meet(acc, out_st[p]);
      }
      if any_pred { acc } else { BarState::None }
    };
    for _ in 0..nb.saturating_mul(2).max(16) {
      let mut changed = false;
      for &bid in &kernel.rpo {
        let in_st = compute_in(bid, &out_state);
        let next = transfer_block(bid, in_st);
        if next != out_state[bid] {
          out_state[bid] = next;
          changed = true;
        }
      }
      if !changed {
        break;
      }
    }

    let mut prologue_dup_bar: Option<&Instruction<'_>> = None;
    for &bid in &kernel.rpo {
      let mut st = compute_in(bid, &out_state);
      for inst in &kernel.instructions[kernel.blocks[bid].inst_range.clone()] {
        if is_cta_bar(inst) {
          let cur_key = bar_key(inst);
          if let BarState::Bar(prev_key) = st {
            if prev_key == cur_key {
              if inst.loop_depth >= 1 {
                return vec![Finding {
                  rule_id: self.id().into(),
                  severity: Severity::Reject,
                  kernel: kernel.name.to_string(),
                  line: inst.line,
                  loop_depth: inst.loop_depth,
                  instruction: inst.format_short(),
                  count: 2,
                  why_slow: "Back-to-back CTA bar.sync inside a loop with no intervening memory, shared, or async operation wastes an entire CTA synchronization round-trip every iteration.".into(),
                  mgpu_fix: "Remove duplicate Pallas barriers or pass unsafe_no_auto_barriers=True when managing explicit plgpu.Barrier synchronization.".into(),
                }];
              }
              if prologue_dup_bar.is_none() {
                prologue_dup_bar = Some(inst);
              }
            }
          }
          st = BarState::Bar(cur_key);
        } else if let BarState::Bar(key) = st {
          if resets_bar(inst, key) {
            st = BarState::None;
          }
        }
      }
    }

    let mut best_loop_warn: Option<(&Instruction<'_>, usize)> = None;
    for lp in &kernel.loops {
      if lp.is_mbarrier_spin || lp.has_nested_compute {
        continue;
      }
      let mut total_bars = 0usize;
      let mut first_bar: Option<&Instruction<'_>> = None;
      for &bid in &lp.body {
        if kernel.blocks[bid].loop_depth != lp.depth {
          continue;
        }
        for inst in &kernel.instructions[kernel.blocks[bid].inst_range.clone()] {
          if is_cta_bar(inst) {
            total_bars += 1;
            if first_bar.is_none() {
              first_bar = Some(inst);
            }
          }
        }
      }
      if total_bars < 2 {
        continue;
      }
      // Count max CTA bar.sync and async waits along any acyclic path inside the loop
      // so mutually exclusive branches are never double-counted.
      let mut blk_bar_counts: FastHashMap<usize, usize> = FastHashMap::default();
      let mut blk_cp_waits: FastHashMap<usize, usize> = FastHashMap::default();
      let mut blk_mbar_waits: FastHashMap<usize, usize> = FastHashMap::default();
      let mut blk_wgmma_waits: FastHashMap<usize, usize> = FastHashMap::default();

      for &bid in &lp.body {
        if kernel.blocks[bid].loop_depth != lp.depth {
          continue;
        }
        let mut cnt = 0usize;
        let mut cp_w = 0usize;
        let mut mb_w = 0usize;
        let mut wg_w = 0usize;
        for inst in &kernel.instructions[kernel.blocks[bid].inst_range.clone()] {
          if is_cta_bar(inst) {
            cnt += 1;
          } else if cp_async_wait_group_n(inst).is_some() {
            cp_w += 1;
          } else if is_mbarrier_wait(inst) {
            mb_w += 1;
          } else if inst.opcode == "wgmma" && inst.has_mod("wait_group") {
            wg_w += 1;
          }
        }
        blk_bar_counts.insert(bid, cnt);
        blk_cp_waits.insert(bid, cp_w);
        blk_mbar_waits.insert(bid, mb_w);
        blk_wgmma_waits.insert(bid, wg_w);
      }
      for other in &kernel.loops {
        if other.header != lp.header
          && lp.body.contains(&other.header)
          && other.depth == lp.depth + 1
          && other.is_mbarrier_spin
        {
          *blk_mbar_waits.entry(other.header).or_insert(0) += 1;
        }
      }
      let max_path_bars = max_loop_path_weight(kernel, lp, &blk_bar_counts);
      let cp_waits = max_loop_path_weight(kernel, lp, &blk_cp_waits);
      let mbar_waits = max_loop_path_weight(kernel, lp, &blk_mbar_waits);
      let wgmma_waits = max_loop_path_weight(kernel, lp, &blk_wgmma_waits);

      let async_stages = cp_waits.max(mbar_waits).max(wgmma_waits);
      let effective_bars = if async_stages >= 2 {
        max_path_bars.div_ceil(async_stages)
      } else {
        max_path_bars
      };
      if effective_bars >= 3 {
        let first = first_bar.unwrap();
        return vec![Finding {
          rule_id: self.id().into(),
          severity: Severity::Reject,
          kernel: kernel.name.to_string(),
          line: first.line,
          loop_depth: first.loop_depth,
          instruction: first.format_short(),
          count: max_path_bars,
          why_slow: format!(
            "{} full-CTA bar.sync barriers on one loop iteration path stall all warps repeatedly and collapse warp-level latency hiding.",
            max_path_bars
          ),
          mgpu_fix: "Switch from CTA-wide bar.sync to double-buffered SMEM stages with asynchronous plgpu.Barrier (mbarrier) and warp specialization.".into(),
        }];
      } else if effective_bars == 2
        && !kernel.caps.has_tma
        && !kernel.caps.has_wgmma
        && !kernel.caps.has_tcgen05
        && best_loop_warn.is_none()
      {
        best_loop_warn = Some((first_bar.unwrap(), max_path_bars));
      }
    }
    if let Some((first, count)) = best_loop_warn {
      return vec![Finding {
        rule_id: self.id().into(),
        severity: Severity::Warn,
        kernel: kernel.name.to_string(),
        line: first.line,
        loop_depth: first.loop_depth,
        instruction: first.format_short(),
        count,
        why_slow: "Two CTA bar.sync barriers per loop iteration (typical single-buffer load-sync-compute-sync) serialize memory load and compute phases.".into(),
        mgpu_fix: "Double-buffer SMEM (max_concurrent_steps >= 2) to eliminate one barrier per iteration and overlap loads with compute.".into(),
      }];
    }
    if let Some(inst) = prologue_dup_bar {
      return vec![Finding {
        rule_id: self.id().into(),
        severity: Severity::Warn,
        kernel: kernel.name.to_string(),
        line: inst.line,
        loop_depth: inst.loop_depth,
        instruction: inst.format_short(),
        count: 2,
        why_slow: "Back-to-back CTA bar.sync outside loops (prologue/epilogue) adds a redundant synchronization round-trip at launch/exit.".into(),
        mgpu_fix: "Remove duplicate Pallas barriers or ignore if emitted once by Mosaic GPU runtime prologue initialization.".into(),
      }];
    }
    Vec::new()
  }
}

fn max_loop_path_weight(
  kernel: &KernelIr<'_>,
  lp: &NaturalLoop,
  weights: &FastHashMap<usize, usize>,
) -> usize {
  let nb = kernel.blocks.len();
  let mut rpo_pos = vec![usize::MAX; nb];
  for (pos, &b) in kernel.rpo.iter().enumerate() {
    rpo_pos[b] = pos;
  }
  let mut best: Vec<Option<usize>> = vec![None; nb];
  best[lp.header] = Some(weights.get(&lp.header).copied().unwrap_or(0));
  let mut ans = best[lp.header].unwrap_or(0);
  for &u in &kernel.rpo {
    let Some(cur) = best[u] else {
      continue;
    };
    ans = ans.max(cur);
    let pu = rpo_pos[u];
    for &s in &kernel.blocks[u].succs {
      if s != lp.header && lp.body.contains(&s) && rpo_pos[s] > pu {
        let cand = cur + weights.get(&s).copied().unwrap_or(0);
        if best[s].is_none_or(|prev| cand > prev) {
          best[s] = Some(cand);
        }
      }
    }
  }
  ans
}
