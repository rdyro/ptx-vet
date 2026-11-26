use std::collections::{BTreeSet, VecDeque};

use crate::ir::{Instruction, KernelIr, NaturalLoop};
use crate::rules::{ArchContext, Finding, Rule, Severity};

/// True for PTX inline-asm spin-wait loops (`LAB: mbarrier.try_wait...; @!P bra LAB;`),
/// which act as a single blocking wait rather than a real nested compute/pipeline loop.
fn is_mbarrier_spin_loop(kernel: &KernelIr<'_>, lp: &NaturalLoop) -> bool {
  let mut has_mbarrier_wait = false;
  let mut inst_count = 0usize;
  for &bid in &lp.body {
    for inst in &kernel.instructions[kernel.blocks[bid].inst_range.clone()] {
      inst_count += 1;
      if inst.opcode == "mbarrier" && (inst.has_mod("try_wait") || inst.has_mod("test_wait")) {
        has_mbarrier_wait = true;
      } else if !matches!(inst.opcode, "bra" | "setp" | "selp" | "mov" | "nanosleep") {
        return false;
      }
    }
  }
  has_mbarrier_wait && inst_count <= 6
}

fn has_nested_compute_loop(kernel: &KernelIr<'_>, lp: &NaturalLoop) -> bool {
  kernel.loops.iter().any(|other| {
    other.header != lp.header
      && lp.body.contains(&other.header)
      && !is_mbarrier_spin_loop(kernel, other)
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
    let mut hits: Vec<&Instruction<'_>> = Vec::new();

    for lp in &kernel.loops {
      let has_nested_loop = has_nested_compute_loop(kernel, lp);
      let mut has_own_cp_async = false;
      let mut has_own_tma_store = false;
      let mut has_own_wgmma = false;
      let mut lp_waits: Vec<(&Instruction<'_>, WaitKind)> = Vec::new();

      for &bid in &lp.body {
        if kernel.blocks[bid].loop_depth != lp.depth {
          continue;
        }
        for inst in &kernel.instructions[kernel.blocks[bid].inst_range.clone()] {
          if inst.is_cp_async() {
            has_own_cp_async = true;
          } else if inst.is_tma() && !inst.is_tma_gmem_to_smem() {
            has_own_tma_store = true;
          } else if inst.opcode == "wgmma" && inst.has_mod("mma_async") {
            has_own_wgmma = true;
          }

          let is_cp_wait_all = inst.opcode == "cp" && inst.has_mod("async") && inst.has_mod("wait_all");
          let is_cp_bulk_wait_zero = inst.opcode == "cp"
            && inst.has_mod("async")
            && inst.has_mod("bulk")
            && inst.has_mod("wait_group")
            && inst.operands.first().and_then(|o| o.as_i64()) == Some(0);
          let is_cp_wait_zero = inst.opcode == "cp"
            && inst.has_mod("async")
            && !inst.has_mod("bulk")
            && inst.has_mod("wait_group")
            && inst.operands.first().and_then(|o| o.as_i64()) == Some(0);
          let is_wgmma_wait_zero = inst.opcode == "wgmma"
            && inst.has_mod("wait_group")
            && inst.operands.first().and_then(|o| o.as_i64()) == Some(0);

          if is_cp_wait_all || is_cp_wait_zero {
            lp_waits.push((inst, WaitKind::CpAsync));
          } else if is_cp_bulk_wait_zero {
            lp_waits.push((inst, WaitKind::TmaBulk));
          } else if is_wgmma_wait_zero {
            lp_waits.push((inst, WaitKind::Wgmma));
          }
        }
      }

      for (inst, kind) in lp_waits {
        match kind {
          WaitKind::CpAsync => {
            if has_own_cp_async || (!has_nested_loop && kernel.caps.has_cp_async) {
              hits.push(inst);
            }
          }
          WaitKind::TmaBulk => {
            // In an outer persistent loop wrapping an inner TMA pipeline (`has_nested_loop`),
            // `cp.async.bulk.wait_group 0` is a legitimate epilogue drain for the inner pipeline.
            // Inside an innermost TMA loop that issues TMA stores, `wait_group[.read] 0` stalls every iteration!
            if !has_nested_loop && (has_own_tma_store || inst.has_mod("read")) {
              hits.push(inst);
            }
          }
          WaitKind::Wgmma => {
            if has_own_wgmma || (!has_nested_loop && kernel.caps.has_wgmma) {
              hits.push(inst);
            }
          }
        }
      }
    }

    if let Some(first) = hits.first() {
      return vec![Finding {
        rule_id: self.id().into(),
        severity: Severity::Reject,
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
      // Only inspect innermost TMA loops (ignoring outer persistent loops that wrap a pipelined inner loop).
      let has_nested_tma_loop = kernel.loops.iter().any(|other| {
        other.header != lp.header
          && lp.body.contains(&other.header)
          && other.body.iter().any(|&bid| {
            kernel.instructions[kernel.blocks[bid].inst_range.clone()]
              .iter()
              .any(Instruction::is_tma_gmem_to_smem)
          })
      });
      if has_nested_tma_loop {
        continue;
      }

      // Check whether any TMA global->shared prefetch exists at a shallower loop depth
      // (covers both top-level prologue depth=0 and persistent outer-loop prologue depth=lp.depth-1).
      let has_outer_prefetch = kernel
        .instructions
        .iter()
        .any(|i| i.loop_depth < lp.depth && i.is_tma_gmem_to_smem());
      if has_outer_prefetch {
        continue;
      }

      // Collect TMA gmem->smem loads inside `lp` and reachable mbarrier waits on the same loop iteration.
      let mut tma_loads: Vec<&Instruction<'_>> = Vec::new();
      let mut waits: Vec<&Instruction<'_>> = Vec::new();
      for &bid in &lp.body {
        for inst in &kernel.instructions[kernel.blocks[bid].inst_range.clone()] {
          if inst.is_tma_gmem_to_smem() {
            tma_loads.push(inst);
          } else if inst.opcode == "mbarrier"
            && (inst.has_mod("try_wait") || inst.has_mod("test_wait"))
          {
            waits.push(inst);
          }
        }
      }
      if tma_loads.is_empty() || waits.is_empty() {
        continue;
      }

      for tma in &tma_loads {
        let reachable = reachable_within_loop(kernel, &lp.body, lp.header, tma.block_id);
        let tma_bar = tma.barrier_operand_key();
        for w in &waits {
          let same_iter_after = if w.block_id == tma.block_id {
            w.line > tma.line
          } else {
            reachable.contains(&w.block_id)
          };
          if !same_iter_after {
            continue;
          }
          // Match barrier operand when both specify explicit barrier registers/symbols to avoid
          // false positives on multi-barrier loops (e.g. waiting on a separate tcgen05/empty barrier).
          let bar_matches = match (tma_bar, w.barrier_operand_key()) {
            (Some(a), Some(b)) => a == b,
            _ => true,
          };
          if bar_matches {
            return vec![Finding {
              rule_id: self.id().into(),
              severity: Severity::Reject,
              kernel: kernel.name.to_string(),
              line: w.line,
              loop_depth: lp.depth,
              instruction: w.format_short(),
              count: 1,
              why_slow: "Loop issues TMA global->shared load and immediately waits on the same mbarrier in the same iteration with zero outer prefetch, exposing full HBM/L2 latency every step.".into(),
              mgpu_fix: "Prefetch >= 1 tile before the loop or use plgpu.emit_pipeline(..., max_concurrent_steps=2) with multi-buffered SMEM slots and barriers.".into(),
            }];
          }
        }
      }
    }
    Vec::new()
  }
}

/// Blocks inside `loop_body` forward-reachable from `start` without crossing back through `header`.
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
    let cta_threads = kernel.directives.threads_per_cta().map(i64::from);
    let is_cta_bar = |i: &Instruction<'_>| {
      if !matches!(i.opcode, "bar" | "barrier") || !i.has_mod("sync") || i.has_mod("warp") {
        return false;
      }
      match i.operands.len() {
        0 | 1 => true,
        // 2-operand `bar.sync 0, 128` with constant barrier ID 0 and CTA thread count is a full-CTA sync;
        // dynamic register ID `bar.sync %r_wg, 128` is Mosaic GPU's named warpgroup barrier.
        _ => match (
          i.operands.first().and_then(|o| o.as_i64()),
          i.operands.get(1).and_then(|o| o.as_i64()),
          cta_threads,
        ) {
          (Some(0), Some(cnt), Some(cta)) => cnt == cta,
          _ => false,
        },
      }
    };

    for block in &kernel.blocks {
      let mut prev_bar_id: Option<String> = None;
      for inst in &kernel.instructions[block.inst_range.clone()] {
        if is_cta_bar(inst) {
          let cur_id = inst.operands.first().map_or_else(String::new, |o| {
            let mut s = String::new();
            o.format(&mut s);
            s
          });
          if prev_bar_id.as_deref() == Some(cur_id.as_str()) {
            return vec![Finding {
              rule_id: self.id().into(),
              severity: Severity::Reject,
              kernel: kernel.name.to_string(),
              line: inst.line,
              loop_depth: inst.loop_depth,
              instruction: inst.format_short(),
              count: 2,
              why_slow: "Back-to-back CTA bar.sync with no intervening memory, shared, or async operation wastes an entire CTA synchronization round-trip.".into(),
              mgpu_fix: "Remove duplicate Pallas barriers or pass unsafe_no_auto_barriers=True when managing explicit plgpu.Barrier synchronization.".into(),
            }];
          }
          prev_bar_id = Some(cur_id);
        } else if matches!(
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
        ) {
          prev_bar_id = None;
        }
      }
    }

    for lp in &kernel.loops {
      // Only enforce per-iteration barrier budgets on innermost compute loops; outer persistent tile loops
      // legitimately bracket inner pipelines with prologue prefetch and epilogue drain barriers.
      if has_nested_compute_loop(kernel, lp) {
        continue;
      }
      let mut bars: Vec<&Instruction<'_>> = Vec::new();
      let mut async_stages = 0usize;
      for &bid in &lp.body {
        if kernel.blocks[bid].loop_depth != lp.depth {
          continue;
        }
        for inst in &kernel.instructions[kernel.blocks[bid].inst_range.clone()] {
          if is_cta_bar(inst) {
            bars.push(inst);
          } else if (inst.opcode == "cp" && inst.has_mod("async") && inst.has_mod("wait_group"))
            || (inst.opcode == "mbarrier" && (inst.has_mod("try_wait") || inst.has_mod("test_wait")))
            || (inst.opcode == "wgmma" && inst.has_mod("wait_group"))
          {
            async_stages += 1;
          }
        }
      }
      // Account for nvcc/LLVM unrolled async pipelines (e.g. 4x unrolled 1-barrier cp.async loop has 4 bars & 4 wait_groups).
      let effective_bars = if async_stages >= 2 {
        bars.len().div_ceil(async_stages)
      } else {
        bars.len()
      };
      if effective_bars >= 3 {
        let first = bars[0];
        return vec![Finding {
          rule_id: self.id().into(),
          severity: Severity::Reject,
          kernel: kernel.name.to_string(),
          line: first.line,
          loop_depth: first.loop_depth,
          instruction: first.format_short(),
          count: bars.len(),
          why_slow: format!(
            "{} full-CTA bar.sync barriers inside one loop body stall all warps repeatedly every iteration and collapse warp-level latency hiding.",
            bars.len()
          ),
          mgpu_fix: "Switch from CTA-wide bar.sync to double-buffered SMEM stages with asynchronous plgpu.Barrier (mbarrier) and warp specialization.".into(),
        }];
      } else if effective_bars == 2
        && !kernel.caps.has_tma
        && !kernel.caps.has_wgmma
        && !kernel.caps.has_tcgen05
      {
        let first = bars[0];
        return vec![Finding {
          rule_id: self.id().into(),
          severity: Severity::Warn,
          kernel: kernel.name.to_string(),
          line: first.line,
          loop_depth: first.loop_depth,
          instruction: first.format_short(),
          count: bars.len(),
          why_slow: "Two CTA bar.sync barriers per loop iteration (typical single-buffer load-sync-compute-sync) serialize memory load and compute phases.".into(),
          mgpu_fix: "Double-buffer SMEM (max_concurrent_steps >= 2) to eliminate one barrier per iteration and overlap loads with compute.".into(),
        }];
      }
    }
    Vec::new()
  }
}
