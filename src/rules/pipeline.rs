use crate::ir::{Instruction, KernelIr};
use crate::rules::{ArchContext, Finding, Rule, Severity};

pub struct UnpipelinedAsyncWaitRule;

impl Rule for UnpipelinedAsyncWaitRule {
  fn id(&self) -> &'static str {
    "unpipelined-async-wait"
  }
  fn summary(&self) -> &'static str {
    "Rejects wait_all or wait_group 0 inside innermost/producer loops (draining the async pipeline every iteration)"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    let mut hits: Vec<&Instruction<'_>> = Vec::new();

    for lp in &kernel.loops {
      // Check if this loop contains any deeper nested loop (e.g. persistent-kernel outer tile loop).
      let has_nested_loop = lp.body.iter().any(|&bid| kernel.blocks[bid].loop_depth > lp.depth);
      let mut has_own_cp_async = false;
      let mut has_own_wgmma = false;
      let mut lp_waits: Vec<(&Instruction<'_>, bool)> = Vec::new(); // (inst, is_wgmma)

      for &bid in &lp.body {
        if kernel.blocks[bid].loop_depth != lp.depth {
          continue;
        }
        for inst in &kernel.instructions[kernel.blocks[bid].inst_range.clone()] {
          if inst.is_cp_async() || inst.is_tma() {
            has_own_cp_async = true;
          } else if inst.opcode == "wgmma" && inst.has_mod("mma_async") {
            has_own_wgmma = true;
          }

          let is_cp_wait_all = inst.opcode == "cp" && inst.has_mod("async") && inst.has_mod("wait_all");
          let is_cp_wait_zero = inst.opcode == "cp"
            && inst.has_mod("async")
            && inst.has_mod("wait_group")
            && inst.operands.first().and_then(|o| o.as_i64()) == Some(0);
          let is_wgmma_wait_zero = inst.opcode == "wgmma"
            && inst.has_mod("wait_group")
            && inst.operands.first().and_then(|o| o.as_i64()) == Some(0);

          if is_cp_wait_all || is_cp_wait_zero {
            lp_waits.push((inst, false));
          } else if is_wgmma_wait_zero {
            lp_waits.push((inst, true));
          }
        }
      }

      for (inst, is_wgmma) in lp_waits {
        let same_level_producer = if is_wgmma { has_own_wgmma } else { has_own_cp_async };
        if !has_nested_loop || same_level_producer {
          hits.push(inst);
        }
      }
    }

    if let Some(first) = hits.first() {
      return vec![Finding {
        rule_id: self.id(),
        severity: Severity::Reject,
        kernel: kernel.name.to_string(),
        line: first.line,
        loop_depth: first.loop_depth,
        instruction: first.format_short(),
        count: hits.len(),
        why_slow: "Waiting for 0 in-flight async groups inside a loop completely drains the cp.async/WGMMA pipeline each iteration, exposing full memory/MMA latency instead of overlapping stages.".into(),
        mgpu_fix: "Enable software pipelining with max_concurrent_steps >= 2 (or plgpu.emit_pipeline with multi-buffered SMEM slots) so loops wait on N >= 1 in-flight groups.".into(),
      }];
    }
    Vec::new()
  }
}

pub struct UnpipelinedTmaLoopRule;

impl Rule for UnpipelinedTmaLoopRule {
  fn id(&self) -> &'static str {
    "unpipelined-tma-loop"
  }
  fn summary(&self) -> &'static str {
    "Rejects single-stage TMA global->shared load immediately followed by mbarrier.try_wait in the same loop with no prologue prefetch"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    if !kernel.caps.has_tma {
      return Vec::new();
    }

    // Check whether any TMA global->shared prefetch exists outside loops (prologue pipelining).
    let has_prologue_prefetch =
      kernel.instructions.iter().any(|i| i.loop_depth == 0 && i.is_tma_gmem_to_smem());
    if has_prologue_prefetch {
      return Vec::new();
    }

    for lp in &kernel.loops {
      let mut first_tma_line: Option<usize> = None;
      let mut wait_after_tma: Option<&Instruction<'_>> = None;

      for &bid in &lp.body {
        for inst in &kernel.instructions[kernel.blocks[bid].inst_range.clone()] {
          if inst.is_tma_gmem_to_smem() && first_tma_line.is_none() {
            first_tma_line = Some(inst.line);
          } else if inst.opcode == "mbarrier"
            && (inst.has_mod("try_wait") || inst.has_mod("test_wait"))
            && first_tma_line.is_some_and(|tma_line| inst.line > tma_line)
          {
            wait_after_tma = Some(inst);
            break;
          }
        }
        if wait_after_tma.is_some() {
          break;
        }
      }

      if let Some(wait_inst) = wait_after_tma {
        return vec![Finding {
          rule_id: self.id(),
          severity: Severity::Reject,
          kernel: kernel.name.to_string(),
          line: wait_inst.line,
          loop_depth: lp.depth,
          instruction: wait_inst.format_short(),
          count: 1,
          why_slow: "Loop issues TMA global->shared load and immediately waits on mbarrier in the same iteration with zero prologue prefetch, exposing full HBM/L2 latency every step.".into(),
          mgpu_fix: "Prefetch >= 1 tile before the loop or use plgpu.emit_pipeline(..., max_concurrent_steps=2) with multi-buffered SMEM slots and barriers.".into(),
        }];
      }
    }
    Vec::new()
  }
}

pub struct ExcessiveBarSyncRule;

impl Rule for ExcessiveBarSyncRule {
  fn id(&self) -> &'static str {
    "excessive-bar-sync"
  }
  fn summary(&self) -> &'static str {
    "Flags back-to-back redundant bar.sync or excessive CTA barriers inside loops"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    // Full-CTA barrier only: excludes `bar.warp.sync` (__syncwarp) and partial named barriers `bar.sync id, cnt`.
    let is_cta_bar = |i: &Instruction<'_>| {
      matches!(i.opcode, "bar" | "barrier")
        && i.has_mod("sync")
        && !i.has_mod("warp")
        && i.operands.len() <= 1
    };

    // 1. Back-to-back redundant CTA barriers with no intervening side-effecting ops.
    for block in &kernel.blocks {
      let mut prev_bar: Option<&Instruction<'_>> = None;
      for inst in &kernel.instructions[block.inst_range.clone()] {
        if is_cta_bar(inst) {
          if prev_bar.is_some() {
            return vec![Finding {
              rule_id: self.id(),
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
          prev_bar = Some(inst);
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
            | "ldmatrix"
            | "stmatrix"
            | "mbarrier"
            | "fence"
            | "membar"
            | "call"
            | "tensormap"
            | "multimem"
        ) {
          prev_bar = None;
        }
      }
    }

    // 2. High-frequency CTA bar.sync directly inside a single loop level (not double-counting nested loops).
    for lp in &kernel.loops {
      let mut bars: Vec<&Instruction<'_>> = Vec::new();
      for &bid in &lp.body {
        if kernel.blocks[bid].loop_depth != lp.depth {
          continue;
        }
        for inst in &kernel.instructions[kernel.blocks[bid].inst_range.clone()] {
          if is_cta_bar(inst) {
            bars.push(inst);
          }
        }
      }
      if bars.len() >= 3 {
        let first = bars[0];
        return vec![Finding {
          rule_id: self.id(),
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
      } else if bars.len() == 2 && !kernel.caps.has_tma && !kernel.caps.has_wgmma {
        let first = bars[0];
        return vec![Finding {
          rule_id: self.id(),
          severity: Severity::Warn,
          kernel: kernel.name.to_string(),
          line: first.line,
          loop_depth: first.loop_depth,
          instruction: first.format_short(),
          count: 2,
          why_slow: "Two CTA bar.sync barriers per loop iteration (typical single-buffer load-sync-compute-sync) serialize memory load and compute phases.".into(),
          mgpu_fix: "Double-buffer SMEM (max_concurrent_steps >= 2) to eliminate one barrier per iteration and overlap loads with compute.".into(),
        }];
      }
    }
    Vec::new()
  }
}
