use std::collections::HashSet;

use crate::ir::{DataType, GpuGen, Instruction, KernelIr, StateSpace};
use crate::rules::{ArchContext, Finding, Rule, RuleTier, Severity};

pub struct ScalarSmemForMmaRule;

impl Rule for ScalarSmemForMmaRule {
  fn id(&self) -> &str {
    "scalar-smem-for-mma"
  }
  fn summary(&self) -> &str {
    "Rejects scalar ld.shared in Tensor Core kernels instead of ldmatrix or WGMMA descriptors"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    if !kernel.caps.has_any_tensor_core() {
      return Vec::new();
    }

    let is_narrow_smem_ld = |i: &&Instruction<'_>| {
      i.opcode == "ld"
        && i.state_space == StateSpace::Shared
        && i.transfer_bits() <= 32
        && !i.has_mod("volatile")
        && !i.has_mod("acquire")
    };

    let uses_fast_feed = kernel.caps.has_ldmatrix || kernel.caps.has_wgmma || kernel.caps.has_tcgen05;

    let in_loop: Vec<&Instruction<'_>> =
      kernel.instructions.iter().filter(|i| i.loop_depth >= 1 && is_narrow_smem_ld(i)).collect();
    let in_loop_sub32: Vec<&Instruction<'_>> =
      in_loop.iter().copied().filter(|i| i.transfer_bits() <= 16).collect();
    let outside_loop: Vec<&Instruction<'_>> =
      kernel.instructions.iter().filter(|i| i.loop_depth == 0 && is_narrow_smem_ld(i)).collect();

    let hits = if uses_fast_feed {
      if in_loop_sub32.len() >= 2 {
        in_loop_sub32
      } else if in_loop.len() >= 6 {
        in_loop
      } else if outside_loop.len() >= 8 {
        outside_loop
      } else {
        return Vec::new();
      }
    } else if in_loop.len() >= 2 {
      in_loop
    } else if outside_loop.len() >= 4 {
      outside_loop
    } else {
      return Vec::new();
    };

    let first = hits[0];
    vec![Finding {
      rule_id: self.id().into(),
      severity: Severity::Reject,
      kernel: kernel.name.to_string(),
      line: first.line,
      loop_depth: first.loop_depth,
      instruction: first.format_short(),
      count: hits.len(),
      why_slow: format!(
        "Tensor Core kernel issues narrow {}-bit ld.shared loads instead of warp-cooperative ldmatrix.sync.aligned, WGMMA SMEM descriptors, or ld.shared.v4.b32, burning 4x-8x LSU slots and inviting bank conflicts.",
        first.transfer_bits()
      ),
      mgpu_fix: "Add plgpu.TilingTransform + plgpu.SwizzleTransform to SMEM operand allocations so Mosaic feeds MMA directly via ldmatrix or swizzled SMEM descriptors.".into(),
    }]
  }
}

pub struct HotLoopLayoutRelayoutRule;

impl Rule for HotLoopLayoutRelayoutRule {
  fn id(&self) -> &str {
    "hot-loop-layout-relayout"
  }
  fn summary(&self) -> &str {
    "Rejects dynamic-lane shfl.sync.idx or flags dense prmt.b32 floods inside loops (silent layout relayout)"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    let dynamic_shfl_idx: Vec<&Instruction<'_>> = kernel
      .instructions
      .iter()
      .filter(|i| {
        i.loop_depth >= 1
          && i.opcode == "shfl"
          && i.has_exact_mod("idx")
          && i.operands.get(2).and_then(|o| o.as_i64()).is_none()
      })
      .collect();

    if dynamic_shfl_idx.len() >= 2
      || (!dynamic_shfl_idx.is_empty() && kernel.caps.has_any_tensor_core())
    {
      let first = dynamic_shfl_idx[0];
      return vec![Finding {
        rule_id: self.id().into(),
        severity: Severity::Reject,
        kernel: kernel.name.to_string(),
        line: first.line,
        loop_depth: first.loop_depth,
        instruction: first.format_short(),
        count: dynamic_shfl_idx.len(),
        why_slow: "In-loop dynamic shfl.sync.idx cross-lane permutations indicate an implicit register-layout conversion between producer and consumer, stalling the inner loop on warp shuffle bandwidth.".into(),
        mgpu_fix: "Align fragment layouts explicitly (e.g. plgpu.Layout.WGMMA / WGMMA_ROW) or pass through swizzled SMEM; inspect MOSAIC_GPU_DUMP_CONSTRAINT_SYSTEM=1.".into(),
      }];
    }

    // Scope prmt floods per loop and emit Warn when no dynamic shfl.idx is present
    // (avoids hard-rejecting legitimate INT4/FP8 in-register dequantization loops).
    for lp in &kernel.loops {
      let mut prmts: Vec<&Instruction<'_>> = Vec::new();
      for &bid in &lp.body {
        if kernel.blocks[bid].loop_depth != lp.depth {
          continue;
        }
        for inst in &kernel.instructions[kernel.blocks[bid].inst_range.clone()] {
          if inst.opcode == "prmt" {
            prmts.push(inst);
          }
        }
      }
      if prmts.len() >= 4 {
        let first = prmts[0];
        return vec![Finding {
          rule_id: self.id().into(),
          severity: Severity::Warn,
          kernel: kernel.name.to_string(),
          line: first.line,
          loop_depth: first.loop_depth,
          instruction: first.format_short(),
          count: prmts.len(),
          why_slow: format!(
            "{} prmt byte-permute instructions inside one loop signal register packing/unpacking or incompatible sub-word layouts.",
            prmts.len()
          ),
          mgpu_fix: "Keep packed fp16/bf16/fp8 layouts aligned to native MMA operand layouts (or suppress if intentional INT4/FP8 dequantization).".into(),
        }];
      }
    }
    Vec::new()
  }
}

pub struct F32FmaLoopMissedTcRule;

impl Rule for F32FmaLoopMissedTcRule {
  fn id(&self) -> &str {
    "f32-fma-loop-missed-tc"
  }
  fn summary(&self) -> &str {
    "Rejects dense inner-loop floating-point FMA accumulation that missed Tensor Cores"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }
  fn tier(&self) -> RuleTier {
    RuleTier::Ml
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    if kernel.caps.has_any_tensor_core() {
      return Vec::new();
    }

    let is_reg_reg_fp_fma = |inst: &Instruction<'_>| -> Option<usize> {
      if inst.opcode != "fma" {
        return None;
      }
      let weight = match inst.dtype {
        Some(DataType::F32 | DataType::F16 | DataType::Bf16) => 1,
        Some(DataType::F32x2 | DataType::F16x2 | DataType::Bf16x2) => 2,
        _ => return None,
      };
      let mul_a_is_reg = inst.operands.get(1).is_some_and(|o| !o.regs().is_empty());
      let mul_b_is_reg = inst.operands.get(2).is_some_and(|o| !o.regs().is_empty());
      if mul_a_is_reg && mul_b_is_reg { Some(weight) } else { None }
    };

    for lp in &kernel.loops {
      // Pass 1: collect all FMA destinations and propagate across `mov` aliases (handles rotated blocks and phi-movs).
      let mut fma_defs: HashSet<&str> = HashSet::new();
      let mut loop_insts: Vec<&Instruction<'_>> = Vec::new();
      for &bid in &lp.body {
        if kernel.blocks[bid].loop_depth != lp.depth {
          continue;
        }
        for inst in &kernel.instructions[kernel.blocks[bid].inst_range.clone()] {
          loop_insts.push(inst);
          if is_reg_reg_fp_fma(inst).is_some() {
            for d in inst.dst_regs() {
              fma_defs.insert(d);
            }
          }
        }
      }
      if fma_defs.is_empty() {
        continue;
      }
      for inst in &loop_insts {
        if inst.opcode == "mov" {
          if let (Some(dst), Some(src)) = (inst.operands.first(), inst.operands.get(1)) {
            if src.regs().iter().any(|r| fma_defs.contains(r)) {
              for d in dst.regs() {
                fma_defs.insert(d);
              }
            }
          }
        }
      }

      // Pass 2: count weighted FMAs, accumulating FMAs (addend is a register produced by an FMA/phi-mov), and loads.
      let mut first_fma: Option<&Instruction<'_>> = None;
      let mut fma_ops = 0usize;
      let mut accum_fmas = 0usize;
      let mut load_elems_32b = 0usize;
      let mut has_async_load = false;

      for inst in &loop_insts {
        if let Some(weight) = is_reg_reg_fp_fma(inst) {
          if first_fma.is_none() {
            first_fma = Some(inst);
          }
          fma_ops += weight;
          let addend = inst.operands.get(3).map(|o| o.regs()).unwrap_or_default();
          if addend.iter().any(|a| fma_defs.contains(a)) {
            accum_fmas += weight;
          }
        } else if inst.opcode == "ld" && matches!(inst.state_space, StateSpace::Global | StateSpace::Shared) {
          load_elems_32b += (inst.transfer_bits().div_ceil(32)) as usize;
        } else if inst.is_tma_gmem_to_smem() || inst.is_cp_async() {
          has_async_load = true;
        }
      }

      // Require actual accumulation (`accum_fmas >= 1`) even for high_intensity so Horner polynomials
      // (`fma %f2, %f1, %x, 0f...` with constant addends -> accum_fmas == 0) never false-trigger.
      let high_intensity =
        accum_fmas >= 1 && !(has_async_load && load_elems_32b == 0) && fma_ops > load_elems_32b * 2;
      if (fma_ops >= 16 && accum_fmas >= 2) || (fma_ops >= 8 && (accum_fmas >= 4 || high_intensity)) {
        let first = first_fma.unwrap();
        return vec![Finding {
          rule_id: self.id().into(),
          severity: Severity::Reject,
          kernel: kernel.name.to_string(),
          line: first.line,
          loop_depth: first.loop_depth,
          instruction: first.format_short(),
          count: fma_ops,
          why_slow: format!(
            "Inner loop executes {} floating-point FMA lanes ({} accumulating) with zero Tensor Core instructions, forfeiting 8x-32x matrix throughput.",
            fma_ops, accum_fmas
          ),
          mgpu_fix: "Lower contractions via plgpu.wgmma (Hopper), plgpu.tcgen05_mma (Blackwell DC), plgpu.mma (Ampere/Ada/RTX 50), or tiled jnp.dot.".into(),
        }];
      }
    }
    Vec::new()
  }
}

pub struct WgmmaSyncHazardRule;

impl Rule for WgmmaSyncHazardRule {
  fn id(&self) -> &str {
    "wgmma-sync-hazard"
  }
  fn summary(&self) -> &str {
    "Detects missing/unordered wgmma fence/commit/wait or back-to-back over-fenced wgmma.fence per MMA"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }
  fn min_sm(&self) -> u32 {
    90
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    if !kernel.caps.has_wgmma {
      return Vec::new();
    }

    let mut mma_idxs: Vec<usize> = Vec::new();
    let mut fence_idxs: Vec<usize> = Vec::new();
    let mut commit_idxs: Vec<usize> = Vec::new();
    let mut wait_idxs: Vec<usize> = Vec::new();
    for (idx, inst) in kernel.instructions.iter().enumerate() {
      if inst.opcode != "wgmma" {
        continue;
      }
      if inst.has_mod("mma_async") {
        mma_idxs.push(idx);
      } else if inst.has_mod("fence") {
        fence_idxs.push(idx);
      } else if inst.has_mod("commit_group") {
        commit_idxs.push(idx);
      } else if inst.has_mod("wait_group") {
        wait_idxs.push(idx);
      }
    }

    let mut out = Vec::new();
    let first_mma = &kernel.instructions[mma_idxs[0]];
    let first_fence_idx = fence_idxs.first().copied();
    let last_commit_idx = commit_idxs.last().copied();
    let last_wait_idx = wait_idxs.last().copied();
    let last_mma_idx = *mma_idxs.last().unwrap();

    let ordering_broken = first_fence_idx.is_none_or(|f| f > mma_idxs[0])
      || last_commit_idx.is_none_or(|c| c < last_mma_idx)
      || last_wait_idx.is_none_or(|w| w < last_commit_idx.unwrap_or(usize::MAX));

    if ordering_broken {
      out.push(Finding {
        rule_id: self.id().into(),
        severity: Severity::Reject,
        kernel: kernel.name.to_string(),
        line: first_mma.line,
        loop_depth: first_mma.loop_depth,
        instruction: first_mma.format_short(),
        count: mma_idxs.len(),
        why_slow: format!(
          "wgmma.mma_async emitted with invalid/missing ordering ({} fence, {} commit_group, {} wait_group); every wgmma group requires a preceding fence and trailing commit_group + wait_group.",
          fence_idxs.len(), commit_idxs.len(), wait_idxs.len()
        ),
        mgpu_fix: "Bracket plgpu.wgmma with wgmma.fence before the async group and plgpu.wgmma_wait after commit_group.".into(),
      });
      return out;
    }

    for lp in &kernel.loops {
      let mut lp_mmas = 0usize;
      let mut lp_fences = 0usize;
      let mut first_fence: Option<&Instruction<'_>> = None;
      for &bid in &lp.body {
        if kernel.blocks[bid].loop_depth != lp.depth {
          continue;
        }
        for inst in &kernel.instructions[kernel.blocks[bid].inst_range.clone()] {
          if inst.opcode == "wgmma" && inst.has_mod("mma_async") {
            lp_mmas += 1;
          } else if inst.opcode == "wgmma" && inst.has_mod("fence") {
            lp_fences += 1;
            if first_fence.is_none() {
              first_fence = Some(inst);
            }
          }
        }
      }
      if lp_mmas >= 3 && lp_fences >= lp_mmas {
        if let Some(f) = first_fence {
          out.push(Finding {
            rule_id: self.id().into(),
            severity: Severity::Warn,
            kernel: kernel.name.to_string(),
            line: f.line,
            loop_depth: f.loop_depth,
            instruction: f.format_short(),
            count: lp_fences,
            why_slow: format!(
              "Inner loop issues {} wgmma.fence instructions for {} wgmma.mma_async ops; fencing every single MMA blocks back-to-back GMMA group pipelining.",
              lp_fences, lp_mmas
            ),
            mgpu_fix: "Batch multiple K-slice plgpu.wgmma ops into a single commit group before waiting, using a single fence before register-operand updates.".into(),
          });
          break;
        }
      }
    }
    out
  }
}

pub struct Tcgen05SyncHazardRule;

impl Rule for Tcgen05SyncHazardRule {
  fn id(&self) -> &str {
    "tcgen05-sync-hazard"
  }
  fn summary(&self) -> &str {
    "Detects Blackwell/Rubin tcgen05/tcgen06 MMA kernels missing commit/mbarrier or wait::ld synchronization"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }
  fn min_sm(&self) -> u32 {
    100
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    if !kernel.caps.has_tcgen05 {
      return Vec::new();
    }
    let mmas: Vec<&Instruction<'_>> = kernel
      .instructions
      .iter()
      .filter(|i| matches!(i.opcode, "tcgen05" | "tcgen06") && i.has_mod("mma"))
      .collect();
    let commits: Vec<&Instruction<'_>> = kernel
      .instructions
      .iter()
      .filter(|i| matches!(i.opcode, "tcgen05" | "tcgen06") && i.has_mod("commit"))
      .collect();
    let wait_bars: HashSet<String> = kernel
      .instructions
      .iter()
      .filter(|i| i.opcode == "mbarrier" && (i.has_mod("try_wait") || i.has_mod("test_wait")))
      .filter_map(Instruction::barrier_operand_key)
      .collect();
    let has_any_wait = kernel
      .instructions
      .iter()
      .any(|i| i.opcode == "mbarrier" && (i.has_mod("try_wait") || i.has_mod("test_wait")));

    let commit_bar_awaited = !commits.is_empty()
      && has_any_wait
      && commits.iter().any(|c| match c.barrier_operand_key() {
        Some(b) => wait_bars.is_empty() || wait_bars.contains(&b),
        None => true,
      });

    if !commit_bar_awaited {
      let first = mmas[0];
      return vec![Finding {
        rule_id: self.id().into(),
        severity: Severity::Reject,
        kernel: kernel.name.to_string(),
        line: first.line,
        loop_depth: first.loop_depth,
        instruction: first.format_short(),
        count: mmas.len(),
        why_slow: format!(
          "Async tcgen05/tcgen06 MMA emitted without matching commit ({}) and mbarrier wait on the commit barrier; TMEM accumulator reads will race with in-flight UMMA execution.",
          commits.len()
        ),
        mgpu_fix: "Call plgpu.tcgen05_commit_arrive(bar) after plgpu.tcgen05_mma and plgpu.barrier_wait(bar) on the same barrier before reading TMEM.".into(),
      }];
    }

    // Check that TMEM loads (`tcgen05.ld` / `tcgen06.ld`) are followed by `tcgen05.wait::ld`.
    let tmem_lds: Vec<&Instruction<'_>> = kernel
      .instructions
      .iter()
      .filter(|i| matches!(i.opcode, "tcgen05" | "tcgen06") && i.has_mod("ld"))
      .collect();
    let has_wait_ld = kernel
      .instructions
      .iter()
      .any(|i| matches!(i.opcode, "tcgen05" | "tcgen06") && i.has_mod("wait"));
    if let Some(first_ld) = tmem_lds.first() {
      if !has_wait_ld {
        return vec![Finding {
          rule_id: self.id().into(),
          severity: Severity::Reject,
          kernel: kernel.name.to_string(),
          line: first_ld.line,
          loop_depth: first_ld.loop_depth,
          instruction: first_ld.format_short(),
          count: tmem_lds.len(),
          why_slow: "tcgen05.ld / tcgen06.ld emitted without tcgen05.wait::ld; reading destination registers before wait::ld is an async TMEM hazard.".into(),
          mgpu_fix: "Call plgpu.wait_load_tmem() after plgpu.async_load_tmem() before consuming TMEM register fragments.".into(),
        }];
      }
    }
    Vec::new()
  }
}

pub struct LegacyMmaOnHopperPlusRule;

impl Rule for LegacyMmaOnHopperPlusRule {
  fn id(&self) -> &str {
    "legacy-mma-on-hopper-plus"
  }
  fn summary(&self) -> &str {
    "Opt-in (strict): flags warp-level mma.sync on Hopper/Blackwell-DC/Rubin where wgmma/tcgen05 is faster"
  }
  fn default_severity(&self) -> Severity {
    Severity::Warn
  }
  fn tier(&self) -> RuleTier {
    RuleTier::Strict
  }
  fn min_sm(&self) -> u32 {
    90
  }

  fn check(&self, kernel: &KernelIr<'_>, ctx: &ArchContext) -> Vec<Finding> {
    let expected = match ctx.arch.gen() {
      GpuGen::Hopper if ctx.arch.has_wgmma() => "wgmma.mma_async (plgpu.wgmma)",
      GpuGen::BlackwellDc | GpuGen::Rubin if ctx.arch.has_tcgen05() => "tcgen05.mma (plgpu.tcgen05_mma)",
      _ => return Vec::new(),
    };
    if !kernel.caps.has_mma || kernel.caps.has_wgmma || kernel.caps.has_tcgen05 {
      return Vec::new();
    }
    // Neither wgmma nor tcgen05 supports FP64, so exclude mma.sync...f64.
    let mmas: Vec<&Instruction<'_>> = kernel
      .instructions
      .iter()
      .filter(|i| i.opcode == "mma" && !i.has_exact_mod("f64"))
      .collect();
    if let Some(first) = mmas.first() {
      return vec![Finding {
        rule_id: self.id().into(),
        severity: Severity::Warn,
        kernel: kernel.name.to_string(),
        line: first.line,
        loop_depth: first.loop_depth,
        instruction: first.format_short(),
        count: mmas.len(),
        why_slow: format!(
          "Kernel targeting {} ({}) uses Ampere-era synchronous warp mma.sync instead of async {}, leaving significant Tensor Core throughput and register bandwidth on the table.",
          ctx.arch.label(),
          ctx.arch.gen().as_str(),
          expected
        ),
        mgpu_fix: format!("Switch the contraction to {} with swizzled SMEM/TMEM operands.", expected),
      }];
    }
    Vec::new()
  }
}
