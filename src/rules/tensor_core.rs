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
    };

    let in_loop: Vec<&Instruction<'_>> =
      kernel.instructions.iter().filter(|i| i.loop_depth >= 1 && is_narrow_smem_ld(i)).collect();
    let bulk: Vec<&Instruction<'_>> = if in_loop.is_empty() {
      kernel.instructions.iter().filter(is_narrow_smem_ld).collect()
    } else {
      Vec::new()
    };

    let uses_fast_feed = kernel.caps.has_ldmatrix || kernel.caps.has_wgmma || kernel.caps.has_tcgen05;
    let loop_threshold = if uses_fast_feed { 4 } else { 2 };

    let hits = if in_loop.len() >= loop_threshold {
      in_loop
    } else if bulk.len() >= 4 {
      bulk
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
    "Rejects non-butterfly shfl.sync.idx or dense prmt.b32 floods inside loops (silent layout relayout)"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    let shfl_idx: Vec<&Instruction<'_>> = kernel
      .instructions
      .iter()
      .filter(|i| i.loop_depth >= 1 && i.opcode == "shfl" && i.has_exact_mod("idx"))
      .collect();

    let non_bcast_shfl: Vec<&Instruction<'_>> = shfl_idx
      .iter()
      .copied()
      .filter(|i| i.operands.get(2).and_then(|o| o.as_i64()) != Some(0))
      .collect();

    let prmts: Vec<&Instruction<'_>> = kernel
      .instructions
      .iter()
      .filter(|i| i.loop_depth >= 1 && i.opcode == "prmt")
      .collect();

    let mut out = Vec::new();
    if non_bcast_shfl.len() >= 2
      || (!non_bcast_shfl.is_empty() && kernel.caps.has_any_tensor_core())
      || shfl_idx.len() >= 4
    {
      let hits = if !non_bcast_shfl.is_empty() { &non_bcast_shfl } else { &shfl_idx };
      let first = hits[0];
      out.push(Finding {
        rule_id: self.id().into(),
        severity: Severity::Reject,
        kernel: kernel.name.to_string(),
        line: first.line,
        loop_depth: first.loop_depth,
        instruction: first.format_short(),
        count: hits.len(),
        why_slow: "In-loop shfl.sync.idx cross-lane permutations indicate an implicit register-layout conversion between producer and consumer, stalling the inner loop on warp shuffle bandwidth.".into(),
        mgpu_fix: "Align fragment layouts explicitly (e.g. plgpu.Layout.WGMMA / WGMMA_ROW) or pass through swizzled SMEM; inspect MOSAIC_GPU_DUMP_CONSTRAINT_SYSTEM=1.".into(),
      });
    } else if prmts.len() >= 4 {
      let first = prmts[0];
      out.push(Finding {
        rule_id: self.id().into(),
        severity: Severity::Reject,
        kernel: kernel.name.to_string(),
        line: first.line,
        loop_depth: first.loop_depth,
        instruction: first.format_short(),
        count: prmts.len(),
        why_slow: format!(
          "{} prmt byte-permute instructions inside a loop signal expensive register packing/unpacking or incompatible sub-word layouts.",
          prmts.len()
        ),
        mgpu_fix: "Keep packed fp16/bf16/fp8 layouts aligned to native MMA operand layouts and avoid elementwise bit-repacking inside the K-loop.".into(),
      });
    }
    out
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

    for lp in &kernel.loops {
      let mut fmas: Vec<&Instruction<'_>> = Vec::new();
      let mut accum_fmas = 0usize;
      let mut load_elements = 0usize;

      for &bid in &lp.body {
        if kernel.blocks[bid].loop_depth != lp.depth {
          continue;
        }
        for inst in &kernel.instructions[kernel.blocks[bid].inst_range.clone()] {
          if inst.opcode == "fma"
            && matches!(
              inst.dtype,
              Some(
                DataType::F32
                  | DataType::F32x2
                  | DataType::F16
                  | DataType::F16x2
                  | DataType::Bf16
                  | DataType::Bf16x2
              )
            )
          {
            let mul_a_is_reg = inst.operands.get(1).is_some_and(|o| !o.regs().is_empty());
            let mul_b_is_reg = inst.operands.get(2).is_some_and(|o| !o.regs().is_empty());
            if !(mul_a_is_reg && mul_b_is_reg) {
              continue;
            }
            let dst = inst.operands.first().map(|o| o.regs()).unwrap_or_default();
            let addend = inst.operands.get(3).map(|o| o.regs()).unwrap_or_default();
            if !dst.is_empty() && dst.iter().any(|d| addend.contains(d)) {
              accum_fmas += 1;
            }
            fmas.push(inst);
          } else if inst.opcode == "ld" && matches!(inst.state_space, StateSpace::Global | StateSpace::Shared) {
            load_elements += usize::from(inst.vec_width.max(1));
          }
        }
      }

      if (fmas.len() >= 16 && accum_fmas >= 2)
        || (fmas.len() >= 8 && (accum_fmas >= 4 || fmas.len() > load_elements * 2))
      {
        let first = fmas[0];
        return vec![Finding {
          rule_id: self.id().into(),
          severity: Severity::Reject,
          kernel: kernel.name.to_string(),
          line: first.line,
          loop_depth: first.loop_depth,
          instruction: first.format_short(),
          count: fmas.len(),
          why_slow: format!(
            "Inner loop executes {} floating-point FMAs ({} self-accumulating) with zero Tensor Core instructions, forfeiting 8x-32x matrix throughput.",
            fmas.len(), accum_fmas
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
    "Detects missing wgmma fence/commit/wait or back-to-back over-fenced wgmma.fence per MMA"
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

    let mmas: Vec<&Instruction<'_>> =
      kernel.instructions.iter().filter(|i| i.opcode == "wgmma" && i.has_mod("mma_async")).collect();
    let fences: Vec<&Instruction<'_>> =
      kernel.instructions.iter().filter(|i| i.opcode == "wgmma" && i.has_mod("fence")).collect();
    let commits: Vec<&Instruction<'_>> =
      kernel.instructions.iter().filter(|i| i.opcode == "wgmma" && i.has_mod("commit_group")).collect();
    let waits: Vec<&Instruction<'_>> =
      kernel.instructions.iter().filter(|i| i.opcode == "wgmma" && i.has_mod("wait_group")).collect();

    let mut out = Vec::new();
    let first_mma = mmas[0];
    if fences.is_empty() || commits.is_empty() || waits.is_empty() {
      out.push(Finding {
        rule_id: self.id().into(),
        severity: Severity::Reject,
        kernel: kernel.name.to_string(),
        line: first_mma.line,
        loop_depth: first_mma.loop_depth,
        instruction: first_mma.format_short(),
        count: mmas.len(),
        why_slow: format!(
          "wgmma.mma_async emitted with {} fence(s), {} commit_group(s), and {} wait_group(s); missing fence/commit/wait causes async ordering hazards or unawaited accumulator reads.",
          fences.len(), commits.len(), waits.len()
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
    "Detects Blackwell/Rubin tcgen05/tcgen06 MMA kernels missing commit/mbarrier synchronization"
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
    let has_commit = kernel
      .instructions
      .iter()
      .any(|i| matches!(i.opcode, "tcgen05" | "tcgen06") && i.has_mod("commit"));
    let has_mbarrier_wait = kernel
      .instructions
      .iter()
      .any(|i| i.opcode == "mbarrier" && (i.has_mod("try_wait") || i.has_mod("test_wait")));

    if !has_commit || !has_mbarrier_wait {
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
          "Async tcgen05/tcgen06 MMA emitted without matching commit ({}) or mbarrier wait ({}); TMEM accumulator reads will race with in-flight UMMA execution.",
          has_commit, has_mbarrier_wait
        ),
        mgpu_fix: "Call plgpu.tcgen05_commit_arrive(bar) after plgpu.tcgen05_mma and plgpu.barrier_wait(bar) before reading TMEM.".into(),
      }];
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
    // Consumer Blackwell (sm_120/sm_121) lacks wgmma and tcgen05, so mma.sync IS the native Tensor Core op there!
    let expected = match ctx.arch.gen() {
      GpuGen::Hopper if ctx.arch.has_wgmma() => "wgmma.mma_async (plgpu.wgmma)",
      GpuGen::BlackwellDc | GpuGen::Rubin if ctx.arch.has_tcgen05() => "tcgen05.mma (plgpu.tcgen05_mma)",
      _ => return Vec::new(),
    };
    if !kernel.caps.has_mma || kernel.caps.has_wgmma || kernel.caps.has_tcgen05 {
      return Vec::new();
    }
    let mmas: Vec<&Instruction<'_>> =
      kernel.instructions.iter().filter(|i| i.opcode == "mma").collect();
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
