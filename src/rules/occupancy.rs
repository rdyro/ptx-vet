use crate::ir::KernelIr;
use crate::rules::{ArchContext, Finding, Rule, RuleTier, Severity};

pub struct RegisterPressureCliffRule;

impl Rule for RegisterPressureCliffRule {
  fn id(&self) -> &str {
    "register-pressure-cliff"
  }
  fn summary(&self) -> &str {
    "Flags extreme peak live register pressure or maxnreg settings that hit SM occupancy cliffs"
  }
  fn default_severity(&self) -> Severity {
    Severity::Warn
  }
  fn is_memory_or_pipeline(&self) -> bool {
    true
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    if !kernel.is_entry {
      return Vec::new();
    }
    if let Some(maxnreg) = kernel.directives.maxnreg {
      if maxnreg > 255 {
        return vec![Finding {
          rule_id: self.id().into(),
          severity: Severity::Reject,
          kernel: kernel.name.to_string(),
          line: kernel.line,
          loop_depth: 0,
          instruction: format!(".maxnreg {}", maxnreg),
          count: 1,
          why_slow: format!(
            ".maxnreg {} exceeds the 255 physical registers/thread hardware limit on NVIDIA SM architectures, forcing spills.",
            maxnreg
          ),
          mgpu_fix: "Reduce tile accumulator dimensions or register-resident state to stay <= 255 registers/thread (or <= 128 for 2-CTA occupancy).".into(),
        }];
      }
    }

    // Initial launch allocation `threads * maxnreg` (and `* minnctapersm` when specified) must fit
    // in the 65,536-register SM file even if `setmaxnreg` runs later inside the kernel.
    if let (Some(threads), Some(maxnreg)) = (kernel.directives.threads_per_cta(), kernel.directives.maxnreg) {
      let cta_regs = u64::from(threads).saturating_mul(u64::from(maxnreg));
      if cta_regs > 65_536 {
        return vec![Finding {
          rule_id: self.id().into(),
          severity: Severity::Reject,
          kernel: kernel.name.to_string(),
          line: kernel.line,
          loop_depth: 0,
          instruction: format!(".maxnreg {} with {} threads/CTA", maxnreg, threads),
          count: 1,
          why_slow: format!(
            "{} threads x {} regs = {} registers/CTA exceeds the 65,536-register SM file at launch.",
            threads, maxnreg, cta_regs
          ),
          mgpu_fix: "Lower .maxnreg or CTA thread count so initial launch registers/CTA <= 65,536 (before setmaxnreg redistribution).".into(),
        }];
      }
      if let Some(min_ctas) = kernel.directives.minnctapersm {
        let sm_regs = cta_regs.saturating_mul(u64::from(min_ctas));
        if sm_regs > 65_536 {
          return vec![Finding {
            rule_id: self.id().into(),
            severity: Severity::Reject,
            kernel: kernel.name.to_string(),
            line: kernel.line,
            loop_depth: 0,
            instruction: format!(".maxnreg {} .minnctapersm {} ({} threads/CTA)", maxnreg, min_ctas, threads),
            count: 1,
            why_slow: format!(
              "{} threads x {} regs x {} CTAs/SM = {} registers exceeds the 65,536-register SM file, forcing spills or launch failure.",
              threads, maxnreg, min_ctas, sm_regs
            ),
            mgpu_fix: "Lower .maxnreg, .minnctapersm, or CTA thread count so threads * maxnreg * minnctapersm <= 65,536.".into(),
          }];
        }
      }
    }

    // Validate `setmaxnreg.inc` / `setmaxnreg.dec` immediate limits (PTX ISA: multiple of 8 in 24..=256).
    for inst in &kernel.instructions {
      if inst.opcode == "setmaxnreg" && (inst.has_mod("inc") || inst.has_mod("dec")) {
        if let Some(n) = inst.operands.first().and_then(|o| o.as_i64()) {
          if !(24..=256).contains(&n) || n % 8 != 0 {
            return vec![Finding {
              rule_id: self.id().into(),
              severity: Severity::Reject,
              kernel: kernel.name.to_string(),
              line: inst.line,
              loop_depth: inst.loop_depth,
              instruction: inst.format_short(),
              count: 1,
              why_slow: format!(
                "setmaxnreg {} violates PTX hardware bounds (must be a multiple of 8 in 24..=256).",
                n
              ),
              mgpu_fix: "Pass a valid multiple-of-8 register budget in 24..=256 to plgpu.set_max_registers.".into(),
            }];
          }
        }
      }
    }

    let live = kernel.max_live_32bit_regs;
    // Tensor Core / TMA / setmaxnreg kernels carry ~60-100 uniform descriptors, tensor maps, and loop strides
    // that ptxas absorbs into the 64-entry Uniform Register File (UR0..UR63); require >= 360 live
    // before hard-rejecting those, while non-TC/non-TMA kernels hard-reject at >= 256.
    let reject_live =
      if kernel.caps.has_any_tensor_core() || kernel.caps.has_tma || kernel.caps.has_setmaxnreg {
        360
      } else {
        256
      };
    if live >= reject_live {
      return vec![Finding {
        rule_id: self.id().into(),
        severity: Severity::Reject,
        kernel: kernel.name.to_string(),
        line: kernel.line,
        loop_depth: 0,
        instruction: format!(
          "peak_live_regs={} (virtual_32bit_regs={})",
          live,
          kernel.regs.virtual_32bit_slots()
        ),
        count: 1,
        why_slow: format!(
          "Peak simultaneous live register pressure ({} 32-bit regs) exceeds the 255 physical registers/thread SM ceiling (even after UR0..UR63 uniform allocation), virtually guaranteeing local-memory spills in ptxas.",
          live
        ),
        mgpu_fix: "Shrink per-thread register tile or accumulator shape, stage operands through SMEM/TMEM, or verify spill count with MOSAIC_GPU_DUMP_PTXAS=1.".into(),
      }];
    }
    if live >= 256 && !kernel.caps.has_setmaxnreg {
      return vec![Finding {
        rule_id: self.id().into(),
        severity: Severity::Warn,
        kernel: kernel.name.to_string(),
        line: kernel.line,
        loop_depth: 0,
        instruction: format!(
          "peak_live_regs={} (virtual_32bit_regs={})",
          live,
          kernel.regs.virtual_32bit_slots()
        ),
        count: 1,
        why_slow: format!(
          "Peak simultaneous live register pressure ({} 32-bit regs) is near the 255 physical registers/thread ceiling; ptxas may avoid spills via UR0..UR63 uniform regs or rematerialization, but headroom is tight.",
          live
        ),
        mgpu_fix: "Verify with MOSAIC_GPU_DUMP_PTXAS=1 and shrink register tiles if ptxas reports spills.".into(),
      }];
    }
    if let Some(threads) = kernel.directives.threads_per_cta() {
      let est_cta_regs = u64::from(threads).saturating_mul(u64::from(live));
      if kernel.directives.maxnreg.is_none() && est_cta_regs > 65_536 && !kernel.caps.has_setmaxnreg {
        return vec![Finding {
          rule_id: self.id().into(),
          severity: Severity::Warn,
          kernel: kernel.name.to_string(),
          line: kernel.line,
          loop_depth: 0,
          instruction: format!("{} threads/CTA x {} peak_live_regs = {} regs/CTA", threads, live, est_cta_regs),
          count: 1,
          why_slow: format!(
            "Estimated CTA register footprint ({} threads x {} live regs = {}) exceeds the 65,536-register SM file without setmaxnreg, risking ptxas spills.",
            threads, live, est_cta_regs
          ),
          mgpu_fix: "Use warp-specialized setmaxnreg redistribution, reduce tile accumulators, or shrink CTA thread count.".into(),
        }];
      }
    }
    if live >= 192 && !kernel.caps.has_setmaxnreg && !kernel.caps.has_any_tensor_core() {
      return vec![Finding {
        rule_id: self.id().into(),
        severity: Severity::Warn,
        kernel: kernel.name.to_string(),
        line: kernel.line,
        loop_depth: 0,
        instruction: format!(
          "peak_live_regs={} (virtual_32bit_regs={})",
          live,
          kernel.regs.virtual_32bit_slots()
        ),
        count: 1,
        why_slow: format!(
          "High simultaneous live register pressure ({} 32-bit regs) limits occupancy to 1 warpgroup/SM and leaves little headroom before ptxas spills at 255.",
          live
        ),
        mgpu_fix: "Reduce live register tile size or split fused elementwise/staging stages to keep peak live registers <= 128.".into(),
      }];
    }

    Vec::new()
  }
}

pub struct SmemOptinOverflowRule;

impl Rule for SmemOptinOverflowRule {
  fn id(&self) -> &str {
    "smem-optin-overflow"
  }
  fn summary(&self) -> &str {
    "Rejects CTA static + dynamic SMEM exceeding the target SM's opt-in per-block shared-memory limit"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }
  fn is_memory_or_pipeline(&self) -> bool {
    true
  }

  fn check(&self, kernel: &KernelIr<'_>, ctx: &ArchContext) -> Vec<Finding> {
    if !kernel.is_entry {
      return Vec::new();
    }
    let static_smem = kernel.shared_bytes.saturating_add(kernel.module_shared_bytes);
    let dyn_smem = ctx.effective_dyn_smem(kernel);
    let total = static_smem.saturating_add(dyn_smem);
    let max_optin = ctx.arch.max_optin_smem_bytes();
    if total > max_optin {
      return vec![Finding {
        rule_id: self.id().into(),
        severity: Severity::Reject,
        kernel: kernel.name.to_string(),
        line: kernel.line,
        loop_depth: 0,
        instruction: format!(
          "smem={}B (static={}B + dyn={}B) > {}B opt-in limit on {}",
          total,
          static_smem,
          dyn_smem,
          max_optin,
          ctx.arch.label()
        ),
        count: 1,
        why_slow: format!(
          "Total CTA shared memory ({}B static + {}B dynamic = {}B) exceeds the {}B MAX_SHARED_MEMORY_PER_BLOCK_OPTIN hardware ceiling on {} ({}B total SM SMEM minus {}B driver reservation), causing guaranteed kernel launch failure.",
          static_smem,
          dyn_smem,
          total,
          max_optin,
          ctx.arch.label(),
          ctx.arch.max_smem_bytes(),
          ctx.arch.smem_reserved_bytes()
        ),
        mgpu_fix: format!(
          "Shrink tile sizes, stage count, or shared scratch buffers so static + dynamic SMEM <= {}B on {}.",
          max_optin,
          ctx.arch.label()
        ),
      }];
    }
    Vec::new()
  }
}

pub struct MissingLaunchBoundsRule;

impl Rule for MissingLaunchBoundsRule {
  fn id(&self) -> &str {
    "missing-launch-bounds"
  }
  fn summary(&self) -> &str {
    "Warns when an .entry kernel omits .reqntid/.maxntid launch bounds directives"
  }
  fn default_severity(&self) -> Severity {
    Severity::Warn
  }
  fn is_memory_or_pipeline(&self) -> bool {
    true
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    if !kernel.is_entry || kernel.instructions.is_empty() {
      return Vec::new();
    }
    if kernel.directives.reqntid.is_none()
      && kernel.directives.maxntid.is_none()
      && kernel.directives.maxnreg.is_none()
    {
      return vec![Finding {
        rule_id: self.id().into(),
        severity: Severity::Warn,
        kernel: kernel.name.to_string(),
        line: kernel.line,
        loop_depth: 0,
        instruction: format!(".entry {}", kernel.name),
        count: 1,
        why_slow: "Missing .reqntid/.maxntid and .maxnreg forces ptxas to assume worst-case CTA thread counts, often causing suboptimal register allocation or conservative spilling.".into(),
        mgpu_fix: "Ensure kernel launch configuration specifies fixed block/warpgroup dimensions (plgpu.kernel / __launch_bounds__) so NVPTX emits .maxntid / .reqntid.".into(),
      }];
    }
    Vec::new()
  }
}

pub struct MissingWarpSpecializationRule;

impl Rule for MissingWarpSpecializationRule {
  fn id(&self) -> &str {
    "missing-warp-specialization"
  }
  fn summary(&self) -> &str {
    "Opt-in (strict): flags >=256-thread TMA+Tensor Core kernels on sm_90+ lacking setmaxnreg redistribution"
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
    if !ctx.arch.has_setmaxnreg()
      || !kernel.is_entry
      || !kernel.caps.has_tma_gmem_to_smem
      || !kernel.caps.has_any_tensor_core()
      || kernel.caps.has_setmaxnreg
    {
      return Vec::new();
    }
    let threads = kernel.directives.threads_per_cta().unwrap_or(0);
    // Low-register Blackwell tcgen05/TMEM kernels fit comfortably in the SM register file without setmaxnreg.
    if kernel.caps.has_tcgen05
      && u64::from(threads).saturating_mul(u64::from(kernel.max_live_32bit_regs)) <= 49_152
    {
      return Vec::new();
    }
    if threads >= 256 {
      return vec![Finding {
        rule_id: self.id().into(),
        severity: Severity::Warn,
        kernel: kernel.name.to_string(),
        line: kernel.line,
        loop_depth: 0,
        instruction: format!(".entry {} ({} threads/CTA, no setmaxnreg)", kernel.name, threads),
        count: 1,
        why_slow: format!(
          "Multi-warpgroup ({} threads) TMA + Tensor Core kernel on {} lacks setmaxnreg dynamic register reallocation, forcing producer warps to hold the same register quota as compute warpgroups.",
          threads,
          ctx.arch.label()
        ),
        mgpu_fix: "Use plgpu.emit_pipeline_warp_specialized / plgpu.set_max_registers to donate registers from TMA producer warps to compute warpgroups.".into(),
      }];
    }
    Vec::new()
  }
}
