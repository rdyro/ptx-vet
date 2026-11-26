use crate::ir::KernelIr;
use crate::rules::{ArchContext, Finding, Rule, Severity};

pub struct RegisterPressureCliffRule;

impl Rule for RegisterPressureCliffRule {
  fn id(&self) -> &'static str {
    "register-pressure-cliff"
  }
  fn summary(&self) -> &'static str {
    "Flags extreme virtual register footprints or maxnreg settings that hit SM occupancy cliffs"
  }
  fn default_severity(&self) -> Severity {
    Severity::Warn
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    if !kernel.is_entry {
      return Vec::new();
    }
    if let Some(maxnreg) = kernel.directives.maxnreg {
      if maxnreg > 255 {
        return vec![Finding {
          rule_id: self.id(),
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

    // Hard check: CTA thread count * maxnreg vs 65,536 register file per SM (checked before Warn heuristics).
    if let (Some(threads), Some(maxnreg)) = (kernel.directives.threads_per_cta(), kernel.directives.maxnreg) {
      let cta_regs = u64::from(threads).saturating_mul(u64::from(maxnreg));
      if cta_regs > 65_536 && !kernel.caps.has_setmaxnreg {
        return vec![Finding {
          rule_id: self.id(),
          severity: Severity::Reject,
          kernel: kernel.name.to_string(),
          line: kernel.line,
          loop_depth: 0,
          instruction: format!(".maxnreg {} with {} threads/CTA", maxnreg, threads),
          count: 1,
          why_slow: format!(
            "{} threads x {} regs = {} registers/CTA exceeds the 65,536-register SM file without dynamic setmaxnreg reallocation.",
            threads, maxnreg, cta_regs
          ),
          mgpu_fix: "Use warp-specialized setmaxnreg.dec/inc (via Mosaic warp specialization) or lower thread count / maxnreg.".into(),
        }];
      }
    }

    // Warn on large virtual register declarations in non-TC kernels without dynamic setmaxnreg.
    let vslots = kernel.regs.virtual_32bit_slots();
    if vslots >= 384 && !kernel.caps.has_setmaxnreg && !kernel.caps.has_any_tensor_core() {
      return vec![Finding {
        rule_id: self.id(),
        severity: Severity::Warn,
        kernel: kernel.name.to_string(),
        line: kernel.line,
        loop_depth: 0,
        instruction: format!(
          ".reg total={} virtual 32-bit slots (b32={}, b64={}, b128={})",
          vslots, kernel.regs.b32, kernel.regs.b64, kernel.regs.b128
        ),
        count: 1,
        why_slow: format!(
          "High virtual register declaration ({} 32-bit slots) risks crossing the 128/255 physical register occupancy cliffs or triggering ptxas spills.",
          vslots
        ),
        mgpu_fix: "Check MOSAIC_GPU_DUMP_PTXAS=1 for physical register usage and spills; shrink per-thread register tile size or stage through SMEM.".into(),
      }];
    }

    Vec::new()
  }
}

pub struct MissingLaunchBoundsRule;

impl Rule for MissingLaunchBoundsRule {
  fn id(&self) -> &'static str {
    "missing-launch-bounds"
  }
  fn summary(&self) -> &'static str {
    "Warns when an .entry kernel omits .reqntid/.maxntid launch bounds directives"
  }
  fn default_severity(&self) -> Severity {
    Severity::Warn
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
        rule_id: self.id(),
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
