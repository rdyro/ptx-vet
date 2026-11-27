use crate::ir::{DataType, Instruction, KernelIr};
use crate::rules::pipeline::is_in_outer_loop_only;
use crate::rules::{ArchContext, Finding, Rule, RuleTier, Severity};

pub struct AccidentalFp64Rule;

impl Rule for AccidentalFp64Rule {
  fn id(&self) -> &str {
    "accidental-fp64"
  }
  fn summary(&self) -> &str {
    "Rejects any .f64 arithmetic, comparison, or conversion instruction (disabled under --profile scientific)"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }
  fn tier(&self) -> RuleTier {
    RuleTier::Ml
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    let fp64_ops: Vec<&Instruction<'_>> = kernel
      .instructions
      .iter()
      .filter(|i| {
        !matches!(i.opcode, "mov" | "ld" | "st")
          && (i.dtype == Some(DataType::F64) || i.has_exact_mod("f64"))
      })
      .collect();

    if let Some(&fallback) = fp64_ops.first() {
      let only_prologue_cvt = fp64_ops.iter().all(|i| i.opcode == "cvt" && i.loop_depth == 0);
      let first = if only_prologue_cvt {
        fallback
      } else {
        fp64_ops.iter().copied().find(|i| !(i.opcode == "cvt" && i.loop_depth == 0)).unwrap_or(fallback)
      };
      return vec![Finding {
        rule_id: self.id().into(),
        severity: if only_prologue_cvt { Severity::Warn } else { Severity::Reject },
        kernel: kernel.name.to_string(),
        line: first.line,
        loop_depth: first.loop_depth,
        instruction: first.format_short(),
        count: fp64_ops.len(),
        why_slow: "FP64 instructions run at 1/64th throughput on consumer GPUs (Ada/Blackwell GeForce) and cut datacenter throughput and register capacity by 2x-32x.".into(),
        mgpu_fix: "Disable jax_enable_x64 or cast Python float literals and constants explicitly to jnp.float32 / jnp.bfloat16 (or pass --profile scientific if FP64 is intentional).".into(),
      }];
    }
    Vec::new()
  }
}

pub struct IntDivRemInLoopRule;

impl Rule for IntDivRemInLoopRule {
  fn id(&self) -> &str {
    "int-divrem-in-loop"
  }
  fn summary(&self) -> &str {
    "Rejects integer div/rem inside loops (~20-40 SASS instructions per op)"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    let bad: Vec<&Instruction<'_>> = kernel
      .instructions
      .iter()
      .filter(|i| {
        i.loop_depth >= 1
          && matches!(i.opcode, "div" | "rem")
          && i.dtype.is_some_and(DataType::is_int)
      })
      .collect();

    if let Some(&fallback) = bad.first() {
      let all_outer = bad.iter().all(|i| is_in_outer_loop_only(kernel, i));
      let first = if all_outer {
        fallback
      } else {
        bad.iter().copied().find(|i| !is_in_outer_loop_only(kernel, i)).unwrap_or(fallback)
      };
      return vec![Finding {
        rule_id: self.id().into(),
        severity: if all_outer { Severity::Warn } else { Severity::Reject },
        kernel: kernel.name.to_string(),
        line: first.line,
        loop_depth: first.loop_depth,
        instruction: first.format_short(),
        count: bad.len(),
        why_slow: "GPUs have no native integer division hardware; ptxas expands each div/rem into ~20-40 SASS instructions (reciprocal + Newton-Raphson + fixup), destroying inner-loop IPC.".into(),
        mgpu_fix: "Use power-of-2 tile sizes and strides so LLVM lowers / and % to bit shifts/masks, or precompute loop-invariant stride increments outside the loop.".into(),
      }];
    }
    Vec::new()
  }
}

pub struct UnapproxFp32InLoopRule;

impl Rule for UnapproxFp32InLoopRule {
  fn id(&self) -> &str {
    "unapprox-fp32-in-loop"
  }
  fn summary(&self) -> &str {
    "Flags exact IEEE div.rn.f32 / sqrt.rn.f32 or non-.ftz transcendentals in hot loops (disabled under --profile scientific)"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }
  fn tier(&self) -> RuleTier {
    RuleTier::Ml
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    let exact: Vec<&Instruction<'_>> = kernel
      .instructions
      .iter()
      .filter(|i| {
        i.loop_depth >= 1
          && i.dtype == Some(DataType::F32)
          && matches!(i.opcode, "div" | "sqrt" | "rcp")
          && !i.has_exact_mod("approx")
          && !(i.opcode == "div" && i.has_exact_mod("full"))
      })
      .collect();

    if let Some(&fallback) = exact.first() {
      let all_outer = exact.iter().all(|i| is_in_outer_loop_only(kernel, i));
      let first = if all_outer {
        fallback
      } else {
        exact.iter().copied().find(|i| !is_in_outer_loop_only(kernel, i)).unwrap_or(fallback)
      };
      return vec![Finding {
        rule_id: self.id().into(),
        severity: if all_outer { Severity::Warn } else { Severity::Reject },
        kernel: kernel.name.to_string(),
        line: first.line,
        loop_depth: first.loop_depth,
        instruction: first.format_short(),
        count: exact.len(),
        why_slow: "Exact IEEE div/sqrt/rcp.f32 expands into slow multi-cycle Newton-Raphson sequences (~15-25 cycles) instead of single-issue SFU .approx.ftz instructions.".into(),
        mgpu_fix: "Pass compiler_params=plgpu.CompilerParams(approx_math=True) or use fast reciprocal/rsqrt/exp2 formulations (or pass --profile scientific if IEEE-754 exact rounding is required).".into(),
      }];
    }

    let no_ftz: Vec<&Instruction<'_>> = kernel
      .instructions
      .iter()
      .filter(|i| {
        i.loop_depth >= 1
          && i.dtype == Some(DataType::F32)
          && matches!(i.opcode, "div" | "sqrt" | "ex2" | "lg2" | "sin" | "cos" | "rcp" | "rsqrt")
          && !i.has_exact_mod("ftz")
      })
      .collect();

    if let Some(first) = no_ftz.first() {
      return vec![Finding {
        rule_id: self.id().into(),
        severity: Severity::Warn,
        kernel: kernel.name.to_string(),
        line: first.line,
        loop_depth: first.loop_depth,
        instruction: first.format_short(),
        count: no_ftz.len(),
        why_slow: "SFU transcendental in loop omits .ftz (flush-to-zero), adding subnormal-handling overhead on the fast path.".into(),
        mgpu_fix: "Enable approx_math=True in plgpu.CompilerParams so NVPTX emits .approx.ftz.f32 instructions.".into(),
      }];
    }
    Vec::new()
  }
}
