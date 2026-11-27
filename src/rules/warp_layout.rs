use crate::ir::KernelIr;
use crate::rules::{ArchContext, Finding, Rule, Severity};
use crate::warp_sim::analyze_warp_smem;

/// 32-lane warp address evaluator checking exact SMEM bank conflicts and vector/matrix alignment.
pub struct SmemBankConflictSimRule;

impl Rule for SmemBankConflictSimRule {
  fn id(&self) -> &str {
    "smem-bank-conflict-sim"
  }
  fn summary(&self) -> &str {
    "Simulates 32-lane SMEM addresses to reject misaligned ldmatrix/stmatrix/vector ops and flag >=4-way bank conflicts"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }
  fn is_memory_or_pipeline(&self) -> bool {
    true
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    let report0 = analyze_warp_smem(kernel, 0);
    let f0 = findings_for_report(self.id(), kernel, &report0);
    if !f0.is_empty() {
      return f0;
    }
    let cta_threads = kernel.directives.threads_per_cta().unwrap_or(0);
    // In warp-specialized kernels (warp 0 = TMA producer, warps >= 4 = MMA consumers), probe consumer warp 4
    // even if warp 0 touched prologue/metadata SMEM, and probe warp 1 for 128-thread producer/consumer CTAs.
    if cta_threads >= 160 {
      let report4 = analyze_warp_smem(kernel, 4);
      let f4 = findings_for_report(self.id(), kernel, &report4);
      if !f4.is_empty() {
        return f4;
      }
    }
    if report0.simulated_smem_ops == 0 && cta_threads >= 64 {
      let report1 = analyze_warp_smem(kernel, 1);
      return findings_for_report(self.id(), kernel, &report1);
    }
    Vec::new()
  }
}

fn findings_for_report(rule_id: &str, kernel: &KernelIr<'_>, report: &crate::warp_sim::WarpAnalysis) -> Vec<Finding> {
  if report.simulated_smem_ops == 0 {
    return Vec::new();
  }

  // 1. Misaligned matrix or vector SMEM access (always Reject).
  if let Some(bad) = report.accesses.iter().find(|a| a.misaligned_lanes > 0) {
    let align = if bad.is_matrix { 16 } else { bad.bytes_per_lane.min(16) };
    let inst_str = kernel.instructions[bad.inst_idx].format_short();
    return vec![Finding {
      rule_id: rule_id.into(),
      severity: Severity::Reject,
      kernel: kernel.name.to_string(),
      line: bad.line,
      loop_depth: bad.loop_depth,
      instruction: inst_str,
      count: report.misaligned_ops,
      why_slow: format!(
        "32-lane warp simulation found {}/{} active lanes misaligned for {}-byte alignment on {}; misaligned shared-memory accesses trap or fault at runtime.",
        bad.misaligned_lanes, bad.active_lanes, align, bad.opcode
      ),
      mgpu_fix: format!(
        "Ensure SMEM base and per-lane offsets are multiples of {} bytes (e.g. 16-byte aligned row pointers for ldmatrix/stmatrix and v4 loads).",
        align
      ),
    }];
  }

  // 2. Severe (>=8-way) in-loop SMEM bank conflicts -> Reject; moderate (4..7-way) -> Warn.
  let severe: Vec<_> =
    report.accesses.iter().filter(|a| a.loop_depth >= 1 && a.bank_ways >= 8).collect();
  if let Some(worst) = severe.iter().max_by_key(|a| a.bank_ways) {
    return vec![Finding {
      rule_id: rule_id.into(),
      severity: Severity::Reject,
      kernel: kernel.name.to_string(),
      line: worst.line,
      loop_depth: worst.loop_depth,
      instruction: kernel.instructions[worst.inst_idx].format_short(),
      count: severe.len(),
      why_slow: format!(
        "32-lane warp simulation measured a {}-way SMEM bank conflict inside a loop on {}, serializing shared-memory throughput by {}x.",
        worst.bank_ways, worst.opcode, worst.bank_ways
      ),
      mgpu_fix: "Apply plgpu.SwizzleTransform(128/64/32) or pad/permute SMEM tile columns so the 32 lanes spread across distinct 32-bit banks.".into(),
    }];
  }

  let moderate: Vec<_> =
    report.accesses.iter().filter(|a| a.loop_depth >= 1 && a.bank_ways >= 4).collect();
  if let Some(worst) = moderate.iter().max_by_key(|a| a.bank_ways) {
    return vec![Finding {
      rule_id: rule_id.into(),
      severity: Severity::Warn,
      kernel: kernel.name.to_string(),
      line: worst.line,
      loop_depth: worst.loop_depth,
      instruction: kernel.instructions[worst.inst_idx].format_short(),
      count: moderate.len(),
      why_slow: format!(
        "32-lane warp simulation measured a {}-way SMEM bank conflict inside a loop on {}, reducing shared-memory bandwidth by {}x.",
        worst.bank_ways, worst.opcode, worst.bank_ways
      ),
      mgpu_fix: "Adjust SMEM swizzle/padding or column permutation so adjacent warp lanes map to distinct 32-bit banks.".into(),
    }];
  }

  Vec::new()
}
