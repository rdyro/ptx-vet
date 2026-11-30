pub mod compute;
pub mod correctness;
pub mod custom;
pub mod memory;
pub mod occupancy;
pub mod pipeline;
pub mod tensor_core;
pub mod warp_layout;

use crate::ir::{Arch, KernelIr};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Severity {
  Warn,
  Reject,
}

impl Severity {
  pub fn as_str(self) -> &'static str {
    match self {
      Self::Warn => "warn",
      Self::Reject => "reject",
    }
  }

  pub fn parse(s: &str) -> Option<Self> {
    match s.trim().to_ascii_lowercase().as_str() {
      "warn" | "warning" => Some(Self::Warn),
      "reject" | "error" | "deny" => Some(Self::Reject),
      _ => None,
    }
  }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuleTier {
  /// Universal perf bugs (spills, div/rem in loops, unpipelined waits, manual staging, hazards).
  Core,
  /// ML/Mosaic GPU defaults that may not apply to exact-IEEE scientific workloads (fp64, approx math, missed TC).
  Ml,
  /// Opt-in opinionated rules (strict TMA requirement, legacy mma.sync on Hopper+/Blackwell-DC, warp spec).
  Strict,
}

impl RuleTier {
  pub fn as_str(self) -> &'static str {
    match self {
      Self::Core => "core",
      Self::Ml => "ml",
      Self::Strict => "strict",
    }
  }

  pub fn parse(s: &str) -> Option<Self> {
    match s.trim().to_ascii_lowercase().as_str() {
      "core" | "always" => Some(Self::Core),
      "ml" | "default" => Some(Self::Ml),
      "strict" | "opt-in" => Some(Self::Strict),
      _ => None,
    }
  }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Profile {
  /// Core + ML rules (default for Mosaic GPU / Pallas DL kernels).
  #[default]
  Default,
  /// Core rules only (allows exact FP64, exact IEEE FP32 div/sqrt, and scalar FMA solvers).
  Scientific,
  /// Memory, pipeline, spill, and occupancy rules only (for pure bandwidth-bound kernels).
  Memory,
  /// All Core + ML + opt-in Strict rules.
  Strict,
}

impl Profile {
  pub fn parse(s: &str) -> Option<Self> {
    match s.trim().to_ascii_lowercase().as_str() {
      "default" | "ml" => Some(Self::Default),
      "scientific" | "sci" | "fp64" => Some(Self::Scientific),
      "memory" | "memory-only" | "bw" => Some(Self::Memory),
      "strict" | "all" => Some(Self::Strict),
      _ => None,
    }
  }

  pub fn includes(self, tier: RuleTier, is_memory_or_pipeline: bool) -> bool {
    match self {
      Self::Default => matches!(tier, RuleTier::Core | RuleTier::Ml),
      Self::Scientific => tier == RuleTier::Core,
      Self::Memory => tier == RuleTier::Core && is_memory_or_pipeline,
      Self::Strict => true,
    }
  }
}

#[derive(Debug, Clone, Copy)]
pub struct ArchContext {
  pub arch: Arch,
  pub ptx_version: Option<(u32, u32)>,
  pub dyn_smem_override: Option<u64>,
}

impl ArchContext {
  pub fn effective_dyn_smem(&self, kernel: &KernelIr<'_>) -> u64 {
    self.dyn_smem_override.or(kernel.dyn_smem_bytes).unwrap_or(0)
  }
}

#[derive(Debug, Clone)]
pub struct Finding {
  pub rule_id: String,
  pub severity: Severity,
  pub kernel: String,
  pub line: usize,
  pub loop_depth: u32,
  pub instruction: String,
  pub count: usize,
  pub why_slow: String,
  pub mgpu_fix: String,
}

impl Finding {
  pub fn at_inst(
    rule_id: &str,
    severity: Severity,
    kernel: &KernelIr<'_>,
    inst: &crate::ir::Instruction<'_>,
    count: usize,
    why_slow: impl Into<String>,
    mgpu_fix: impl Into<String>,
  ) -> Self {
    Self {
      rule_id: rule_id.into(),
      severity,
      kernel: kernel.name.to_string(),
      line: inst.line,
      loop_depth: inst.loop_depth,
      instruction: inst.format_short(),
      count,
      why_slow: why_slow.into(),
      mgpu_fix: mgpu_fix.into(),
    }
  }
}

pub trait Rule: Send + Sync {
  fn id(&self) -> &str;
  fn summary(&self) -> &str;
  fn default_severity(&self) -> Severity;
  fn tier(&self) -> RuleTier {
    RuleTier::Core
  }
  fn min_sm(&self) -> u32 {
    0
  }
  fn is_memory_or_pipeline(&self) -> bool {
    false
  }
  fn check(&self, kernel: &KernelIr<'_>, ctx: &ArchContext) -> Vec<Finding>;
}

pub fn default_rules() -> Vec<Box<dyn Rule>> {
  vec![
    Box::new(memory::LocalMemSpillRule),
    Box::new(tensor_core::ScalarSmemForMmaRule),
    Box::new(memory::NarrowSmemStoreRule),
    Box::new(memory::NarrowGmemInLoopRule),
    Box::new(memory::ManualGmemToSmemRule),
    Box::new(memory::CpAsyncL1PollutionRule),
    Box::new(memory::StreamingGmemL1PolicyRule),
    Box::new(pipeline::UnpipelinedAsyncWaitRule),
    Box::new(pipeline::UnpipelinedTmaLoopRule),
    Box::new(tensor_core::HotLoopLayoutRelayoutRule),
    Box::new(compute::AccidentalFp64Rule),
    Box::new(compute::IntDivRemInLoopRule),
    Box::new(tensor_core::F32FmaLoopMissedTcRule),
    Box::new(compute::UnapproxFp32InLoopRule),
    Box::new(compute::FtzNormRsqrtRule),
    Box::new(pipeline::ExcessiveBarSyncRule),
    Box::new(memory::SerializingAtomicsRule),
    Box::new(tensor_core::WgmmaSyncHazardRule),
    Box::new(tensor_core::Tcgen05SyncHazardRule),
    Box::new(tensor_core::TmaTcgenSingleThreadIssueRule),
    Box::new(tensor_core::LegacyMmaOnBlackwellDcRule),
    Box::new(memory::GenericAddrSpaceRule),
    Box::new(occupancy::RegisterPressureCliffRule),
    Box::new(occupancy::TmemAndRegPoolLifecycleRule),
    Box::new(occupancy::SmemOptinOverflowRule),
    Box::new(occupancy::MissingLaunchBoundsRule),
    // Static PTX correctness & 32-lane warp SMEM layout/bank-conflict rules:
    Box::new(correctness::PtxSyntaxInvalidRule),
    Box::new(correctness::RegDefUseSafetyRule),
    Box::new(correctness::Gmem256LegalityRule),
    Box::new(correctness::DivergentSyncHazardRule),
    Box::new(correctness::TmaStoreOrderingHazardRule),
    Box::new(correctness::SmemStaticOobRule),
    Box::new(correctness::SmemLoopBarrierHazardRule),
    Box::new(correctness::UnguardedGmemTailOobRule),
    Box::new(correctness::U32GmemOffsetOverflowRule),
    Box::new(correctness::NamedBarrierInvalidRule),
    Box::new(correctness::LoopPtrRegClobberRule),
    Box::new(crate::reg_alloc::ScopedRegCollisionRule),
    Box::new(crate::tc_layout::TcFragmentMismatchRule),
    Box::new(crate::stage_timeline::SmemStageRaceRule),
    Box::new(warp_layout::SmemBankConflictSimRule),
    // Opt-in Strict rules (enabled via `--profile strict` or `--enable <id>`):
    Box::new(tensor_core::LegacyMmaOnHopperPlusRule),
    Box::new(memory::MissingTmaOnHopperPlusRule),
    Box::new(occupancy::MissingWarpSpecializationRule),
  ]
}
