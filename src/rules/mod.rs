pub mod compute;
pub mod memory;
pub mod occupancy;
pub mod pipeline;
pub mod tensor_core;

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
}

#[derive(Debug, Clone, Copy)]
pub struct ArchContext {
  pub arch: Arch,
}

#[derive(Debug, Clone)]
pub struct Finding {
  pub rule_id: &'static str,
  pub severity: Severity,
  pub kernel: String,
  pub line: usize,
  pub loop_depth: u32,
  pub instruction: String,
  pub count: usize,
  pub why_slow: String,
  pub mgpu_fix: String,
}

pub trait Rule: Send + Sync {
  fn id(&self) -> &'static str;
  fn summary(&self) -> &'static str;
  fn default_severity(&self) -> Severity;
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
    Box::new(pipeline::UnpipelinedAsyncWaitRule),
    Box::new(pipeline::UnpipelinedTmaLoopRule),
    Box::new(tensor_core::HotLoopLayoutRelayoutRule),
    Box::new(compute::AccidentalFp64Rule),
    Box::new(compute::IntDivRemInLoopRule),
    Box::new(tensor_core::F32FmaLoopMissedTcRule),
    Box::new(compute::UnapproxFp32InLoopRule),
    Box::new(pipeline::ExcessiveBarSyncRule),
    Box::new(memory::SerializingAtomicsRule),
    Box::new(tensor_core::WgmmaSyncHazardRule),
    Box::new(memory::GenericAddrSpaceRule),
    Box::new(occupancy::RegisterPressureCliffRule),
    Box::new(occupancy::MissingLaunchBoundsRule),
  ]
}
