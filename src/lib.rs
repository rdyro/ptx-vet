pub mod cfg;
pub mod ir;
pub mod lexer;
pub mod parser;
pub mod report;
pub mod rules;

use std::collections::BTreeSet;

use crate::ir::Arch;
use crate::parser::{parse_ptx, ParseError};
use crate::report::VetReport;
use crate::rules::{default_rules, ArchContext, Finding, Rule, Severity};

#[derive(Debug, Clone, Default)]
pub struct VetOptions {
  pub arch_override: Option<Arch>,
  pub allow_rules: BTreeSet<String>,
  pub only_rules: BTreeSet<String>,
  pub check_device_funcs: bool,
}

pub fn vet_ptx(src: &str, opts: &VetOptions) -> Result<VetReport, ParseError> {
  let rules = default_rules();
  vet_ptx_with_rules(src, opts, &rules)
}

pub fn vet_ptx_with_rules(
  src: &str,
  opts: &VetOptions,
  rules: &[Box<dyn Rule>],
) -> Result<VetReport, ParseError> {
  let module = parse_ptx(src)?;
  let arch = opts.arch_override.unwrap_or(module.arch);
  let ctx = ArchContext { arch };

  let mut findings: Vec<Finding> = Vec::new();
  for kernel in &module.kernels {
    if !kernel.is_entry && !opts.check_device_funcs {
      continue;
    }
    for rule in rules {
      if opts.allow_rules.contains(rule.id()) {
        continue;
      }
      if !opts.only_rules.is_empty() && !opts.only_rules.contains(rule.id()) {
        continue;
      }
      findings.extend(rule.check(kernel, &ctx));
    }
  }

  findings.sort_by(|a, b| {
    b.severity
      .cmp(&a.severity)
      .then_with(|| a.kernel.cmp(&b.kernel))
      .then_with(|| a.line.cmp(&b.line))
      .then_with(|| a.rule_id.cmp(b.rule_id))
  });

  let target_label = opts
    .arch_override
    .map(Arch::label)
    .or_else(|| module.target.map(ToString::to_string))
    .unwrap_or_else(|| arch.label());

  Ok(VetReport::from_module(&module, target_label, findings))
}

pub fn all_rule_metadata() -> Vec<(&'static str, Severity, &'static str)> {
  default_rules()
    .into_iter()
    .map(|r| (r.id(), r.default_severity(), r.summary()))
    .collect()
}
