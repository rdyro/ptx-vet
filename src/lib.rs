pub mod cfg;
pub mod ir;
pub mod lexer;
pub mod parser;
pub mod report;
pub mod rules;
pub mod warp_sim;

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::Arch;
use crate::parser::{parse_ptx, ParseError};
use crate::report::VetReport;
use crate::rules::custom::{CustomRuleSpec, LoadedRuleFile};
use crate::rules::{default_rules, ArchContext, Finding, Profile, Rule, RuleTier, Severity};

#[derive(Debug, Clone, Default)]
pub struct VetOptions {
  pub arch_override: Option<Arch>,
  pub profile: Profile,
  pub allow_rules: BTreeSet<String>,
  pub enable_rules: BTreeSet<String>,
  pub only_rules: BTreeSet<String>,
  pub severity_overrides: BTreeMap<String, Severity>,
  pub custom_rules: Vec<CustomRuleSpec>,
  pub check_device_funcs: bool,
}

impl VetOptions {
  pub fn apply_rule_file(&mut self, loaded: LoadedRuleFile) {
    if let Some(p) = loaded.overrides.profile {
      self.profile = p;
    }
    for id in loaded.overrides.allow {
      self.enable_rules.remove(&id);
      self.allow_rules.insert(id);
    }
    for id in loaded.overrides.enable {
      self.allow_rules.remove(&id);
      self.enable_rules.insert(id);
    }
    self.severity_overrides.extend(loaded.overrides.severity_overrides);
    self.custom_rules.extend(loaded.rules);
  }

  /// Validates that custom rules have unique IDs that do not collide with built-in rule IDs.
  pub fn validate_custom_rules(&self) -> Result<(), String> {
    let builtins: BTreeSet<String> = default_rules().into_iter().map(|r| r.id().to_string()).collect();
    let mut seen = BTreeSet::new();
    for c in &self.custom_rules {
      if builtins.contains(&c.id) {
        return Err(format!("custom rule id '{}' collides with a built-in rule", c.id));
      }
      if !seen.insert(&c.id) {
        return Err(format!("duplicate custom rule id '{}'", c.id));
      }
    }
    Ok(())
  }
}

pub fn vet_ptx(src: &str, opts: &VetOptions) -> Result<VetReport, ParseError> {
  if let Err(message) = opts.validate_custom_rules() {
    return Err(ParseError { line: 0, message });
  }
  let mut rules = default_rules();
  for custom in &opts.custom_rules {
    rules.push(Box::new(custom.clone()));
  }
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
  let mut checked_kernels = 0usize;
  for kernel in &module.kernels {
    if !kernel.is_entry && !opts.check_device_funcs {
      continue;
    }
    checked_kernels += 1;
    for rule in rules {
      let id = rule.id();
      if ctx.arch.sm < rule.min_sm() {
        continue;
      }
      if opts.allow_rules.contains(id) {
        continue;
      }
      if !opts.only_rules.is_empty() {
        if !opts.only_rules.contains(id) {
          continue;
        }
      } else if !opts.enable_rules.contains(id)
        && !opts.profile.includes(rule.tier(), rule.is_memory_or_pipeline())
      {
        continue;
      }

      let mut rule_findings = rule.check(kernel, &ctx);
      if let Some(&override_sev) = opts.severity_overrides.get(id) {
        for f in &mut rule_findings {
          f.severity = override_sev;
        }
      }
      findings.extend(rule_findings);
    }
  }

  findings.sort_by(|a, b| {
    b.severity
      .cmp(&a.severity)
      .then_with(|| a.kernel.cmp(&b.kernel))
      .then_with(|| a.line.cmp(&b.line))
      .then_with(|| a.rule_id.cmp(&b.rule_id))
  });

  let target_label = opts
    .arch_override
    .map(Arch::label)
    .or_else(|| module.target.map(ToString::to_string))
    .unwrap_or_else(|| arch.label());

  Ok(VetReport::from_module(
    &module,
    target_label,
    arch.gen().as_str().to_string(),
    checked_kernels,
    findings,
  ))
}

pub struct RuleMeta {
  pub id: String,
  pub severity: Severity,
  pub tier: RuleTier,
  pub min_sm: u32,
  pub summary: String,
}

pub fn all_rule_metadata(extra: &[CustomRuleSpec]) -> Vec<RuleMeta> {
  let mut out: Vec<RuleMeta> = default_rules()
    .into_iter()
    .map(|r| RuleMeta {
      id: r.id().to_string(),
      severity: r.default_severity(),
      tier: r.tier(),
      min_sm: r.min_sm(),
      summary: r.summary().to_string(),
    })
    .collect();
  for r in extra {
    out.push(RuleMeta {
      id: r.id.clone(),
      severity: r.severity,
      tier: r.tier,
      min_sm: r.effective_min_sm(),
      summary: r.summary.clone(),
    });
  }
  out
}
