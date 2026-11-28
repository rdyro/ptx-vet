pub mod cfg;
pub mod ir;
pub mod lexer;
pub mod liveness_report;
pub mod parser;
pub mod ptxas;
pub mod reg_alloc;
pub mod report;
pub mod rules;
pub mod stage_timeline;
pub mod tc_layout;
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
  pub run_ptxas: bool,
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
    let mut builtins: BTreeSet<String> = default_rules().into_iter().map(|r| r.id().to_string()).collect();
    builtins.insert("ptxas-physical-spill".into());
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

  let ptxas_selected = !opts.allow_rules.contains("ptxas-physical-spill")
    && if !opts.only_rules.is_empty() {
      opts.only_rules.contains("ptxas-physical-spill")
    } else {
      opts.enable_rules.contains("ptxas-physical-spill")
    };
  let want_ptxas = (opts.run_ptxas || ptxas_selected) && !module.kernels.is_empty();
  let ptxas_stats = if want_ptxas {
    let kernel_threads: Vec<(String, u32)> = module
      .kernels
      .iter()
      .map(|k| (k.name.to_string(), k.directives.threads_per_cta().unwrap_or(256)))
      .collect();
    let ptxas_src: std::borrow::Cow<'_, str> = if let Some(ov) = opts.arch_override {
      if ov != module.arch {
        std::borrow::Cow::Owned(rewrite_ptx_target_for_ptxas(src, ov))
      } else {
        std::borrow::Cow::Borrowed(src)
      }
    } else {
      std::borrow::Cow::Borrowed(src)
    };
    let mut stats = ptxas::run_ptxas_check(&ptxas_src, arch, &kernel_threads)
      .map_err(|message| ParseError { line: 0, message })?;
    for st in &mut stats {
      st.has_dynamic_smem = module.has_extern_shared;
    }
    let ptxas_rule_enabled = !opts.allow_rules.contains("ptxas-physical-spill")
      && (opts.only_rules.is_empty() || opts.only_rules.contains("ptxas-physical-spill"));
    if ptxas_rule_enabled {
      for st in &stats {
        if st.spill_stores > 0 || st.spill_loads > 0 {
          let line = module
            .kernels
            .iter()
            .find(|k| k.name == st.name)
            .map_or(1, |k| k.line);
          let sev = opts
            .severity_overrides
            .get("ptxas-physical-spill")
            .copied()
            .unwrap_or(Severity::Reject);
          findings.push(Finding {
            rule_id: "ptxas-physical-spill".into(),
            severity: sev,
            kernel: st.name.clone(),
            line,
            loop_depth: 0,
            instruction: format!(
              "ptxas -v -arch={} ({} regs, {}B spill stores, {}B spill loads, {} CTA/SM, {}% occ)",
              arch.label(),
              st.registers,
              st.spill_stores,
              st.spill_loads,
              st.active_ctas_per_sm,
              st.occupancy_pct
            ),
            count: 1,
            why_slow: format!(
              "`ptxas` emitted real local-memory register spills ({}B stores, {}B loads) at {} physical registers ({} CTA/SM, {}% SM occupancy), turning register traffic into L1/L2 local memory traffic.",
              st.spill_stores, st.spill_loads, st.registers, st.active_ctas_per_sm, st.occupancy_pct
            ),
            mgpu_fix: "Reduce live values across unrolled loads/accumulators, raise or remove `.maxnreg`, split live ranges, or reduce tile size so `ptxas -v` reports 0B spill stores and 0B spill loads.".into(),
          });
        }
      }
    }
    Some(stats)
  } else {
    None
  };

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

  let mut report = VetReport::from_module(
    &module,
    target_label,
    arch.gen().as_str().to_string(),
    checked_kernels,
    findings,
  );
  if let Some(stats) = ptxas_stats {
    report.attach_ptxas(stats);
  }
  Ok(report)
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
  out.push(RuleMeta {
    id: "ptxas-physical-spill".into(),
    severity: Severity::Reject,
    tier: RuleTier::Strict,
    min_sm: 0,
    summary: "Opt-in `ptxas -v` ground-truth pass rejecting real physical spills and reporting regs/SMEM/occupancy (--ptxas)".into(),
  });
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

fn rewrite_ptx_target_for_ptxas(src: &str, arch: Arch) -> String {
  let label = arch.label();
  let mut out = String::with_capacity(src.len() + 16);
  for line in src.split_inclusive('\n') {
    let trimmed = line.trim_start();
    if let Some(rest) = trimmed.strip_prefix(".target") {
      if rest.starts_with(char::is_whitespace) {
        let indent = &line[..line.len() - trimmed.len()];
        let nl = if line.ends_with('\n') { "\n" } else { "" };
        out.push_str(&format!("{indent}.target {label}{nl}"));
        continue;
      }
    }
    out.push_str(line);
  }
  out
}
