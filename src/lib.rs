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
use crate::parser::{parse_ptx_opts, ParseError};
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
  /// Optional dynamic `.extern .shared` SMEM budget (bytes) overriding `// @dyn_smem`.
  pub dyn_smem_bytes: Option<u64>,
  /// Worker thread budget (`0` = auto CPU count, `1` = single-threaded, `>= 2` = up to N threads).
  pub jobs: usize,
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
    builtins.insert("ptxas-assemble-error".into());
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

/// Resolve worker thread budget (`0` = available CPU count, `>= 1` = explicit count).
pub fn resolve_jobs(jobs: usize) -> usize {
  if jobs == 0 {
    std::thread::available_parallelism().map_or(1, usize::from)
  } else {
    jobs
  }
}

/// Deterministic work-stealing parallel map over a slice using scoped OS threads.
pub fn parallel_map<T, R, F>(items: &[T], jobs: usize, f: F) -> Vec<R>
where
  T: Sync,
  R: Send,
  F: Fn(&T) -> R + Sync,
{
  let n = items.len();
  let n_threads = resolve_jobs(jobs).min(n.max(1));
  if n_threads <= 1 || n <= 1 {
    return items.iter().map(f).collect();
  }
  use std::sync::atomic::{AtomicUsize, Ordering};
  use std::sync::Mutex;
  let next = AtomicUsize::new(0);
  let results: Vec<Mutex<Option<R>>> = (0..n).map(|_| Mutex::new(None)).collect();
  std::thread::scope(|s| {
    for _ in 0..n_threads {
      s.spawn(|| loop {
        let idx = next.fetch_add(1, Ordering::Relaxed);
        if idx >= n {
          break;
        }
        *results[idx].lock().unwrap() = Some(f(&items[idx]));
      });
    }
  });
  results.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect()
}

pub(crate) fn parallel_map_owned<T, R, F>(items: Vec<T>, jobs: usize, f: F) -> Vec<R>
where
  T: Send,
  R: Send,
  F: Fn(T) -> R + Sync,
{
  if resolve_jobs(jobs) <= 1 || items.len() <= 1 {
    return items.into_iter().map(f).collect();
  }
  let slots: Vec<std::sync::Mutex<Option<T>>> =
    items.into_iter().map(|x| std::sync::Mutex::new(Some(x))).collect();
  parallel_map(&slots, jobs, |slot| f(slot.lock().unwrap().take().unwrap()))
}

pub fn vet_ptx_with_rules(
  src: &str,
  opts: &VetOptions,
  rules: &[Box<dyn Rule>],
) -> Result<VetReport, ParseError> {
  let module = parse_ptx_opts(src, true, opts.jobs)?;
  let arch = opts.arch_override.unwrap_or(module.arch);
  let ctx = ArchContext { arch, ptx_version: module.version, dyn_smem_override: opts.dyn_smem_bytes };

  let active_rules: Vec<(&dyn Rule, Option<Severity>)> = rules
    .iter()
    .filter_map(|rule| {
      let id = rule.id();
      if ctx.arch.sm < rule.min_sm() || opts.allow_rules.contains(id) {
        return None;
      }
      if !opts.only_rules.is_empty() {
        if !opts.only_rules.contains(id) {
          return None;
        }
      } else if !opts.enable_rules.contains(id)
        && !opts.profile.includes(rule.tier(), rule.is_memory_or_pipeline())
      {
        return None;
      }
      Some((rule.as_ref(), opts.severity_overrides.get(id).copied()))
    })
    .collect();

  let checked: Vec<&crate::ir::KernelIr<'_>> = module
    .kernels
    .iter()
    .filter(|k| k.is_entry || opts.check_device_funcs)
    .collect();
  let checked_kernels = checked.len();
  let total_insts: usize = checked.iter().map(|k| k.instructions.len()).sum();

  let ptxas_spill_active = !opts.allow_rules.contains("ptxas-physical-spill")
    && if !opts.only_rules.is_empty() {
      opts.only_rules.contains("ptxas-physical-spill")
    } else {
      opts.run_ptxas || opts.enable_rules.contains("ptxas-physical-spill")
    };
  let ptxas_asm_active = !opts.allow_rules.contains("ptxas-assemble-error")
    && if !opts.only_rules.is_empty() {
      opts.only_rules.contains("ptxas-assemble-error")
    } else {
      opts.run_ptxas || opts.enable_rules.contains("ptxas-assemble-error") || ptxas_spill_active
    };
  let want_ptxas = (opts.run_ptxas || ptxas_spill_active || ptxas_asm_active) && !module.kernels.is_empty();

  let run_kernel_rules = |kernel: &crate::ir::KernelIr<'_>| -> Vec<Finding> {
    let mut k_findings = Vec::new();
    for &(rule, override_sev) in &active_rules {
      let mut rf = rule.check(kernel, &ctx);
      if let Some(sev) = override_sev {
        for f in &mut rf {
          f.severity = sev;
        }
      }
      k_findings.extend(rf);
    }
    k_findings
  };

  let max_threads = resolve_jobs(opts.jobs);
  let static_threads = if want_ptxas && max_threads >= 2 { max_threads - 1 } else { max_threads };
  let run_static = || -> Vec<Finding> {
    let per_k = if static_threads >= 2 && checked.len() >= 2 && total_insts >= 2_000 {
      parallel_map(&checked, static_threads, |&k| run_kernel_rules(k))
    } else {
      checked.iter().map(|&k| run_kernel_rules(k)).collect()
    };
    per_k.into_iter().flatten().collect()
  };

  let (mut findings, ptxas_res): (
    Vec<Finding>,
    Option<Result<Vec<ptxas::PtxasKernelStats>, ptxas::PtxasError>>,
  ) = if want_ptxas {
    let kernel_threads: Vec<(String, u32)> = module
      .kernels
      .iter()
      .map(|k| (k.name.to_string(), k.directives.threads_per_cta().unwrap_or(256)))
      .collect();
    let ptxas_src: std::borrow::Cow<'_, str> = if let Some(ov) = opts.arch_override {
      let need_ver = min_ptx_version_for_arch(ov);
      let ver_too_old = module.version.is_some_and(|v| v < need_ver);
      if ov != module.arch || ver_too_old {
        std::borrow::Cow::Owned(rewrite_ptx_target_for_ptxas(src, ov, module.version))
      } else {
        std::borrow::Cow::Borrowed(src)
      }
    } else {
      std::borrow::Cow::Borrowed(src)
    };
    if max_threads >= 2 {
      std::thread::scope(|s| {
        let ptxas_handle = s.spawn(|| ptxas::run_ptxas_check_detailed(&ptxas_src, arch, &kernel_threads));
        let static_findings = run_static();
        let res = ptxas_handle.join().unwrap();
        (static_findings, Some(res))
      })
    } else {
      let static_findings = run_static();
      let res = ptxas::run_ptxas_check_detailed(&ptxas_src, arch, &kernel_threads);
      (static_findings, Some(res))
    }
  } else {
    (run_static(), None)
  };

  let ptxas_stats = match ptxas_res {
    Some(Ok(mut stats)) => {
      for st in &mut stats {
        st.has_dynamic_smem = module.has_extern_shared;
        if let Some(k) = module.kernels.iter().find(|k| k.name == st.name) {
          let eff_dyn = ctx.effective_dyn_smem(k);
          if eff_dyn > 0 {
            let threads = k.directives.threads_per_cta().unwrap_or(256);
            st.apply_dyn_smem(arch, threads, eff_dyn);
          }
        }
      }
      if ptxas_spill_active {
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
    }
    Some(Err(ptxas::PtxasError::Invoke(message))) => return Err(ParseError { line: 0, message }),
    Some(Err(ptxas::PtxasError::AssembleFailed { arch: arch_lbl, line, detail })) => {
      if ptxas_asm_active {
        let (kernel_name, finding_line) = if line > 0 {
          let kname = module
            .kernels
            .iter()
            .find(|k| line >= k.line && line <= k.end_line)
            .map_or("<module>", |k| k.name);
          (kname.to_string(), line)
        } else {
          ("<module>".to_string(), 1)
        };
        let sev = opts
          .severity_overrides
          .get("ptxas-assemble-error")
          .copied()
          .unwrap_or(Severity::Reject);
        findings.push(Finding {
          rule_id: "ptxas-assemble-error".into(),
          severity: sev,
          kernel: kernel_name,
          line: finding_line,
          loop_depth: 0,
          instruction: format!("ptxas -v -O3 -arch={arch_lbl}"),
          count: 1,
          why_slow: format!("`ptxas` failed to assemble PTX for {arch_lbl}: {detail}"),
          mgpu_fix: "Fix the PTX syntax/operand/target error reported by `ptxas` (and any static `ptx-vet` diagnostics shown alongside it).".into(),
        });
      } else if ptxas_spill_active && !opts.allow_rules.contains("ptxas-assemble-error") {
        // `--only ptxas-physical-spill` without `ptxas-assemble-error`: fail loudly rather than reporting PASS.
        return Err(ParseError {
          line,
          message: format!("ptxas assembly failed ({arch_lbl}): {detail}"),
        });
      }
      None
    }
    None => None,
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
  out.push(RuleMeta {
    id: "ptxas-assemble-error".into(),
    severity: Severity::Reject,
    tier: RuleTier::Strict,
    min_sm: 0,
    summary: "Opt-in `ptxas` pass rejecting PTX that fails real NVIDIA assembler validation while preserving static findings (--ptxas)".into(),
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

fn min_ptx_version_for_arch(arch: Arch) -> (u32, u32) {
  let base = match arch.sm {
    0..=75 => (6, 3),
    76..=80 => (7, 0),
    81..=86 => (7, 1),
    87 => (7, 4),
    88 => (9, 0),
    89 => (7, 8),
    90 => if arch.suffix.is_some() { (8, 0) } else { (7, 8) },
    91..=101 => (8, 6),
    102..=109 => (8, 8),
    110..=119 => (9, 0),
    120 => (8, 7),
    121..=129 => (8, 8),
    _ => (9, 0),
  };
  if arch.suffix == Some('f') && base < (8, 8) {
    (8, 8)
  } else {
    base
  }
}

fn rewrite_ptx_target_for_ptxas(src: &str, arch: Arch, cur_ver: Option<(u32, u32)>) -> String {
  let label = arch.label();
  let min_ver = min_ptx_version_for_arch(arch);
  let bump_ver = cur_ver.is_some_and(|v| v < min_ver);
  let b = src.as_bytes();
  let len = b.len();
  let mut edits: Vec<(usize, usize, String)> = Vec::new();
  let mut i = 0usize;
  let is_id = |c: u8| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'.' | b'$');
  let skip_ws_comments = |mut p: usize| -> usize {
    while p < len {
      if b[p].is_ascii_whitespace() {
        p += 1;
      } else if p + 1 < len && b[p] == b'/' && b[p + 1] == b'/' {
        p += 2;
        while p < len && b[p] != b'\n' {
          p += 1;
        }
      } else if p + 1 < len && b[p] == b'/' && b[p + 1] == b'*' {
        p += 2;
        while p + 1 < len && !(b[p] == b'*' && b[p + 1] == b'/') {
          p += 1;
        }
        p = (p + 2).min(len);
      } else {
        break;
      }
    }
    p
  };
  while i < len {
    i = skip_ws_comments(i);
    if i >= len {
      break;
    }
    if b[i] == b'"' {
      i += 1;
      while i < len {
        if b[i] == b'\\' && i + 1 < len {
          i += 2;
        } else if b[i] == b'"' {
          i += 1;
          break;
        } else {
          i += 1;
        }
      }
      continue;
    }
    if b[i] == b'.' {
      let start = i;
      while i < len && is_id(b[i]) {
        i += 1;
      }
      let kw = &src[start..i];
      if kw == ".version" && bump_ver {
        let p = skip_ws_comments(i);
        let mut q = p;
        while q < len && (b[q].is_ascii_digit() || b[q] == b'.') {
          q += 1;
        }
        if q > p {
          edits.push((p, q, format!("{}.{}", min_ver.0, min_ver.1)));
          i = q;
        }
      } else if kw == ".target" {
        let mut p = i;
        loop {
          p = skip_ws_comments(p);
          let ts = p;
          while p < len && is_id(b[p]) {
            p += 1;
          }
          if p == ts {
            break;
          }
          if Arch::parse(&src[ts..p]).is_some() {
            edits.push((ts, p, label.clone()));
          }
          let after = skip_ws_comments(p);
          if after < len && b[after] == b',' {
            p = after + 1;
          } else {
            break;
          }
        }
        i = p;
      }
      continue;
    }
    i += 1;
  }
  if edits.is_empty() {
    return src.to_string();
  }
  edits.sort_by_key(|(s, e, _)| (*s, *e));
  let mut out = String::with_capacity(src.len() + 16);
  let mut cur = 0usize;
  for (s, e, rep) in edits {
    if s >= cur {
      out.push_str(&src[cur..s]);
      out.push_str(&rep);
      cur = e;
    }
  }
  out.push_str(&src[cur..]);
  out
}
