use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::io::{self, IsTerminal, Read};
use std::process::ExitCode;

use ptx_vet::ir::{Arch, KernelIr};
use ptx_vet::liveness_report::{analyze_reg_pressure_with_dyn_smem, RegPressureReport};
use ptx_vet::parser::{parse_ptx_no_liveness, parse_ptx_no_liveness_jobs};
use ptx_vet::reg_alloc::allocate_registers;
use ptx_vet::report::{json_escape, VetReport};
use ptx_vet::rules::custom::parse_rule_file;
use ptx_vet::rules::{default_rules, Profile, Rule, Severity};
use ptx_vet::stage_timeline::{analyze_stage_timeline, StageTimelineReport};
use ptx_vet::tc_layout::{analyze_tc_fragments, TcLayoutReport};
use ptx_vet::warp_sim::{analyze_warp_smem, diff_warp_layouts_jobs, WarpAnalysis};
use ptx_vet::{all_rule_metadata, parallel_map, resolve_jobs, vet_ptx_with_rules, VetOptions};

fn print_usage() {
  eprintln!(
    "ptx-vet - fast static verifier, 32-lane SMEM bank simulator, and register/pipeline analyzer for NVIDIA PTX\n\n\
     USAGE:\n  \
       ptx-vet [OPTIONS] <file.ptx ... | ->\n  \
       ptx-vet --diff-layout <edited.ptx | -> [--warp <id>] <orig.ptx | ->\n\n\
     OPTIONS:\n  \
       --arch <target>           Override SM arch or alias (e.g. turing, sm_75, a100, sm_80, ada, h100, sm_90a, b200, sm_100a, b300, rtx50, sm_120a, vr200, rubin, sm_130a)\n  \
       --profile <name>          Rule profile: default (core+ml), scientific (core only), memory (mem/pipe/reg), strict (all)\n  \
       --rules <file.toml>       Load declarative custom rules / [config] overrides without recompiling (repeatable)\n  \
       --allow <r1,r2,...>       Suppress specific rule IDs (comma-separated, repeatable)\n  \
       --enable <r1,r2,...>      Opt into specific strict/ml rule IDs (comma-separated, repeatable)\n  \
       --only <r1,r2,...>        Run only specified rule IDs (comma-separated, repeatable)\n  \
       --ptxas                   Also run `ptxas -v` ground-truth pass (physical regs, real spills, SMEM, occupancy %)\n  \
       --dyn-smem <bytes>        Dynamic `.extern .shared` SMEM budget in bytes (overrides `// @dyn_smem` for occupancy & opt-in limit checks)\n  \
       --reg-report              Print per-line live-register heatmap, peak hotspots, spill culprits, and occupancy cliff hints (composable with --ptxas / --deny-warnings / other --*-report flags)\n  \
       --alloc-regs              Graph-color named/scoped virtual registers into minimal compact PTX register pools\n  \
       --tc-report               Print symbolic Tensor Core ldmatrix/mma.sync/stmatrix fragment mapping report (composable with --ptxas / --deny-warnings / other --*-report flags)\n  \
       --stage-report            Print static SMEM cp.async/barrier stage-liveness timeline and ring race checks (composable with --ptxas / --deny-warnings / other --*-report flags)\n  \
       --warp-report             Print 32-lane SMEM bank-conflict and alignment simulation summary (composable with --ptxas / --deny-warnings / other --*-report flags)\n  \
       --diff-layout <file.ptx>  Compare 32-lane MMA input & SMEM store layouts of <orig.ptx> against <file.ptx>\n  \
       --warp <id>               Warp ID to simulate for --warp-report, --tc-report, and --diff-layout (default: 0)\n  \
       -j, --jobs <N>            Worker threads when vetting multiple files (default: CPU count)\n  \
       --check-funcs             Also check non-.entry device .func bodies\n  \
       --deny-warnings           Exit non-zero on warnings as well as rejections\n  \
       --json                    Emit machine-readable JSON (works with vet, --list-rules, --reg-report, --alloc-regs, --tc-report, --stage-report, --warp-report, --diff-layout)\n  \
       --no-color                Disable ANSI colors\n  \
       --list-rules              Print all available rules (including loaded --rules) and exit\n  \
       -V, --version             Print version and exit\n  \
       -h, --help                Show this help"
  );
}

#[derive(PartialEq, Eq)]
enum ExclusiveMode {
  ListRules,
  AllocRegs,
  DiffLayout(String),
}

#[derive(Default, Clone, Copy, PartialEq, Eq)]
struct ReportFlags {
  reg: bool,
  tc: bool,
  stage: bool,
  warp: bool,
}

impl ReportFlags {
  fn any(self) -> bool {
    self.reg || self.tc || self.stage || self.warp
  }

  fn count(self) -> usize {
    usize::from(self.reg) + usize::from(self.tc) + usize::from(self.stage) + usize::from(self.warp)
  }
}

enum CliRuleOp {
  Allow(String),
  Enable(String),
  Only(String),
}

struct Cli {
  exclusive: Option<ExclusiveMode>,
  reports: ReportFlags,
  run_vet: bool,
  opts: VetOptions,
  input_paths: Vec<String>,
  json_out: bool,
  deny_warnings: bool,
  warp_id: u32,
  jobs: usize,
  no_color: bool,
}

fn json_array<T>(items: &[T], fmt: impl Fn(&T) -> String) -> String {
  let mut s = String::from("[");
  for (i, item) in items.iter().enumerate() {
    if i > 0 {
      s.push(',');
    }
    s.push_str(&fmt(item));
  }
  s.push(']');
  s
}

fn split_flag_value(args: &[String], i: usize) -> Option<(&str, Option<&str>)> {
  let arg = args.get(i)?.as_str();
  if arg.starts_with("--") && arg != "--" && !arg.starts_with("--=") {
    if let Some((flag, val)) = arg.split_once('=') {
      return Some((flag, Some(val)));
    }
  } else if let Some(rest) = arg.strip_prefix("-j") {
    if !rest.is_empty() {
      return Some(("-j", Some(rest.strip_prefix('=').unwrap_or(rest))));
    }
  }
  Some((arg, None))
}

fn take_value<'a>(args: &'a [String], i: &mut usize, inline: Option<&'a str>, flag: &str) -> Result<&'a str, ExitCode> {
  if let Some(v) = inline {
    return Ok(v);
  }
  *i += 1;
  args.get(*i).map(String::as_str).ok_or_else(|| {
    eprintln!("error: {flag} requires a value");
    ExitCode::from(2)
  })
}

fn reject_val(flag: &str, v: Option<&str>) -> Result<(), ExitCode> {
  if let Some(val) = v {
    eprintln!("error: flag '{flag}' does not take a value (got '={val}')");
    return Err(ExitCode::from(2));
  }
  Ok(())
}

fn parse_id_list(flag: &str, val: &str) -> Result<Vec<String>, ExitCode> {
  let raw: Vec<&str> = val.split(',').map(str::trim).collect();
  if raw.is_empty() || raw.iter().any(|s| s.is_empty()) {
    eprintln!("error: {flag} requires non-empty comma-separated rule IDs");
    return Err(ExitCode::from(2));
  }
  Ok(raw.into_iter().map(ToString::to_string).collect())
}

fn read_single_input(path: Option<&str>) -> Result<String, String> {
  match path {
    None | Some("-") => {
      let mut buf = String::new();
      io::stdin().read_to_string(&mut buf).map_err(|e| format!("error reading stdin: {e}"))?;
      Ok(buf)
    }
    Some(p) => fs::read_to_string(p).map_err(|e| format!("error reading '{p}': {e}")),
  }
}

fn parse_cli(args: &[String]) -> Result<Option<Cli>, ExitCode> {
  let mut opts = VetOptions::default();
  let mut input_paths: Vec<String> = Vec::new();
  let mut json_out = false;
  let mut deny_warnings = false;
  let mut exclusive: Option<ExclusiveMode> = None;
  let mut reports = ReportFlags::default();
  let mut warp_id: u32 = 0;
  let mut jobs: usize = resolve_jobs(0);
  let mut no_color = !io::stdout().is_terminal() || env::var_os("NO_COLOR").is_some();

  let mut cli_profile: Option<Profile> = None;
  let mut cli_rule_ops: Vec<CliRuleOp> = Vec::new();
  let mut saw_cli_only = false;
  let mut saw_cli_enable = false;
  let mut saw_rules_file = false;
  let mut end_of_opts = false;

  let set_exclusive = |slot: &mut Option<ExclusiveMode>, next: ExclusiveMode| -> Result<(), ExitCode> {
    if slot.is_some() {
      eprintln!("error: --list-rules, --diff-layout, and --alloc-regs are mutually exclusive");
      return Err(ExitCode::from(2));
    }
    *slot = Some(next);
    Ok(())
  };

  let mut i = 0;
  while i < args.len() {
    if end_of_opts {
      input_paths.push(args[i].clone());
      i += 1;
      continue;
    }
    let Some((flag, inline_val)) = split_flag_value(args, i) else {
      break;
    };
    match flag {
      "--" => end_of_opts = true,
      "-h" | "--help" => {
        reject_val(flag, inline_val)?;
        print_usage();
        return Ok(None);
      }
      "-V" | "--version" => {
        reject_val(flag, inline_val)?;
        println!("ptx-vet {}", env!("CARGO_PKG_VERSION"));
        return Ok(None);
      }
      "--list-rules" => {
        reject_val(flag, inline_val)?;
        set_exclusive(&mut exclusive, ExclusiveMode::ListRules)?;
      }
      "--json" => {
        reject_val(flag, inline_val)?;
        json_out = true;
      }
      "--deny-warnings" => {
        reject_val(flag, inline_val)?;
        deny_warnings = true;
      }
      "--no-color" => {
        reject_val(flag, inline_val)?;
        no_color = true;
      }
      "--check-funcs" => {
        reject_val(flag, inline_val)?;
        opts.check_device_funcs = true;
      }
      "--ptxas" => {
        reject_val(flag, inline_val)?;
        opts.run_ptxas = true;
      }
      "--dyn-smem" => {
        let val = take_value(args, &mut i, inline_val, "--dyn-smem")?;
        opts.dyn_smem_bytes = Some(ptx_vet::ir::parse_u64_bytes(val).ok_or_else(|| {
          eprintln!("error: invalid --dyn-smem value '{val}' (expected non-negative byte count)");
          ExitCode::from(2)
        })?);
      }
      "--reg-report" => {
        reject_val(flag, inline_val)?;
        reports.reg = true;
      }
      "--alloc-regs" => {
        reject_val(flag, inline_val)?;
        set_exclusive(&mut exclusive, ExclusiveMode::AllocRegs)?;
      }
      "--tc-report" => {
        reject_val(flag, inline_val)?;
        reports.tc = true;
      }
      "--stage-report" => {
        reject_val(flag, inline_val)?;
        reports.stage = true;
      }
      "--warp-report" => {
        reject_val(flag, inline_val)?;
        reports.warp = true;
      }
      "--diff-layout" => {
        let path = take_value(args, &mut i, inline_val, "--diff-layout")?;
        set_exclusive(&mut exclusive, ExclusiveMode::DiffLayout(path.to_string()))?;
      }
      "--warp" => {
        let val = take_value(args, &mut i, inline_val, "--warp")?;
        warp_id = val.parse::<u32>().map_err(|_| {
          eprintln!("error: invalid --warp value '{val}' (expected non-negative integer)");
          ExitCode::from(2)
        })?;
      }
      "-j" | "--jobs" => {
        let val = take_value(args, &mut i, inline_val, flag)?;
        jobs = val.parse::<usize>().ok().filter(|&n| n >= 1).ok_or_else(|| {
          eprintln!("error: invalid {flag} value '{val}' (expected integer >= 1)");
          ExitCode::from(2)
        })?;
      }
      "--arch" => {
        let val = take_value(args, &mut i, inline_val, "--arch")?;
        opts.arch_override = Some(Arch::parse(val).ok_or_else(|| {
          eprintln!("error: invalid --arch value '{val}' (expected e.g. sm_80, sm_90a, sm_100a, sm_120a, sm_130a, a100, h100, b200, rubin)");
          ExitCode::from(2)
        })?);
      }
      "--profile" => {
        let val = take_value(args, &mut i, inline_val, "--profile")?;
        cli_profile = Some(Profile::parse(val).ok_or_else(|| {
          eprintln!("error: invalid --profile '{val}' (expected default, scientific, memory, or strict)");
          ExitCode::from(2)
        })?);
      }
      "--rules" => {
        let path = take_value(args, &mut i, inline_val, "--rules")?;
        let text = fs::read_to_string(path).map_err(|e| {
          eprintln!("error reading rules file '{path}': {e}");
          ExitCode::from(2)
        })?;
        let loaded = parse_rule_file(&text).map_err(|e| {
          eprintln!("error in rules file '{path}': {e}");
          ExitCode::from(2)
        })?;
        opts.apply_rule_file(loaded);
        saw_rules_file = true;
      }
      "--allow" => {
        let val = take_value(args, &mut i, inline_val, "--allow")?;
        cli_rule_ops.extend(parse_id_list("--allow", val)?.into_iter().map(CliRuleOp::Allow));
      }
      "--enable" => {
        let val = take_value(args, &mut i, inline_val, "--enable")?;
        saw_cli_enable = true;
        cli_rule_ops.extend(parse_id_list("--enable", val)?.into_iter().map(CliRuleOp::Enable));
      }
      "--only" => {
        let val = take_value(args, &mut i, inline_val, "--only")?;
        saw_cli_only = true;
        cli_rule_ops.extend(parse_id_list("--only", val)?.into_iter().map(CliRuleOp::Only));
      }
      other if other.starts_with('-') && other != "-" => {
        eprintln!("error: unknown option '{other}'");
        print_usage();
        return Err(ExitCode::from(2));
      }
      path => input_paths.push(path.to_string()),
    }
    i += 1;
  }

  if saw_cli_only && saw_cli_enable {
    eprintln!("error: cannot combine --only with --enable (pass all desired rule IDs to --only)");
    return Err(ExitCode::from(2));
  }
  if let Some(p) = cli_profile {
    opts.profile = p;
  }
  for op in cli_rule_ops {
    match op {
      CliRuleOp::Allow(id) => {
        opts.enable_rules.remove(&id);
        opts.only_rules.remove(&id);
        opts.allow_rules.insert(id);
      }
      CliRuleOp::Enable(id) => {
        opts.allow_rules.remove(&id);
        opts.enable_rules.insert(id);
      }
      CliRuleOp::Only(id) => {
        opts.allow_rules.remove(&id);
        opts.only_rules.insert(id);
      }
    }
  }
  if saw_cli_only && opts.only_rules.is_empty() {
    eprintln!("error: --only rule set is empty after applying --allow (0 rules would run)");
    return Err(ExitCode::from(2));
  }
  if let Err(msg) = opts.validate_custom_rules() {
    eprintln!("error: {msg}");
    return Err(ExitCode::from(2));
  }

  if exclusive.is_some() && reports.any() {
    eprintln!("error: --list-rules, --diff-layout, and --alloc-regs cannot be combined with report flags");
    return Err(ExitCode::from(2));
  }
  if exclusive.is_some() && (opts.run_ptxas || deny_warnings) {
    eprintln!("error: --ptxas and --deny-warnings cannot be combined with --list-rules, --alloc-regs, or --diff-layout");
    return Err(ExitCode::from(2));
  }
  let saw_vet_flag = opts.run_ptxas
    || deny_warnings
    || cli_profile.is_some()
    || saw_cli_only
    || saw_cli_enable
    || saw_rules_file
    || !opts.allow_rules.is_empty();
  let run_vet = exclusive.is_none() && (!reports.any() || saw_vet_flag);
  if opts.dyn_smem_bytes.is_some() && !run_vet && !reports.reg {
    eprintln!("error: --dyn-smem is only valid in vetting mode or with --reg-report");
    return Err(ExitCode::from(2));
  }

  Ok(Some(Cli { exclusive, reports, run_vet, opts, input_paths, json_out, deny_warnings, warp_id, jobs, no_color }))
}

struct ReportBundle {
  reg: Option<Vec<RegPressureReport>>,
  tc: Option<Vec<TcLayoutReport>>,
  stage: Option<Vec<StageTimelineReport>>,
  warp: Option<Vec<WarpAnalysis>>,
  skipped_funcs: usize,
}

impl ReportBundle {
  fn format_pretty(&self, emit_skipped_note: bool) -> String {
    let mut out = String::new();
    let mut total_reports = 0usize;
    if let Some(reps) = &self.reg {
      total_reports += reps.len();
      for r in reps {
        out.push_str(&r.format_pretty());
      }
    }
    if let Some(reps) = &self.tc {
      total_reports += reps.len();
      for r in reps {
        out.push_str(&r.format_pretty());
      }
    }
    if let Some(reps) = &self.stage {
      total_reports += reps.len();
      for r in reps {
        out.push_str(&r.format_pretty());
      }
    }
    if let Some(reps) = &self.warp {
      total_reports += reps.len();
      for r in reps {
        out.push_str(&r.format_pretty());
      }
    }
    if emit_skipped_note && total_reports == 0 && self.skipped_funcs > 0 {
      out.push_str(&format!(
        "note: 0 .entry kernels analyzed ({} .func body/bodies skipped; pass --check-funcs to inspect)\n",
        self.skipped_funcs
      ));
    }
    out
  }

  fn single_json(&self) -> String {
    if let Some(reps) = &self.reg {
      json_array(reps, RegPressureReport::to_json)
    } else if let Some(reps) = &self.tc {
      json_array(reps, TcLayoutReport::to_json)
    } else if let Some(reps) = &self.stage {
      json_array(reps, StageTimelineReport::to_json)
    } else if let Some(reps) = &self.warp {
      json_array(reps, WarpAnalysis::to_json)
    } else {
      unreachable!()
    }
  }

  fn write_json_fields(&self, out: &mut String, mut need_comma: bool) {
    let mut push_field = |key: &str, json_val: String| {
      if need_comma {
        out.push(',');
      }
      out.push('"');
      out.push_str(key);
      out.push_str("\":");
      out.push_str(&json_val);
      need_comma = true;
    };
    if let Some(reps) = &self.reg {
      push_field("reg_report", json_array(reps, RegPressureReport::to_json));
    }
    if let Some(reps) = &self.tc {
      push_field("tc_report", json_array(reps, TcLayoutReport::to_json));
    }
    if let Some(reps) = &self.stage {
      push_field("stage_report", json_array(reps, StageTimelineReport::to_json));
    }
    if let Some(reps) = &self.warp {
      push_field("warp_report", json_array(reps, WarpAnalysis::to_json));
    }
  }
}

fn map_kernels<R: Send, F: Fn(&KernelIr<'_>) -> R + Sync>(
  selected: &[&KernelIr<'_>],
  file_jobs: usize,
  total_insts: usize,
  f: F,
) -> Vec<R> {
  if file_jobs >= 2 && selected.len() >= 2 && total_insts >= 2_000 {
    parallel_map(selected, file_jobs, |&k| f(k))
  } else {
    selected.iter().map(|&k| f(k)).collect()
  }
}

fn analyze_report_bundle(src: &str, cli: &Cli, prefix: &str, file_jobs: usize) -> Result<ReportBundle, String> {
  let module = parse_ptx_no_liveness_jobs(src, file_jobs).map_err(|e| format!("{prefix}{e}"))?;
  if module.kernels.is_empty() && module.version.is_none() {
    return Err(format!("{prefix}input contains no PTX directives or kernels"));
  }
  let arch = cli.opts.arch_override.unwrap_or(module.arch);
  let selected: Vec<&KernelIr<'_>> = module
    .kernels
    .iter()
    .filter(|k| k.is_entry || cli.opts.check_device_funcs)
    .collect();
  let total_insts: usize = selected.iter().map(|k| k.instructions.len()).sum();
  let skipped_funcs = module.kernels.len().saturating_sub(selected.len());
  let reg = cli.reports.reg.then(|| {
    map_kernels(&selected, file_jobs, total_insts, |k| {
      analyze_reg_pressure_with_dyn_smem(k, arch, cli.opts.dyn_smem_bytes)
    })
  });
  let tc = cli.reports.tc.then(|| {
    map_kernels(&selected, file_jobs, total_insts, |k| analyze_tc_fragments(k, cli.warp_id))
  });
  let stage = cli.reports.stage.then(|| map_kernels(&selected, file_jobs, total_insts, analyze_stage_timeline));
  let warp = cli.reports.warp.then(|| {
    map_kernels(&selected, file_jobs, total_insts, |k| analyze_warp_smem(k, cli.warp_id))
  });
  Ok(ReportBundle { reg, tc, stage, warp, skipped_funcs })
}

fn run_reports(cli: &Cli) -> ExitCode {
  let single_report = cli.reports.count() == 1;
  if cli.input_paths.len() <= 1 {
    let src = match read_single_input(cli.input_paths.first().map(String::as_str)) {
      Ok(s) => s,
      Err(msg) => {
        eprintln!("{msg}");
        return ExitCode::from(2);
      }
    };
    let bundle = match analyze_report_bundle(&src, cli, "error: ", cli.jobs) {
      Ok(b) => b,
      Err(msg) => {
        eprintln!("{msg}");
        return ExitCode::from(2);
      }
    };
    if cli.json_out {
      if single_report {
        println!("{}", bundle.single_json());
      } else {
        let mut out = String::from("{");
        bundle.write_json_fields(&mut out, false);
        out.push('}');
        println!("{out}");
      }
    } else {
      print!("{}", bundle.format_pretty(true));
    }
    return ExitCode::SUCCESS;
  }

  let per_file_jobs = (cli.jobs / cli.input_paths.len().max(1)).max(1);
  let results = parallel_map(&cli.input_paths, cli.jobs, |path| -> Result<_, String> {
    let src = fs::read_to_string(path).map_err(|e| format!("error reading '{path}': {e}"))?;
    let bundle = analyze_report_bundle(&src, cli, &format!("error in '{path}': "), per_file_jobs)?;
    Ok((path.clone(), bundle))
  });
  let mut all_ok = Vec::with_capacity(results.len());
  let mut had_error = false;
  for res in results {
    match res {
      Ok(v) => all_ok.push(v),
      Err(msg) => {
        eprintln!("{msg}");
        had_error = true;
      }
    }
  }
  if had_error {
    return ExitCode::from(2);
  }
  if cli.json_out {
    let mut out = String::from("[");
    for (idx, (path, bundle)) in all_ok.iter().enumerate() {
      if idx > 0 {
        out.push(',');
      }
      out.push_str("{\"file\":");
      ptx_vet::report::json_escape_into(&mut out, path);
      if single_report {
        out.push_str(",\"kernels\":");
        out.push_str(&bundle.single_json());
      } else {
        bundle.write_json_fields(&mut out, true);
      }
      out.push('}');
    }
    out.push(']');
    println!("{out}");
  } else {
    for (path, bundle) in &all_ok {
      println!("=== {path} ===");
      print!("{}", bundle.format_pretty(true));
    }
  }
  ExitCode::SUCCESS
}

fn run_vet(cli: &Cli) -> ExitCode {
  let mut rules: Vec<Box<dyn Rule>> = default_rules();
  for custom in &cli.opts.custom_rules {
    rules.push(Box::new(custom.clone()));
  }
  if cli.input_paths.len() <= 1 {
    let src = match read_single_input(cli.input_paths.first().map(String::as_str)) {
      Ok(s) => s,
      Err(msg) => {
        eprintln!("{msg}");
        return ExitCode::from(2);
      }
    };
    let mut single_opts = cli.opts.clone();
    single_opts.jobs = cli.jobs;
    let report = match vet_ptx_with_rules(&src, &single_opts, &rules) {
      Ok(r) => r,
      Err(e) => {
        eprintln!("error: {e}");
        return ExitCode::from(2);
      }
    };
    if report.kernels.is_empty() && report.ptx_version.is_none() {
      eprintln!("error: input contains no PTX directives or kernels");
      return ExitCode::from(2);
    }
    let bundle = if cli.reports.any() {
      match analyze_report_bundle(&src, cli, "error: ", cli.jobs) {
        Ok(b) => Some(b),
        Err(msg) => {
          eprintln!("{msg}");
          return ExitCode::from(2);
        }
      }
    } else {
      None
    };
    if cli.json_out {
      if let Some(bundle) = bundle {
        let mut out = String::from("{\"vet\":");
        report.write_json(&mut out, cli.deny_warnings);
        bundle.write_json_fields(&mut out, true);
        out.push('}');
        println!("{out}");
      } else {
        println!("{}", report.to_json(cli.deny_warnings));
      }
    } else {
      print!("{}", report.format_pretty(!cli.no_color, cli.deny_warnings));
      if let Some(bundle) = bundle {
        let extra = bundle.format_pretty(false);
        if !extra.is_empty() {
          println!();
          print!("{extra}");
        }
      }
    }
    return if report.is_rejected(cli.deny_warnings) { ExitCode::from(1) } else { ExitCode::SUCCESS };
  }

  type FileVetResult = Result<(String, VetReport, Option<ReportBundle>), String>;
  let mut file_opts = cli.opts.clone();
  file_opts.jobs = (cli.jobs / cli.input_paths.len().max(1)).max(1);
  let vet_one = |path: &str| -> FileVetResult {
    let src = fs::read_to_string(path).map_err(|e| format!("error reading '{path}': {e}"))?;
    let report = vet_ptx_with_rules(&src, &file_opts, &rules).map_err(|e| format!("error in '{path}': {e}"))?;
    if report.kernels.is_empty() && report.ptx_version.is_none() {
      return Err(format!("error in '{path}': input contains no PTX directives or kernels"));
    }
    let bundle = if cli.reports.any() {
      Some(analyze_report_bundle(&src, cli, &format!("error in '{path}': "), file_opts.jobs)?)
    } else {
      None
    };
    Ok((path.to_string(), report, bundle))
  };
  // Schedule largest files first when running multi-threaded to avoid tail-straggler imbalance,
  // then restore the original CLI path ordering for deterministic output.
  let results: Vec<FileVetResult> = if cli.jobs > 1 {
    let mut order: Vec<(usize, u64)> = cli
      .input_paths
      .iter()
      .enumerate()
      .map(|(idx, p)| (idx, fs::metadata(p).map_or(0, |m| m.len())))
      .collect();
    order.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let sorted_res = parallel_map(&order, cli.jobs, |&(idx, _)| vet_one(&cli.input_paths[idx]).map(|r| (idx, r)));
    let mut ordered: Vec<Option<FileVetResult>> = (0..cli.input_paths.len()).map(|_| None).collect();
    for (&(idx, _), res) in order.iter().zip(sorted_res) {
      ordered[idx] = Some(res.map(|(_, r)| r));
    }
    ordered.into_iter().map(Option::unwrap).collect()
  } else {
    parallel_map(&cli.input_paths, 1, |path| vet_one(path))
  };
  let mut reports = Vec::with_capacity(results.len());
  let mut had_error = false;
  for res in results {
    match res {
      Ok(item) => reports.push(item),
      Err(msg) => {
        eprintln!("{msg}");
        had_error = true;
      }
    }
  }
  if had_error {
    return ExitCode::from(2);
  }

  let (mut passed_files, mut rejected_files, mut total_rejects, mut total_warns) = (0, 0, 0, 0);
  for (_, r, _) in &reports {
    total_rejects += r.reject_count();
    total_warns += r.warn_count();
    if r.is_rejected(cli.deny_warnings) {
      rejected_files += 1;
    } else {
      passed_files += 1;
    }
  }

  if cli.json_out {
    let mut out = String::with_capacity(reports.len() * 1024);
    out.push('[');
    for (idx, (path, r, bundle)) in reports.iter().enumerate() {
      if idx > 0 {
        out.push(',');
      }
      out.push_str("{\"file\":");
      ptx_vet::report::json_escape_into(&mut out, path);
      if let Some(bundle) = bundle {
        out.push_str(",\"vet\":");
        r.write_json(&mut out, cli.deny_warnings);
        bundle.write_json_fields(&mut out, true);
      } else {
        out.push_str(",\"report\":");
        r.write_json(&mut out, cli.deny_warnings);
      }
      out.push('}');
    }
    out.push(']');
    println!("{out}");
  } else {
    for (idx, (path, r, bundle)) in reports.iter().enumerate() {
      if idx > 0 {
        println!();
      }
      println!("=== {path} ===");
      print!("{}", r.format_pretty(!cli.no_color, cli.deny_warnings));
      if let Some(bundle) = bundle {
        let extra = bundle.format_pretty(false);
        if !extra.is_empty() {
          println!();
          print!("{extra}");
        }
      }
    }
    println!(
      "\nSummary: {} file(s), {} passed, {} rejected ({} rejection(s), {} warning(s))",
      reports.len(),
      passed_files,
      rejected_files,
      total_rejects,
      total_warns
    );
  }
  if rejected_files > 0 { ExitCode::from(1) } else { ExitCode::SUCCESS }
}

fn main() -> ExitCode {
  let args: Vec<String> = env::args().skip(1).collect();
  let cli = match parse_cli(&args) {
    Ok(Some(c)) => c,
    Ok(None) => return ExitCode::SUCCESS,
    Err(code) => return code,
  };

  let mut metas = all_rule_metadata(&cli.opts.custom_rules);
  for m in &mut metas {
    if let Some(&sev) = cli.opts.severity_overrides.get(&m.id) {
      m.severity = sev;
    }
  }
  let valid_rules: BTreeSet<&str> = metas.iter().map(|m| m.id.as_str()).collect();
  if let Some(unknown) = cli
    .opts
    .allow_rules
    .iter()
    .chain(cli.opts.enable_rules.iter())
    .chain(cli.opts.only_rules.iter())
    .chain(cli.opts.severity_overrides.keys())
    .find(|id| !valid_rules.contains(id.as_str()))
  {
    eprintln!("error: unknown rule ID '{unknown}' (run --list-rules to see valid rule IDs)");
    return ExitCode::from(2);
  }

  if cli.exclusive == Some(ExclusiveMode::ListRules) {
    if cli.json_out {
      println!(
        "{}",
        json_array(&metas, |m| format!(
          "{{\"id\":{},\"severity\":{},\"tier\":{},\"min_sm\":{},\"summary\":{}}}",
          json_escape(&m.id),
          json_escape(m.severity.as_str()),
          json_escape(m.tier.as_str()),
          m.min_sm,
          json_escape(&m.summary)
        ))
      );
    } else {
      for m in &metas {
        let sev = match m.severity {
          Severity::Reject => "reject",
          Severity::Warn => "warn  ",
        };
        let sm = if m.min_sm > 0 { format!("sm>={:<3}", m.min_sm) } else { "any-sm ".into() };
        println!("{:<28} [{sev}] [{:<6}] [{sm}]  {}", m.id, m.tier.as_str(), m.summary);
      }
    }
    return ExitCode::SUCCESS;
  }

  if cli.input_paths.is_empty() && io::stdin().is_terminal() {
    print_usage();
    return ExitCode::from(2);
  }
  if cli.input_paths.len() > 1 && cli.input_paths.iter().any(|p| p == "-") {
    eprintln!("error: cannot combine stdin '-' with multiple input files");
    return ExitCode::from(2);
  }

  match &cli.exclusive {
    None if cli.run_vet => run_vet(&cli),
    None => run_reports(&cli),
    Some(ExclusiveMode::ListRules) => unreachable!(),
    Some(ExclusiveMode::AllocRegs) => {
      if cli.input_paths.len() > 1 {
        eprintln!("error: --alloc-regs expects a single input file or stdin '-'");
        return ExitCode::from(2);
      }
      let src = match read_single_input(cli.input_paths.first().map(String::as_str)) {
        Ok(s) => s,
        Err(msg) => {
          eprintln!("{msg}");
          return ExitCode::from(2);
        }
      };
      let res = match allocate_registers(&src) {
        Ok(r) => r,
        Err(e) => {
          eprintln!("error: {e}");
          return ExitCode::from(2);
        }
      };
      if res.kernels.is_empty() && parse_ptx_no_liveness(&src).map_or(true, |m| m.version.is_none()) {
        eprintln!("error: input contains no PTX directives or kernels");
        return ExitCode::from(2);
      }
      if cli.json_out {
        println!("{}", res.to_json());
      } else {
        print!("{}", res.output_ptx);
      }
      ExitCode::SUCCESS
    }
    Some(ExclusiveMode::DiffLayout(edited_path)) => {
      if cli.input_paths.len() > 1 {
        eprintln!("error: --diff-layout expects a single original input path");
        return ExitCode::from(2);
      }
      let orig_path = cli.input_paths.first().map(String::as_str);
      if edited_path == "-" && matches!(orig_path, None | Some("-")) {
        eprintln!("error: --diff-layout cannot read both files from stdin '-'");
        return ExitCode::from(2);
      }
      let orig_src = match read_single_input(orig_path) {
        Ok(s) => s,
        Err(msg) => {
          eprintln!("{msg}");
          return ExitCode::from(2);
        }
      };
      let edited_src = match read_single_input(Some(edited_path.as_str())) {
        Ok(s) => s,
        Err(msg) => {
          eprintln!("{msg}");
          return ExitCode::from(2);
        }
      };
      let diff = match diff_warp_layouts_jobs(&orig_src, &edited_src, cli.warp_id, cli.jobs) {
        Ok(d) => d,
        Err(e) => {
          eprintln!("error: {e}");
          return ExitCode::from(2);
        }
      };
      if cli.json_out {
        println!("{}", diff.to_json());
      } else {
        print!("{}", diff.format_pretty());
      }
      if diff.matched { ExitCode::SUCCESS } else { ExitCode::from(1) }
    }
  }
}
