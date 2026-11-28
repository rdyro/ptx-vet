use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::io::{self, IsTerminal, Read};
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use ptx_vet::ir::Arch;
use ptx_vet::liveness_report::{analyze_reg_pressure, RegPressureReport};
use ptx_vet::parser::parse_ptx;
use ptx_vet::reg_alloc::allocate_registers;
use ptx_vet::report::{json_escape, VetReport};
use ptx_vet::rules::custom::parse_rule_file;
use ptx_vet::rules::{Profile, Severity};
use ptx_vet::stage_timeline::{analyze_stage_timeline, StageTimelineReport};
use ptx_vet::tc_layout::{analyze_tc_fragments, TcLayoutReport};
use ptx_vet::warp_sim::{analyze_warp_smem, diff_warp_layouts, WarpAnalysis};
use ptx_vet::{all_rule_metadata, vet_ptx, VetOptions};

fn print_usage() {
  eprintln!(
    "ptx-vet - fast, opinionated PTX performance & correctness verifier for Mosaic GPU (Pallas) kernels\n\n\
     USAGE:\n  \
       ptx-vet [OPTIONS] <file.ptx ... | ->\n  \
       ptx-vet --diff-layout <edited.ptx> [--warp <id>] <orig.ptx>\n\n\
     OPTIONS:\n  \
       --arch <target>           Override SM arch or alias (e.g. a100, sm_80, ada, h100, sm_90a, b200, sm_100a, b300, rtx50, sm_120a, rubin, sm_130a)\n  \
       --profile <name>          Rule profile: default (core+ml), scientific (core only), memory (mem/pipe/reg), strict (all)\n  \
       --rules <file.toml>       Load declarative custom rules / [config] overrides without recompiling (repeatable)\n  \
       --allow <r1,r2,...>       Suppress specific rule IDs (comma-separated, repeatable)\n  \
       --enable <r1,r2,...>      Opt into specific strict/ml rule IDs (comma-separated, repeatable)\n  \
       --only <r1,r2,...>        Run only specified rule IDs (comma-separated, repeatable)\n  \
       --ptxas                   Also run `ptxas -v` ground-truth pass (physical regs, real spills, SMEM, occupancy %)\n  \
       --reg-report              Print per-line live-register heatmap, peak hotspots, and occupancy cliff hints\n  \
       --alloc-regs              Graph-color named/scoped virtual registers into minimal compact PTX register pools\n  \
       --tc-report               Print symbolic Tensor Core ldmatrix/mma.sync/stmatrix fragment mapping report\n  \
       --stage-report            Print static SMEM cp.async/barrier stage-liveness timeline and ring race checks\n  \
       --warp-report             Print 32-lane SMEM bank-conflict and alignment simulation summary and exit\n  \
       --diff-layout <file.ptx>  Compare 32-lane MMA input & SMEM store layouts of <orig.ptx> against <file.ptx>\n  \
       --warp <id>               Warp ID to simulate for --warp-report and --diff-layout (default: 0)\n  \
       -j, --jobs <N>            Worker threads when vetting multiple files (default: CPU count)\n  \
       --check-funcs             Also check non-.entry device .func bodies\n  \
       --deny-warnings           Exit non-zero on warnings as well as rejections\n  \
       --json                    Emit machine-readable JSON report (also works with --list-rules, --warp-report, --diff-layout)\n  \
       --no-color                Disable ANSI colors\n  \
       --list-rules              Print all available rules (including loaded --rules) and exit\n  \
       -h, --help                Show this help"
  );
}

fn split_flag_value(args: &[String], i: usize) -> Option<(&str, Option<&str>)> {
  let arg = args.get(i)?.as_str();
  if arg.starts_with("--") && arg != "--" {
    if let Some((flag, val)) = arg.split_once('=') {
      return Some((flag, Some(val)));
    }
  }
  Some((arg, None))
}

fn take_value<'a>(
  args: &'a [String],
  i: &mut usize,
  inline: Option<&'a str>,
  flag: &str,
) -> Result<&'a str, ExitCode> {
  if let Some(v) = inline {
    return Ok(v);
  }
  *i += 1;
  args.get(*i).map(String::as_str).ok_or_else(|| {
    eprintln!("error: {flag} requires a value");
    ExitCode::from(2)
  })
}

enum CliRuleOp {
  Allow(String),
  Enable(String),
  Only(String),
}

fn parallel_map<T, R, F>(items: &[T], jobs: usize, f: F) -> Vec<R>
where
  T: Sync,
  R: Send,
  F: Fn(&T) -> R + Sync,
{
  let n = items.len();
  let n_threads = jobs.max(1).min(n.max(1));
  if n_threads <= 1 || n <= 1 {
    return items.iter().map(f).collect();
  }
  let next_idx = AtomicUsize::new(0);
  let results: Vec<Mutex<Option<R>>> = (0..n).map(|_| Mutex::new(None)).collect();
  std::thread::scope(|s| {
    for _ in 0..n_threads {
      s.spawn(|| loop {
        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
        if idx >= n {
          break;
        }
        let res = f(&items[idx]);
        *results[idx].lock().unwrap() = Some(res);
      });
    }
  });
  results.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect()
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

fn main() -> ExitCode {
  let args: Vec<String> = env::args().skip(1).collect();
  let mut opts = VetOptions::default();
  let mut input_paths: Vec<String> = Vec::new();
  let mut json_out = false;
  let mut deny_warnings = false;
  let mut list_rules = false;
  let mut reg_report = false;
  let mut alloc_regs = false;
  let mut tc_report = false;
  let mut stage_report = false;
  let mut warp_report = false;
  let mut diff_layout_path: Option<String> = None;
  let mut warp_id: u32 = 0;
  let mut jobs: usize = std::thread::available_parallelism().map_or(1, usize::from);
  let mut no_color = !io::stdout().is_terminal() || env::var_os("NO_COLOR").is_some();

  let mut cli_profile: Option<Profile> = None;
  let mut cli_rule_ops: Vec<CliRuleOp> = Vec::new();
  let mut saw_cli_only = false;
  let mut end_of_opts = false;

  let mut i = 0;
  while i < args.len() {
    if end_of_opts {
      input_paths.push(args[i].clone());
      i += 1;
      continue;
    }
    let Some((flag, inline_val)) = split_flag_value(&args, i) else {
      break;
    };
    let reject_val = |flag: &str, v: Option<&str>| -> Result<(), ExitCode> {
      if let Some(val) = v {
        eprintln!("error: flag '{flag}' does not take a value (got '={val}')");
        return Err(ExitCode::from(2));
      }
      Ok(())
    };
    let parse_id_list = |flag: &str, val: &str| -> Result<Vec<String>, ExitCode> {
      let raw: Vec<&str> = val.split(',').map(str::trim).collect();
      if raw.is_empty() || raw.iter().any(|s| s.is_empty()) {
        eprintln!("error: {flag} requires non-empty comma-separated rule IDs");
        return Err(ExitCode::from(2));
      }
      Ok(raw.into_iter().map(ToString::to_string).collect())
    };
    match flag {
      "--" => end_of_opts = true,
      "-h" | "--help" => {
        if let Err(code) = reject_val(flag, inline_val) {
          return code;
        }
        print_usage();
        return ExitCode::SUCCESS;
      }
      "--list-rules" => {
        if let Err(code) = reject_val(flag, inline_val) {
          return code;
        }
        list_rules = true;
      }
      "--json" => {
        if let Err(code) = reject_val(flag, inline_val) {
          return code;
        }
        json_out = true;
      }
      "--deny-warnings" => {
        if let Err(code) = reject_val(flag, inline_val) {
          return code;
        }
        deny_warnings = true;
      }
      "--no-color" => {
        if let Err(code) = reject_val(flag, inline_val) {
          return code;
        }
        no_color = true;
      }
      "--check-funcs" => {
        if let Err(code) = reject_val(flag, inline_val) {
          return code;
        }
        opts.check_device_funcs = true;
      }
      "--ptxas" => {
        if let Err(code) = reject_val(flag, inline_val) {
          return code;
        }
        opts.run_ptxas = true;
      }
      "--reg-report" => {
        if let Err(code) = reject_val(flag, inline_val) {
          return code;
        }
        reg_report = true;
      }
      "--alloc-regs" => {
        if let Err(code) = reject_val(flag, inline_val) {
          return code;
        }
        alloc_regs = true;
      }
      "--tc-report" => {
        if let Err(code) = reject_val(flag, inline_val) {
          return code;
        }
        tc_report = true;
      }
      "--stage-report" => {
        if let Err(code) = reject_val(flag, inline_val) {
          return code;
        }
        stage_report = true;
      }
      "--warp-report" => {
        if let Err(code) = reject_val(flag, inline_val) {
          return code;
        }
        warp_report = true;
      }
      "--diff-layout" => {
        let path = match take_value(&args, &mut i, inline_val, "--diff-layout") {
          Ok(v) => v,
          Err(code) => return code,
        };
        diff_layout_path = Some(path.to_string());
      }
      "--warp" => {
        let val = match take_value(&args, &mut i, inline_val, "--warp") {
          Ok(v) => v,
          Err(code) => return code,
        };
        match val.parse::<u32>() {
          Ok(w) => warp_id = w,
          Err(_) => {
            eprintln!("error: invalid --warp value '{val}' (expected non-negative integer)");
            return ExitCode::from(2);
          }
        }
      }
      "-j" | "--jobs" => {
        let val = match take_value(&args, &mut i, inline_val, flag) {
          Ok(v) => v,
          Err(code) => return code,
        };
        match val.parse::<usize>().ok().filter(|&n| n >= 1) {
          Some(n) => jobs = n,
          None => {
            eprintln!("error: invalid {flag} value '{val}' (expected integer >= 1)");
            return ExitCode::from(2);
          }
        }
      }
      "--arch" => {
        let val = match take_value(&args, &mut i, inline_val, "--arch") {
          Ok(v) => v,
          Err(code) => return code,
        };
        match Arch::parse(val) {
          Some(a) => opts.arch_override = Some(a),
          None => {
            eprintln!("error: invalid --arch value '{val}' (expected e.g. sm_80, sm_90a, sm_100a, sm_120a, sm_130a, a100, h100, b200, rubin)");
            return ExitCode::from(2);
          }
        }
      }
      "--profile" => {
        let val = match take_value(&args, &mut i, inline_val, "--profile") {
          Ok(v) => v,
          Err(code) => return code,
        };
        match Profile::parse(val) {
          Some(p) => cli_profile = Some(p),
          None => {
            eprintln!("error: invalid --profile '{val}' (expected default, scientific, memory, or strict)");
            return ExitCode::from(2);
          }
        }
      }
      "--rules" => {
        let path = match take_value(&args, &mut i, inline_val, "--rules") {
          Ok(v) => v,
          Err(code) => return code,
        };
        let text = match fs::read_to_string(path) {
          Ok(t) => t,
          Err(e) => {
            eprintln!("error reading rules file '{path}': {e}");
            return ExitCode::from(2);
          }
        };
        match parse_rule_file(&text) {
          Ok(loaded) => opts.apply_rule_file(loaded),
          Err(e) => {
            eprintln!("error in rules file '{path}': {e}");
            return ExitCode::from(2);
          }
        }
      }
      "--allow" => {
        let val = match take_value(&args, &mut i, inline_val, "--allow") {
          Ok(v) => v,
          Err(code) => return code,
        };
        match parse_id_list("--allow", val) {
          Ok(ids) => cli_rule_ops.extend(ids.into_iter().map(CliRuleOp::Allow)),
          Err(code) => return code,
        }
      }
      "--enable" => {
        let val = match take_value(&args, &mut i, inline_val, "--enable") {
          Ok(v) => v,
          Err(code) => return code,
        };
        match parse_id_list("--enable", val) {
          Ok(ids) => cli_rule_ops.extend(ids.into_iter().map(CliRuleOp::Enable)),
          Err(code) => return code,
        }
      }
      "--only" => {
        let val = match take_value(&args, &mut i, inline_val, "--only") {
          Ok(v) => v,
          Err(code) => return code,
        };
        saw_cli_only = true;
        match parse_id_list("--only", val) {
          Ok(ids) => cli_rule_ops.extend(ids.into_iter().map(CliRuleOp::Only)),
          Err(code) => return code,
        }
      }
      other if other.starts_with('-') && other != "-" => {
        eprintln!("error: unknown option '{other}'");
        print_usage();
        return ExitCode::from(2);
      }
      path => input_paths.push(path.to_string()),
    }
    i += 1;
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
    return ExitCode::from(2);
  }

  if let Err(msg) = opts.validate_custom_rules() {
    eprintln!("error: {msg}");
    return ExitCode::from(2);
  }

  let mut metas = all_rule_metadata(&opts.custom_rules);
  for m in &mut metas {
    if let Some(&sev) = opts.severity_overrides.get(&m.id) {
      m.severity = sev;
    }
  }
  let valid_rules: BTreeSet<&str> = metas.iter().map(|m| m.id.as_str()).collect();
  if let Some(unknown) = opts
    .allow_rules
    .iter()
    .chain(opts.enable_rules.iter())
    .chain(opts.only_rules.iter())
    .chain(opts.severity_overrides.keys())
    .find(|id| !valid_rules.contains(id.as_str()))
  {
    eprintln!("error: unknown rule ID '{unknown}' (run --list-rules to see valid rule IDs)");
    return ExitCode::from(2);
  }

  if list_rules {
    if json_out {
      let mut s = String::from("[");
      for (idx, m) in metas.iter().enumerate() {
        if idx > 0 {
          s.push(',');
        }
        s.push_str(&format!(
          "{{\"id\":{},\"severity\":{},\"tier\":{},\"min_sm\":{},\"summary\":{}}}",
          json_escape(&m.id),
          json_escape(m.severity.as_str()),
          json_escape(m.tier.as_str()),
          m.min_sm,
          json_escape(&m.summary)
        ));
      }
      s.push(']');
      println!("{s}");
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

  if input_paths.is_empty() && io::stdin().is_terminal() {
    print_usage();
    return ExitCode::from(2);
  }

  let report_modes = usize::from(diff_layout_path.is_some())
    + usize::from(warp_report)
    + usize::from(reg_report)
    + usize::from(alloc_regs)
    + usize::from(tc_report)
    + usize::from(stage_report);
  if report_modes > 1 {
    eprintln!("error: --diff-layout, --warp-report, --reg-report, --alloc-regs, --tc-report, and --stage-report are mutually exclusive");
    return ExitCode::from(2);
  }

  if input_paths.len() > 1 && input_paths.iter().any(|p| p == "-") {
    eprintln!("error: cannot combine stdin '-' with multiple input files");
    return ExitCode::from(2);
  }

  if stage_report {
    if input_paths.len() <= 1 {
      let src = match read_single_input(input_paths.first().map(String::as_str)) {
        Ok(s) => s,
        Err(msg) => {
          eprintln!("{msg}");
          return ExitCode::from(2);
        }
      };
      let module = match parse_ptx(&src) {
        Ok(m) => m,
        Err(e) => {
          eprintln!("error: {e}");
          return ExitCode::from(2);
        }
      };
      if module.kernels.is_empty() && module.version.is_none() {
        eprintln!("error: input contains no PTX directives or kernels");
        return ExitCode::from(2);
      }
      let reports: Vec<StageTimelineReport> = module
        .kernels
        .iter()
        .filter(|k| k.is_entry || opts.check_device_funcs)
        .map(analyze_stage_timeline)
        .collect();
      if json_out {
        let mut s = String::from("[");
        for (idx, r) in reports.iter().enumerate() {
          if idx > 0 {
            s.push(',');
          }
          s.push_str(&r.to_json());
        }
        s.push(']');
        println!("{s}");
      } else {
        for r in &reports {
          print!("{}", r.format_pretty());
        }
      }
      return ExitCode::SUCCESS;
    }

    let results: Vec<Result<(String, Vec<StageTimelineReport>), String>> =
      parallel_map(&input_paths, jobs, |path| {
        let src = fs::read_to_string(path).map_err(|e| format!("error reading '{path}': {e}"))?;
        let module = parse_ptx(&src).map_err(|e| format!("error in '{path}': {e}"))?;
        if module.kernels.is_empty() && module.version.is_none() {
          return Err(format!("error in '{path}': input contains no PTX directives or kernels"));
        }
        let reps = module
          .kernels
          .iter()
          .filter(|k| k.is_entry || opts.check_device_funcs)
          .map(analyze_stage_timeline)
          .collect();
        Ok((path.clone(), reps))
      });
    let mut all_ok = Vec::with_capacity(results.len());
    for res in results {
      match res {
        Ok(pair) => all_ok.push(pair),
        Err(msg) => {
          eprintln!("{msg}");
          return ExitCode::from(2);
        }
      }
    }
    if json_out {
      let mut s = String::from("[");
      for (idx, (path, reps)) in all_ok.iter().enumerate() {
        if idx > 0 {
          s.push(',');
        }
        s.push_str(&format!("{{\"file\":{},\"kernels\":[", json_escape(path)));
        for (kidx, r) in reps.iter().enumerate() {
          if kidx > 0 {
            s.push(',');
          }
          s.push_str(&r.to_json());
        }
        s.push_str("]}");
      }
      s.push(']');
      println!("{s}");
    } else {
      for (path, reps) in &all_ok {
        println!("=== {path} ===");
        for r in reps {
          print!("{}", r.format_pretty());
        }
      }
    }
    return ExitCode::SUCCESS;
  }

  if tc_report {
    if input_paths.len() <= 1 {
      let src = match read_single_input(input_paths.first().map(String::as_str)) {
        Ok(s) => s,
        Err(msg) => {
          eprintln!("{msg}");
          return ExitCode::from(2);
        }
      };
      let module = match parse_ptx(&src) {
        Ok(m) => m,
        Err(e) => {
          eprintln!("error: {e}");
          return ExitCode::from(2);
        }
      };
      if module.kernels.is_empty() && module.version.is_none() {
        eprintln!("error: input contains no PTX directives or kernels");
        return ExitCode::from(2);
      }
      let reports: Vec<TcLayoutReport> = module
        .kernels
        .iter()
        .filter(|k| k.is_entry || opts.check_device_funcs)
        .map(|k| analyze_tc_fragments(k, warp_id))
        .collect();
      if json_out {
        let mut s = String::from("[");
        for (idx, r) in reports.iter().enumerate() {
          if idx > 0 {
            s.push(',');
          }
          s.push_str(&r.to_json());
        }
        s.push(']');
        println!("{s}");
      } else {
        for r in &reports {
          print!("{}", r.format_pretty());
        }
      }
      return ExitCode::SUCCESS;
    }

    let results: Vec<Result<(String, Vec<TcLayoutReport>), String>> =
      parallel_map(&input_paths, jobs, |path| {
        let src = fs::read_to_string(path).map_err(|e| format!("error reading '{path}': {e}"))?;
        let module = parse_ptx(&src).map_err(|e| format!("error in '{path}': {e}"))?;
        if module.kernels.is_empty() && module.version.is_none() {
          return Err(format!("error in '{path}': input contains no PTX directives or kernels"));
        }
        let reps = module
          .kernels
          .iter()
          .filter(|k| k.is_entry || opts.check_device_funcs)
          .map(|k| analyze_tc_fragments(k, warp_id))
          .collect();
        Ok((path.clone(), reps))
      });
    let mut all_ok = Vec::with_capacity(results.len());
    for res in results {
      match res {
        Ok(pair) => all_ok.push(pair),
        Err(msg) => {
          eprintln!("{msg}");
          return ExitCode::from(2);
        }
      }
    }
    if json_out {
      let mut s = String::from("[");
      for (idx, (path, reps)) in all_ok.iter().enumerate() {
        if idx > 0 {
          s.push(',');
        }
        s.push_str(&format!("{{\"file\":{},\"kernels\":[", json_escape(path)));
        for (kidx, r) in reps.iter().enumerate() {
          if kidx > 0 {
            s.push(',');
          }
          s.push_str(&r.to_json());
        }
        s.push_str("]}");
      }
      s.push(']');
      println!("{s}");
    } else {
      for (path, reps) in &all_ok {
        println!("=== {path} ===");
        for r in reps {
          print!("{}", r.format_pretty());
        }
      }
    }
    return ExitCode::SUCCESS;
  }

  if alloc_regs {
    if input_paths.len() > 1 {
      eprintln!("error: --alloc-regs expects a single input file or stdin '-'");
      return ExitCode::from(2);
    }
    let src = match read_single_input(input_paths.first().map(String::as_str)) {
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
    if json_out {
      println!("{}", res.to_json());
    } else {
      print!("{}", res.output_ptx);
    }
    return ExitCode::SUCCESS;
  }

  if reg_report {
    if input_paths.len() <= 1 {
      let src = match read_single_input(input_paths.first().map(String::as_str)) {
        Ok(s) => s,
        Err(msg) => {
          eprintln!("{msg}");
          return ExitCode::from(2);
        }
      };
      let module = match parse_ptx(&src) {
        Ok(m) => m,
        Err(e) => {
          eprintln!("error: {e}");
          return ExitCode::from(2);
        }
      };
      if module.kernels.is_empty() && module.version.is_none() {
        eprintln!("error: input contains no PTX directives or kernels");
        return ExitCode::from(2);
      }
      let arch = opts.arch_override.unwrap_or(module.arch);
      let reports: Vec<RegPressureReport> = module
        .kernels
        .iter()
        .filter(|k| k.is_entry || opts.check_device_funcs)
        .map(|k| analyze_reg_pressure(k, arch))
        .collect();
      if json_out {
        let mut s = String::from("[");
        for (idx, r) in reports.iter().enumerate() {
          if idx > 0 {
            s.push(',');
          }
          s.push_str(&r.to_json());
        }
        s.push(']');
        println!("{s}");
      } else {
        for r in &reports {
          print!("{}", r.format_pretty());
        }
      }
      return ExitCode::SUCCESS;
    }

    let results: Vec<Result<(String, Vec<RegPressureReport>), String>> =
      parallel_map(&input_paths, jobs, |path| {
        let src = fs::read_to_string(path).map_err(|e| format!("error reading '{path}': {e}"))?;
        let module = parse_ptx(&src).map_err(|e| format!("error in '{path}': {e}"))?;
        if module.kernels.is_empty() && module.version.is_none() {
          return Err(format!("error in '{path}': input contains no PTX directives or kernels"));
        }
        let arch = opts.arch_override.unwrap_or(module.arch);
        let reps = module
          .kernels
          .iter()
          .filter(|k| k.is_entry || opts.check_device_funcs)
          .map(|k| analyze_reg_pressure(k, arch))
          .collect();
        Ok((path.clone(), reps))
      });
    let mut all_ok = Vec::with_capacity(results.len());
    for res in results {
      match res {
        Ok(pair) => all_ok.push(pair),
        Err(msg) => {
          eprintln!("{msg}");
          return ExitCode::from(2);
        }
      }
    }
    if json_out {
      let mut s = String::from("[");
      for (idx, (path, reps)) in all_ok.iter().enumerate() {
        if idx > 0 {
          s.push(',');
        }
        s.push_str(&format!("{{\"file\":{},\"kernels\":[", json_escape(path)));
        for (kidx, r) in reps.iter().enumerate() {
          if kidx > 0 {
            s.push(',');
          }
          s.push_str(&r.to_json());
        }
        s.push_str("]}");
      }
      s.push(']');
      println!("{s}");
    } else {
      for (path, reps) in &all_ok {
        println!("=== {path} ===");
        for r in reps {
          print!("{}", r.format_pretty());
        }
      }
    }
    return ExitCode::SUCCESS;
  }

  if let Some(edited_path) = diff_layout_path {
    if input_paths.len() > 1 {
      eprintln!("error: --diff-layout expects a single original input path");
      return ExitCode::from(2);
    }
    let orig_src = match read_single_input(input_paths.first().map(String::as_str)) {
      Ok(s) => s,
      Err(msg) => {
        eprintln!("{msg}");
        return ExitCode::from(2);
      }
    };
    let edited_src = match fs::read_to_string(&edited_path) {
      Ok(s) => s,
      Err(e) => {
        eprintln!("error reading '{edited_path}': {e}");
        return ExitCode::from(2);
      }
    };
    let diff = match diff_warp_layouts(&orig_src, &edited_src, warp_id) {
      Ok(d) => d,
      Err(e) => {
        eprintln!("error: {e}");
        return ExitCode::from(2);
      }
    };
    if json_out {
      println!("{}", diff.to_json());
    } else {
      print!("{}", diff.format_pretty());
    }
    return if diff.matched { ExitCode::SUCCESS } else { ExitCode::from(1) };
  }

  if warp_report {
    if input_paths.len() <= 1 {
      let src = match read_single_input(input_paths.first().map(String::as_str)) {
        Ok(s) => s,
        Err(msg) => {
          eprintln!("{msg}");
          return ExitCode::from(2);
        }
      };
      let module = match parse_ptx(&src) {
        Ok(m) => m,
        Err(e) => {
          eprintln!("error: {e}");
          return ExitCode::from(2);
        }
      };
      if module.kernels.is_empty() && module.version.is_none() {
        eprintln!("error: input contains no PTX directives or kernels");
        return ExitCode::from(2);
      }
      let reports: Vec<_> = module
        .kernels
        .iter()
        .filter(|k| k.is_entry || opts.check_device_funcs)
        .map(|k| analyze_warp_smem(k, warp_id))
        .collect();
      if json_out {
        let mut s = String::from("[");
        for (idx, r) in reports.iter().enumerate() {
          if idx > 0 {
            s.push(',');
          }
          s.push_str(&r.to_json());
        }
        s.push(']');
        println!("{s}");
      } else {
        for r in &reports {
          print!("{}", r.format_pretty());
        }
      }
      return ExitCode::SUCCESS;
    }

    let results: Vec<Result<(String, Vec<WarpAnalysis>), String>> = parallel_map(&input_paths, jobs, |path| {
      let src = fs::read_to_string(path).map_err(|e| format!("error reading '{path}': {e}"))?;
      let module = parse_ptx(&src).map_err(|e| format!("error in '{path}': {e}"))?;
      if module.kernels.is_empty() && module.version.is_none() {
        return Err(format!("error in '{path}': input contains no PTX directives or kernels"));
      }
      let reps = module
        .kernels
        .iter()
        .filter(|k| k.is_entry || opts.check_device_funcs)
        .map(|k| analyze_warp_smem(k, warp_id))
        .collect();
      Ok((path.clone(), reps))
    });
    let mut all_ok = Vec::with_capacity(results.len());
    for res in results {
      match res {
        Ok(pair) => all_ok.push(pair),
        Err(msg) => {
          eprintln!("{msg}");
          return ExitCode::from(2);
        }
      }
    }
    if json_out {
      let mut s = String::from("[");
      for (idx, (path, reps)) in all_ok.iter().enumerate() {
        if idx > 0 {
          s.push(',');
        }
        s.push_str(&format!("{{\"file\":{},\"kernels\":[", json_escape(path)));
        for (kidx, r) in reps.iter().enumerate() {
          if kidx > 0 {
            s.push(',');
          }
          s.push_str(&r.to_json());
        }
        s.push_str("]}");
      }
      s.push(']');
      println!("{s}");
    } else {
      for (path, reps) in &all_ok {
        println!("=== {path} ===");
        for r in reps {
          print!("{}", r.format_pretty());
        }
      }
    }
    return ExitCode::SUCCESS;
  }

  // Single-file (or stdin) mode preserves exact existing stdout & JSON schema.
  if input_paths.len() <= 1 {
    let src = match read_single_input(input_paths.first().map(String::as_str)) {
      Ok(s) => s,
      Err(msg) => {
        eprintln!("{msg}");
        return ExitCode::from(2);
      }
    };
    let report = match vet_ptx(&src, &opts) {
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
    if json_out {
      println!("{}", report.to_json(deny_warnings));
    } else {
      print!("{}", report.format_pretty(!no_color, deny_warnings));
    }
    return if report.is_rejected(deny_warnings) { ExitCode::from(1) } else { ExitCode::SUCCESS };
  }

  // Multi-file parallel mode using zero-dep `std::thread::scope`.
  let results: Vec<Result<(String, VetReport), String>> = parallel_map(&input_paths, jobs, |path| {
    let src = fs::read_to_string(path).map_err(|e| format!("error reading '{path}': {e}"))?;
    let report = vet_ptx(&src, &opts).map_err(|e| format!("error in '{path}': {e}"))?;
    if report.kernels.is_empty() && report.ptx_version.is_none() {
      return Err(format!("error in '{path}': input contains no PTX directives or kernels"));
    }
    Ok((path.clone(), report))
  });

  let mut reports: Vec<(String, VetReport)> = Vec::with_capacity(results.len());
  let mut had_error = false;
  for res in results {
    match res {
      Ok(pair) => reports.push(pair),
      Err(msg) => {
        eprintln!("{msg}");
        had_error = true;
      }
    }
  }
  if had_error {
    return ExitCode::from(2);
  }

  let mut any_rejected = false;
  let mut passed_files = 0usize;
  let mut rejected_files = 0usize;
  let mut total_rejects = 0usize;
  let mut total_warns = 0usize;
  for (_, r) in &reports {
    total_rejects += r.reject_count();
    total_warns += r.warn_count();
    if r.is_rejected(deny_warnings) {
      any_rejected = true;
      rejected_files += 1;
    } else {
      passed_files += 1;
    }
  }

  if json_out {
    let mut s = String::from("[");
    for (idx, (path, r)) in reports.iter().enumerate() {
      if idx > 0 {
        s.push(',');
      }
      s.push_str(&format!("{{\"file\":{},\"report\":{}}}", json_escape(path), r.to_json(deny_warnings)));
    }
    s.push(']');
    println!("{s}");
  } else {
    for (idx, (path, r)) in reports.iter().enumerate() {
      if idx > 0 {
        println!();
      }
      println!("=== {path} ===");
      print!("{}", r.format_pretty(!no_color, deny_warnings));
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

  if any_rejected { ExitCode::from(1) } else { ExitCode::SUCCESS }
}
