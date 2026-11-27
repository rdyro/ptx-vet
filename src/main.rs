use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::io::{self, IsTerminal, Read};
use std::process::ExitCode;

use ptx_vet::ir::Arch;
use ptx_vet::parser::parse_ptx;
use ptx_vet::report::json_escape;
use ptx_vet::rules::custom::parse_rule_file;
use ptx_vet::rules::{Profile, Severity};
use ptx_vet::warp_sim::{analyze_warp_smem, diff_warp_layouts};
use ptx_vet::{all_rule_metadata, vet_ptx, VetOptions};

fn print_usage() {
  eprintln!(
    "ptx-vet - fast, opinionated PTX performance & correctness verifier for Mosaic GPU (Pallas) kernels\n\n\
     USAGE:\n  \
       ptx-vet [OPTIONS] <file.ptx | ->\n  \
       ptx-vet --diff-layout <edited.ptx> <orig.ptx>\n\n\
     OPTIONS:\n  \
       --arch <target>           Override SM arch or alias (e.g. a100, sm_80, ada, h100, sm_90a, b200, sm_100a, b300, rtx50, sm_120a, rubin, sm_130a)\n  \
       --profile <name>          Rule profile: default (core+ml), scientific (core only), memory (mem/pipe/reg), strict (all)\n  \
       --rules <file.toml>       Load declarative custom rules / [config] overrides without recompiling (repeatable)\n  \
       --allow <r1,r2,...>       Suppress specific rule IDs (comma-separated, repeatable)\n  \
       --enable <r1,r2,...>      Opt into specific strict/ml rule IDs (comma-separated, repeatable)\n  \
       --only <r1,r2,...>        Run only specified rule IDs (comma-separated, repeatable)\n  \
       --warp-report             Print 32-lane SMEM bank-conflict and alignment simulation summary and exit\n  \
       --diff-layout <file.ptx>  Compare 32-lane MMA input & SMEM store layouts of <orig.ptx> against <file.ptx>\n  \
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

fn main() -> ExitCode {
  let args: Vec<String> = env::args().skip(1).collect();
  let mut opts = VetOptions::default();
  let mut input_path: Option<String> = None;
  let mut json_out = false;
  let mut deny_warnings = false;
  let mut list_rules = false;
  let mut warp_report = false;
  let mut diff_layout_path: Option<String> = None;
  let mut no_color = !io::stdout().is_terminal() || env::var_os("NO_COLOR").is_some();

  let mut cli_profile: Option<Profile> = None;
  let mut cli_rule_ops: Vec<CliRuleOp> = Vec::new();
  let mut saw_cli_only = false;
  let mut end_of_opts = false;

  let mut i = 0;
  while i < args.len() {
    if end_of_opts {
      let path = args[i].as_str();
      if input_path.is_some() {
        eprintln!("error: expected a single input path, got extra '{path}'");
        return ExitCode::from(2);
      }
      input_path = Some(path.to_string());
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
      "--" => {
        end_of_opts = true;
      }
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
      path => {
        if input_path.is_some() {
          eprintln!("error: expected a single input path, got extra '{path}'");
          return ExitCode::from(2);
        }
        input_path = Some(path.to_string());
      }
    }
    i += 1;
  }

  // CLI flags always take precedence over [config] from --rules files, applied left-to-right.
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

  if input_path.is_none() && io::stdin().is_terminal() {
    print_usage();
    return ExitCode::from(2);
  }

  let src = match input_path.as_deref() {
    None | Some("-") => {
      let mut buf = String::new();
      if let Err(e) = io::stdin().read_to_string(&mut buf) {
        eprintln!("error reading stdin: {e}");
        return ExitCode::from(2);
      }
      buf
    }
    Some(path) => match fs::read_to_string(path) {
      Ok(s) => s,
      Err(e) => {
        eprintln!("error reading '{path}': {e}");
        return ExitCode::from(2);
      }
    },
  };

  if diff_layout_path.is_some() && warp_report {
    eprintln!("error: --diff-layout and --warp-report are mutually exclusive");
    return ExitCode::from(2);
  }

  if let Some(edited_path) = diff_layout_path {
    let edited_src = match fs::read_to_string(&edited_path) {
      Ok(s) => s,
      Err(e) => {
        eprintln!("error reading '{edited_path}': {e}");
        return ExitCode::from(2);
      }
    };
    let diff = match diff_warp_layouts(&src, &edited_src, 0) {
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
      .map(|k| analyze_warp_smem(k, 0))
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

  if report.is_rejected(deny_warnings) {
    ExitCode::from(1)
  } else {
    ExitCode::SUCCESS
  }
}
