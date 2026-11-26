use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::io::{self, IsTerminal, Read};
use std::process::ExitCode;

use ptx_vet::ir::Arch;
use ptx_vet::rules::custom::parse_rule_file;
use ptx_vet::rules::{Profile, Severity};
use ptx_vet::{all_rule_metadata, vet_ptx, VetOptions};

fn print_usage() {
  eprintln!(
    "ptx-vet - fast, opinionated PTX performance verifier for Mosaic GPU (Pallas) kernels\n\n\
     USAGE:\n  \
       ptx-vet [OPTIONS] <file.ptx | ->\n\n\
     OPTIONS:\n  \
       --arch <target>           Override SM arch or alias (e.g. a100, sm_80, ada, h100, sm_90a, b200, sm_100a, b300, rtx50, sm_120a, rubin, sm_130a)\n  \
       --profile <name>          Rule profile: default (core+ml), scientific (core only), memory (mem/pipe/reg), strict (all)\n  \
       --rules <file.toml>       Load declarative custom rules / [config] overrides without recompiling (repeatable)\n  \
       --allow <r1,r2,...>       Suppress specific rule IDs (comma-separated, repeatable)\n  \
       --enable <r1,r2,...>      Opt into specific strict/ml rule IDs (comma-separated, repeatable)\n  \
       --only <r1,r2,...>        Run only specified rule IDs (comma-separated, repeatable)\n  \
       --check-funcs             Also check non-.entry device .func bodies\n  \
       --deny-warnings           Exit non-zero on warnings as well as rejections\n  \
       --json                    Emit machine-readable JSON report\n  \
       --no-color                Disable ANSI colors\n  \
       --list-rules              Print all available rules (including loaded --rules) and exit\n  \
       -h, --help                Show this help"
  );
}

fn main() -> ExitCode {
  let args: Vec<String> = env::args().skip(1).collect();
  let mut opts = VetOptions::default();
  let mut input_path: Option<String> = None;
  let mut json_out = false;
  let mut deny_warnings = false;
  let mut list_rules = false;
  let mut no_color = !io::stdout().is_terminal();

  // Track CLI profile/allow/enable separately so CLI flags always take precedence over --rules [config].
  let mut cli_profile: Option<Profile> = None;
  let mut cli_allow: Vec<String> = Vec::new();
  let mut cli_enable: Vec<String> = Vec::new();
  let mut cli_only: Vec<String> = Vec::new();

  let mut i = 0;
  while i < args.len() {
    match args[i].as_str() {
      "-h" | "--help" => {
        print_usage();
        return ExitCode::SUCCESS;
      }
      "--list-rules" => list_rules = true,
      "--json" => json_out = true,
      "--deny-warnings" => deny_warnings = true,
      "--no-color" => no_color = true,
      "--check-funcs" => opts.check_device_funcs = true,
      "--arch" => {
        i += 1;
        let Some(val) = args.get(i) else {
          eprintln!("error: --arch requires a value (e.g. a100, h100, b200, rtx50, rubin, sm_90a)");
          return ExitCode::from(2);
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
        i += 1;
        let Some(val) = args.get(i) else {
          eprintln!("error: --profile requires a value (default, scientific, memory, strict)");
          return ExitCode::from(2);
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
        i += 1;
        let Some(path) = args.get(i) else {
          eprintln!("error: --rules requires a file path");
          return ExitCode::from(2);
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
        i += 1;
        let Some(val) = args.get(i) else {
          eprintln!("error: --allow requires a comma-separated list of rule IDs");
          return ExitCode::from(2);
        };
        cli_allow.extend(val.split(',').map(str::trim).filter(|s| !s.is_empty()).map(ToString::to_string));
      }
      "--enable" => {
        i += 1;
        let Some(val) = args.get(i) else {
          eprintln!("error: --enable requires a comma-separated list of rule IDs");
          return ExitCode::from(2);
        };
        cli_enable.extend(val.split(',').map(str::trim).filter(|s| !s.is_empty()).map(ToString::to_string));
      }
      "--only" => {
        i += 1;
        let Some(val) = args.get(i) else {
          eprintln!("error: --only requires a comma-separated list of rule IDs");
          return ExitCode::from(2);
        };
        cli_only.extend(val.split(',').map(str::trim).filter(|s| !s.is_empty()).map(ToString::to_string));
      }
      flag if flag.starts_with('-') && flag != "-" => {
        eprintln!("error: unknown option '{flag}'");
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

  if let Some(p) = cli_profile {
    opts.profile = p;
  }
  opts.allow_rules.extend(cli_allow);
  opts.enable_rules.extend(cli_enable);
  opts.only_rules.extend(cli_only);

  let metas = all_rule_metadata(&opts.custom_rules);
  if list_rules {
    for m in &metas {
      let sev = match m.severity {
        Severity::Reject => "reject",
        Severity::Warn => "warn  ",
      };
      let sm = if m.min_sm > 0 { format!("sm>={:<3}", m.min_sm) } else { "any-sm ".into() };
      println!("{:<28} [{sev}] [{:<6}] [{sm}]  {}", m.id, m.tier.as_str(), m.summary);
    }
    return ExitCode::SUCCESS;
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

  let report = match vet_ptx(&src, &opts) {
    Ok(r) => r,
    Err(e) => {
      eprintln!("error: {e}");
      return ExitCode::from(2);
    }
  };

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
