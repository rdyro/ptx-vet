use std::env;
use std::fs;
use std::io::{self, IsTerminal, Read};
use std::process::ExitCode;

use ptx_vet::ir::Arch;
use ptx_vet::rules::Severity;
use ptx_vet::{all_rule_metadata, vet_ptx, VetOptions};

fn print_usage() {
  eprintln!(
    "ptx-vet - fast, opinionated PTX performance verifier for Mosaic GPU (Pallas) kernels\n\n\
     USAGE:\n  \
       ptx-vet [OPTIONS] <file.ptx | ->\n\n\
     OPTIONS:\n  \
       --arch <sm_XX[a]>         Override target SM architecture (e.g. sm_80, sm_90a, sm_100a, sm_120a)\n  \
       --allow <r1,r2,...>       Suppress specific rule IDs (comma-separated, repeatable)\n  \
       --only <r1,r2,...>        Run only specified rule IDs (comma-separated, repeatable)\n  \
       --check-funcs             Also check non-.entry device .func bodies\n  \
       --deny-warnings           Exit non-zero on warnings as well as rejections\n  \
       --json                    Emit machine-readable JSON report\n  \
       --no-color                Disable ANSI colors\n  \
       --list-rules              Print all available rules and exit\n  \
       -h, --help                Show this help"
  );
}

fn main() -> ExitCode {
  let args: Vec<String> = env::args().skip(1).collect();
  let mut opts = VetOptions::default();
  let mut input_path: Option<String> = None;
  let mut json_out = false;
  let mut deny_warnings = false;
  let mut no_color = !io::stdout().is_terminal();

  let mut i = 0;
  while i < args.len() {
    match args[i].as_str() {
      "-h" | "--help" => {
        print_usage();
        return ExitCode::SUCCESS;
      }
      "--list-rules" => {
        for (id, sev, summary) in all_rule_metadata() {
          let tag = match sev {
            Severity::Reject => "reject",
            Severity::Warn => "warn  ",
          };
          println!("{id:<28} [{tag}]  {summary}");
        }
        return ExitCode::SUCCESS;
      }
      "--json" => json_out = true,
      "--deny-warnings" => deny_warnings = true,
      "--no-color" => no_color = true,
      "--check-funcs" => opts.check_device_funcs = true,
      "--arch" => {
        i += 1;
        let Some(val) = args.get(i) else {
          eprintln!("error: --arch requires a value (e.g. sm_90a)");
          return ExitCode::from(2);
        };
        match Arch::parse(val) {
          Some(a) => opts.arch_override = Some(a),
          None => {
            eprintln!("error: invalid --arch value '{val}' (expected e.g. sm_80, sm_90a, sm_100a, sm_120a)");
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
        for r in val.split(',').map(str::trim).filter(|s| !s.is_empty()) {
          opts.allow_rules.insert(r.to_string());
        }
      }
      "--only" => {
        i += 1;
        let Some(val) = args.get(i) else {
          eprintln!("error: --only requires a comma-separated list of rule IDs");
          return ExitCode::from(2);
        };
        for r in val.split(',').map(str::trim).filter(|s| !s.is_empty()) {
          opts.only_rules.insert(r.to_string());
        }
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

  let valid_rules: std::collections::BTreeSet<&'static str> =
    all_rule_metadata().into_iter().map(|(id, _, _)| id).collect();
  if let Some(unknown) = opts
    .allow_rules
    .iter()
    .chain(opts.only_rules.iter())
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
