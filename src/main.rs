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
       --json                    Emit machine-readable JSON report (also works with --list-rules)\n  \
       --no-color                Disable ANSI colors\n  \
       --list-rules              Print all available rules (including loaded --rules) and exit\n  \
       -h, --help                Show this help"
  );
}

fn split_flag_value<'a>(args: &'a [String], i: &mut usize) -> Option<(&'a str, Option<&'a str>)> {
  let arg = args.get(*i)?.as_str();
  if arg.starts_with("--") {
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

fn json_escape(v: &str) -> String {
  let mut out = String::with_capacity(v.len() + 2);
  out.push('"');
  for ch in v.chars() {
    match ch {
      '"' => out.push_str("\\\""),
      '\\' => out.push_str("\\\\"),
      '\n' => out.push_str("\\n"),
      '\r' => out.push_str("\\r"),
      '\t' => out.push_str("\\t"),
      c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
      c => out.push(c),
    }
  }
  out.push('"');
  out
}

fn main() -> ExitCode {
  let args: Vec<String> = env::args().skip(1).collect();
  let mut opts = VetOptions::default();
  let mut input_path: Option<String> = None;
  let mut json_out = false;
  let mut deny_warnings = false;
  let mut list_rules = false;
  let mut no_color = !io::stdout().is_terminal();

  let mut cli_profile: Option<Profile> = None;
  let mut cli_allow: Vec<String> = Vec::new();
  let mut cli_enable: Vec<String> = Vec::new();
  let mut cli_only: Vec<String> = Vec::new();

  let mut i = 0;
  while let Some((flag, inline_val)) = split_flag_value(&args, &mut i) {
    let reject_val = |flag: &str, v: Option<&str>| -> Result<(), ExitCode> {
      if let Some(val) = v {
        eprintln!("error: flag '{flag}' does not take a value (got '={val}')");
        return Err(ExitCode::from(2));
      }
      Ok(())
    };
    let parse_id_list = |flag: &str, val: &str| -> Result<Vec<String>, ExitCode> {
      let ids: Vec<String> =
        val.split(',').map(str::trim).filter(|s| !s.is_empty()).map(ToString::to_string).collect();
      if ids.is_empty() {
        eprintln!("error: {flag} requires at least one non-empty rule ID");
        return Err(ExitCode::from(2));
      }
      Ok(ids)
    };
    match flag {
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
          Ok(ids) => cli_allow.extend(ids),
          Err(code) => return code,
        }
      }
      "--enable" => {
        let val = match take_value(&args, &mut i, inline_val, "--enable") {
          Ok(v) => v,
          Err(code) => return code,
        };
        match parse_id_list("--enable", val) {
          Ok(ids) => cli_enable.extend(ids),
          Err(code) => return code,
        }
      }
      "--only" => {
        let val = match take_value(&args, &mut i, inline_val, "--only") {
          Ok(v) => v,
          Err(code) => return code,
        };
        match parse_id_list("--only", val) {
          Ok(ids) => cli_only.extend(ids),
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

  // CLI flags always take precedence over [config] from --rules files.
  if let Some(p) = cli_profile {
    opts.profile = p;
  }
  for id in cli_enable {
    opts.allow_rules.remove(&id);
    opts.enable_rules.insert(id);
  }
  for id in cli_only {
    opts.allow_rules.remove(&id);
    opts.only_rules.insert(id);
  }
  for id in cli_allow {
    opts.enable_rules.remove(&id);
    opts.allow_rules.insert(id);
  }

  if let Err(msg) = opts.validate_custom_rules() {
    eprintln!("error: {msg}");
    return ExitCode::from(2);
  }

  let metas = all_rule_metadata(&opts.custom_rules);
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
