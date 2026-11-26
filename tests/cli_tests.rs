use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

fn bin_path() -> &'static str {
  env!("CARGO_BIN_EXE_ptx-vet")
}

fn run_cli(args: &[&str], stdin_data: Option<&str>) -> (i32, String, String) {
  let mut cmd = Command::new(bin_path());
  cmd.args(args).stdout(Stdio::piped()).stderr(Stdio::piped());
  if stdin_data.is_some() {
    cmd.stdin(Stdio::piped());
  } else {
    cmd.stdin(Stdio::null());
  }
  let mut child = cmd.spawn().expect("failed to spawn ptx-vet");
  if let Some(data) = stdin_data {
    child.stdin.as_mut().unwrap().write_all(data.as_bytes()).unwrap();
  }
  let out = child.wait_with_output().unwrap();
  (
    out.status.code().unwrap_or(-1),
    String::from_utf8_lossy(&out.stdout).into_owned(),
    String::from_utf8_lossy(&out.stderr).into_owned(),
  )
}

#[test]
fn cli_flags_exit_codes_and_precedence() {
  // --list-rules --json returns valid JSON array of rules
  let (rc, stdout, _) = run_cli(&["--list-rules", "--json"], None);
  assert_eq!(rc, 0);
  assert!(stdout.trim_start().starts_with('[') && stdout.contains("\"id\":\"local-mem-spill\""));

  // Boolean flag with =false must error with exit 2 (not silently enable)
  let (rc, _, stderr) = run_cli(&["--json=false", "-"], Some(""));
  assert_eq!(rc, 2);
  assert!(stderr.contains("does not take a value"));

  // Empty --only "" must error with exit 2
  let (rc, _, _) = run_cli(&["--only", "", "-"], Some(""));
  assert_eq!(rc, 2);

  // Empty / non-PTX stdin must exit 2 (not silent PASS)
  let (rc, _, _) = run_cli(&["-"], Some("// just a comment\n"));
  assert_eq!(rc, 2);

  // Passing PTX example exits 0; failing PTX example exits 1
  let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
  let pass_file = root.join("examples/ptx/pass_hopper_wgmma_tma.ptx");
  let fail_file = root.join("examples/ptx/fail_unpipelined_hopper_wgmma.ptx");
  let (rc, stdout, _) = run_cli(&["--no-color", pass_file.to_str().unwrap()], None);
  assert_eq!(rc, 0, "stdout: {stdout}");
  assert!(stdout.contains("PASS"));

  let (rc, stdout, _) = run_cli(&["--json", fail_file.to_str().unwrap()], None);
  assert_eq!(rc, 1, "stdout: {stdout}");
  assert!(stdout.contains("\"rejected\":true"));

  // CLI --only must override [config] allow from a --rules file (use PID-scoped temp file)
  let tmp_rules = std::env::temp_dir().join(format!("ptx_vet_cli_prec_{}.toml", std::process::id()));
  std::fs::write(&tmp_rules, "[config]\nallow = [\"accidental-fp64\"]\n").unwrap();
  let (rc, stdout, _) = run_cli(
    &[
      "--rules",
      tmp_rules.to_str().unwrap(),
      "--only=accidental-fp64",
      "--json",
      fail_file.to_str().unwrap(),
    ],
    None,
  );
  let _ = std::fs::remove_file(&tmp_rules);
  assert_eq!(rc, 1, "CLI --only must override [config] allow; stdout={stdout}");
  assert!(stdout.contains("\"rule_id\":\"accidental-fp64\""));

  // Left-to-right CLI rule precedence: --allow X --enable X re-enables X
  let (rc, stdout, _) = run_cli(
    &[
      "--allow",
      "accidental-fp64",
      "--enable",
      "accidental-fp64",
      "--json",
      fail_file.to_str().unwrap(),
    ],
    None,
  );
  assert_eq!(rc, 1);
  assert!(stdout.contains("\"rule_id\":\"accidental-fp64\""));

  // --only X --allow X must exit 2 instead of silently running 0 rules and returning PASS
  let (rc, _, stderr) = run_cli(
    &["--only", "accidental-fp64", "--allow", "accidental-fp64", fail_file.to_str().unwrap()],
    None,
  );
  assert_eq!(rc, 2);
  assert!(stderr.contains("0 rules"));

  // --deny-warnings turns a warning-only kernel from exit 0 to exit 1
  let warn_file = root.join("examples/ptx/fail_subtle_div_missing_ftz.ptx");
  let (rc_ok, _, _) = run_cli(&["--no-color", warn_file.to_str().unwrap()], None);
  assert_eq!(rc_ok, 0);
  let (rc_deny, _, _) = run_cli(&["--no-color", "--deny-warnings", warn_file.to_str().unwrap()], None);
  assert_eq!(rc_deny, 1);

  // --check-funcs inspects .func bodies; without it, prints a note that .func was skipped
  let func_only = ".version 8.5\n.target sm_90\n.address_size 64\n.func helper() { .local .b8 spill[16]; st.local.b8 [spill], %r0; ret; }\n";
  let (rc_skip, stdout_skip, _) = run_cli(&["--no-color", "-"], Some(func_only));
  assert_eq!(rc_skip, 0);
  assert!(stdout_skip.contains("skipped; pass --check-funcs"));
  let (rc_chk, stdout_chk, _) = run_cli(&["--no-color", "--check-funcs", "-"], Some(func_only));
  assert_eq!(rc_chk, 1);
  assert!(stdout_chk.contains("local-mem-spill"));

  // rules/example.toml parses cleanly and shows effective min_sm in --list-rules
  let example_toml = root.join("rules/example.toml");
  let (rc_list, stdout_list, _) = run_cli(&["--rules", example_toml.to_str().unwrap(), "--list-rules"], None);
  assert_eq!(rc_list, 0);
  assert!(stdout_list.contains("require-tmem-on-blackwell-dc-gemm"));
  assert!(stdout_list.contains("sm>=100"));

  // Unknown rule ID and empty comma segments exit 2
  let (rc_unk, _, _) = run_cli(&["--allow", "does-not-exist", pass_file.to_str().unwrap()], None);
  assert_eq!(rc_unk, 2);
  let (rc_empty_seg, _, _) = run_cli(&["--allow", "accidental-fp64,,", pass_file.to_str().unwrap()], None);
  assert_eq!(rc_empty_seg, 2);

  // End-of-options `--` works cleanly
  let (rc_sep, _, _) = run_cli(&["--no-color", "--", pass_file.to_str().unwrap()], None);
  assert_eq!(rc_sep, 0);
}
