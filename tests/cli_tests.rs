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

  // CLI --only must override [config] allow from a --rules file
  let tmp_rules = std::env::temp_dir().join("ptx_vet_cli_prec_test.toml");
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
}
