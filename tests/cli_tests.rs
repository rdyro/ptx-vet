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

  // --warp-report and --diff-layout CLI modes (text and JSON, match exit 0 and mismatch exit 1)
  let ptx_a = ".version 8.5\n.target sm_90\n.address_size 64\n.visible .entry k() {\n  .shared .align 128 .b8 buf[512];\n  .reg .b64 %rd<3>;\n  .reg .b32 %r<8>;\n  cvta.to.shared.u64 %rd0, buf;\n  mov.u32 %r0, %laneid;\n  shl.b32 %r1, %r0, 2;\n  cvt.u64.u32 %rd1, %r1;\n  add.u64 %rd2, %rd0, %rd1;\n  ld.shared.b32 %r2, [%rd2];\n  mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%r4,%r5,%r6,%r7}, {%r2,%r2,%r2,%r2}, {%r2,%r2}, {%r0,%r0,%r0,%r0};\n  ret;\n}\n";
  let ptx_b = ptx_a.replace("[%rd2]", "[%rd2+4]");
  let tmp_a = std::env::temp_dir().join(format!("ptx_vet_cli_wa_{}.ptx", std::process::id()));
  let tmp_b = std::env::temp_dir().join(format!("ptx_vet_cli_wb_{}.ptx", std::process::id()));
  std::fs::write(&tmp_a, ptx_a).unwrap();
  std::fs::write(&tmp_b, &ptx_b).unwrap();

  let (rc_wr, out_wr, _) = run_cli(&["--warp-report", tmp_a.to_str().unwrap()], None);
  assert_eq!(rc_wr, 0, "warp-report stdout={out_wr}");
  assert!(out_wr.contains("Warp sim [k]"));

  let (rc_wr_j, out_wr_j, _) = run_cli(&["--warp-report", "--json", tmp_a.to_str().unwrap()], None);
  assert_eq!(rc_wr_j, 0);
  assert!(out_wr_j.contains("\"max_bank_ways\":1"));

  let (rc_dm, out_dm, _) = run_cli(&["--diff-layout", tmp_a.to_str().unwrap(), tmp_a.to_str().unwrap()], None);
  assert_eq!(rc_dm, 0, "diff match stdout={out_dm}");
  assert!(out_dm.contains("LAYOUT MATCH"));

  let (rc_dx, out_dx, _) = run_cli(&["--diff-layout", tmp_b.to_str().unwrap(), "--json", tmp_a.to_str().unwrap()], None);
  assert_eq!(rc_dx, 1, "diff mismatch stdout={out_dx}");
  assert!(out_dx.contains("\"matched\":false"));

  // --warp-report on non-PTX input exits 2; mutually exclusive --warp-report + --diff-layout exits 2
  let (rc_garbage, _, _) = run_cli(&["--warp-report", "-"], Some("// not ptx\n"));
  assert_eq!(rc_garbage, 2);
  let (rc_alloc_empty, _, _) = run_cli(&["--alloc-regs", "-"], Some("// not ptx\n"));
  assert_eq!(rc_alloc_empty, 2);
  let (rc_mutex, _, _) = run_cli(&["--warp-report", "--diff-layout", tmp_a.to_str().unwrap(), tmp_a.to_str().unwrap()], None);
  assert_eq!(rc_mutex, 2);
  let (rc_ptxas_alloc, _, _) = run_cli(&["--ptxas", "--alloc-regs", tmp_a.to_str().unwrap()], None);
  assert_eq!(rc_ptxas_alloc, 2);
  let (rc_deny_list, _, _) = run_cli(&["--deny-warnings", "--list-rules"], None);
  assert_eq!(rc_deny_list, 2);
  let (rc_only_en, _, _) = run_cli(&["--only", "local-mem-spill", "--enable", "accidental-fp64", tmp_a.to_str().unwrap()], None);
  assert_eq!(rc_only_en, 2);

  // Composable CLI modes: --deny-warnings / --ptxas combined with --*-report flags.
  let (rc_comb_txt, out_comb_txt, err_comb_txt) =
    run_cli(&["--no-color", "--deny-warnings", "--warp-report", "--stage-report", pass_file.to_str().unwrap()], None);
  assert_eq!(rc_comb_txt, 0, "stderr={err_comb_txt}\nstdout={out_comb_txt}");
  assert!(out_comb_txt.contains("PASS"), "stdout={out_comb_txt}");
  assert!(out_comb_txt.contains("Warp sim ["), "stdout={out_comb_txt}");
  assert!(out_comb_txt.contains("stage-report ["), "stdout={out_comb_txt}");

  // Combined JSON must emit a single valid JSON object (not concatenated documents).
  let (rc_comb_j, out_comb_j, err_comb_j) = run_cli(
    &[
      "--deny-warnings",
      "--warp-report",
      "--stage-report",
      "--reg-report",
      "--tc-report",
      "--json",
      pass_file.to_str().unwrap(),
    ],
    None,
  );
  assert_eq!(rc_comb_j, 0, "stderr={err_comb_j}\nstdout={out_comb_j}");
  let trimmed = out_comb_j.trim();
  assert!(trimmed.starts_with("{\"vet\":{") && trimmed.ends_with('}'), "stdout={out_comb_j}");
  assert!(!trimmed.contains("}\n{"), "must not emit concatenated JSON docs: {out_comb_j}");
  for key in ["\"reg_report\":[", "\"tc_report\":[", "\"stage_report\":[", "\"warp_report\":["] {
    assert!(trimmed.contains(key), "missing {key} in combined JSON: {out_comb_j}");
  }

  // Combined --deny-warnings + --warp-report preserves vetting exit code 1 on warning-only kernel.
  let (rc_comb_warn, out_comb_warn, _) =
    run_cli(&["--no-color", "--deny-warnings", "--warp-report", warn_file.to_str().unwrap()], None);
  assert_eq!(rc_comb_warn, 1, "stdout={out_comb_warn}");
  assert!(out_comb_warn.contains("Warp sim ["), "stdout={out_comb_warn}");

  // Standalone multi-report (--warp-report --stage-report) without --ptxas/--deny-warnings emits single JSON object.
  let (rc_multi_rep, out_multi_rep, _) =
    run_cli(&["--warp-report", "--stage-report", "--json", pass_file.to_str().unwrap()], None);
  assert_eq!(rc_multi_rep, 0, "stdout={out_multi_rep}");
  assert!(
    out_multi_rep.trim().starts_with('{')
      && out_multi_rep.contains("\"stage_report\":[")
      && out_multi_rep.contains("\"warp_report\":["),
    "stdout={out_multi_rep}"
  );

  // Config-only --rules file (no [[rule]] entries) combined with --warp-report still triggers vetting.
  let tmp_rules = std::env::temp_dir().join(format!("ptx_vet_cfg_only_{}.toml", std::process::id()));
  std::fs::write(&tmp_rules, "[config]\nprofile = \"strict\"\n").unwrap();
  let (rc_rules_warp, out_rules_warp, err_rules_warp) = run_cli(
    &["--no-color", "--rules", tmp_rules.to_str().unwrap(), "--warp-report", "--json", warn_file.to_str().unwrap()],
    None,
  );
  let _ = std::fs::remove_file(&tmp_rules);
  assert_eq!(rc_rules_warp, 0, "stderr={err_rules_warp}\nstdout={out_rules_warp}");
  assert!(
    out_rules_warp.trim().starts_with("{\"vet\":{") && out_rules_warp.contains("\"warp_report\":["),
    "stdout={out_rules_warp}"
  );

  // Live --ptxas + --warp-report / --stage-report when ptxas is available on PATH or CUDA dir.
  let has_ptxas = std::env::var_os("PTXAS").is_some_and(|p| std::path::Path::new(&p).is_file())
    || std::path::Path::new("/usr/local/cuda/bin/ptxas").exists()
    || Command::new("ptxas").arg("--version").output().is_ok_and(|o| o.status.success());
  if has_ptxas {
    let ptxas_ok = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry ptxas_combo(.param .u64 out_p)
.reqntid 128, 1, 1
{
  .shared .align 128 .b8 buf[512];
  .reg .b32 %r<4>;
  .reg .b64 %rd<3>;
  ld.param.u64 %rd0, [out_p];
  mov.u32 %r0, %laneid;
  shl.b32 %r1, %r0, 2;
  mov.u32 %r2, buf;
  add.u32 %r2, %r2, %r1;
  st.shared.b32 [%r2], %r0;
  bar.sync 0;
  ld.shared.b32 %r3, [%r2];
  st.global.u32 [%rd0], %r3;
  ret;
}
"#;
    let (rc_pw, out_pw, err_pw) = run_cli(&["--no-color", "--ptxas", "--warp-report", "--stage-report", "-"], Some(ptxas_ok));
    assert_eq!(rc_pw, 0, "stderr={err_pw}\nstdout={out_pw}");
    assert!(out_pw.contains("ptxas:"), "stdout={out_pw}");
    assert!(out_pw.contains("Warp sim [ptxas_combo]"), "stdout={out_pw}");
    assert!(out_pw.contains("stage-report [ptxas_combo]"), "stdout={out_pw}");

    let (rc_pwj, out_pwj, err_pwj) = run_cli(&["--ptxas", "--warp-report", "--json", "-"], Some(ptxas_ok));
    assert_eq!(rc_pwj, 0, "stderr={err_pwj}\nstdout={out_pwj}");
    let tj = out_pwj.trim();
    assert!(
      tj.starts_with("{\"vet\":{") && tj.contains("\"ptxas\":{") && tj.contains("\"warp_report\":[") && tj.ends_with('}'),
      "stdout={out_pwj}"
    );
  }
  let (rc_j4, _, _) = run_cli(&["-j4", "--no-color", pass_file.to_str().unwrap()], None);
  assert_eq!(rc_j4, 0);
  let (rc_diff_stdin, out_diff_stdin, _) = run_cli(&["--diff-layout", "-", tmp_a.to_str().unwrap()], Some(ptx_a));
  assert_eq!(rc_diff_stdin, 0, "diff-layout stdin stdout={out_diff_stdin}");
  assert!(out_diff_stdin.contains("LAYOUT MATCH"));
  let (rc_ver, out_ver, _) = run_cli(&["--version"], None);
  assert_eq!(rc_ver, 0);
  assert_eq!(out_ver.trim(), concat!("ptx-vet ", env!("CARGO_PKG_VERSION")));
  let (rc_ver_s, out_ver_s, _) = run_cli(&["-V"], None);
  assert_eq!(rc_ver_s, 0);
  assert_eq!(out_ver_s.trim(), concat!("ptx-vet ", env!("CARGO_PKG_VERSION")));

  let (rc_dd_eq, _, _) = run_cli(&["--=foo", pass_file.to_str().unwrap()], None);
  assert_eq!(rc_dd_eq, 2);

  let _ = std::fs::remove_file(&tmp_a);
  let _ = std::fs::remove_file(&tmp_b);
}
