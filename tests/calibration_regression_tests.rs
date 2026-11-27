use ptx_vet::rules::custom::parse_rule_file;
use ptx_vet::rules::Severity;
use ptx_vet::{vet_ptx, VetOptions};

fn rule_ids(src: &str, opts: &VetOptions) -> Vec<(String, Severity)> {
  let report = vet_ptx(src, opts).expect("PTX should parse cleanly");
  report.findings.into_iter().map(|f| (f.rule_id, f.severity)).collect()
}

fn has_rule(src: &str, id: &str) -> bool {
  rule_ids(src, &VetOptions::default()).iter().any(|(r, _)| r == id)
}

#[test]
fn audit_rules_1d_rmsnorm_tcgen05_st_wgmma_cfg_and_tma_prologue_loop() {
  let rmsnorm = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry rmsnorm_1d(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<8>;
  .reg .b64 %rd<2>;
  mov.u32 %r4, 0;
$L__norm:
  ld.global.v4.b32 {%r0, %r1, %r2, %r3}, [%rd0];
  fma.rn.bf16x2 %r5, %r0, %r0, %r5;
  fma.rn.bf16x2 %r6, %r1, %r1, %r6;
  fma.rn.bf16x2 %r7, %r2, %r2, %r7;
  fma.rn.bf16x2 %r5, %r3, %r3, %r5;
  add.s32 %r4, %r4, 1;
  setp.lt.s32 %p0, %r4, 32;
  @%p0 bra $L__norm;
  ret;
}
"#;
  let rep_norm = vet_ptx(rmsnorm, &VetOptions::default()).unwrap();
  assert!(
    !rep_norm.findings.iter().any(|f| f.rule_id == "f32-fma-loop-missed-tc"),
    "1D RMSNorm should not trigger missed-TC: {:?}",
    rep_norm.findings
  );

  let bad_wait_st = r#"
.version 9.1
.target sm_100a
.address_size 64
.visible .entry bad_tmem_waits(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .b32 %r<8>;
  tcgen05.st.sync.aligned.32x32b.x4.b32 [%r2], {%r4, %r5, %r6, %r7};
  tcgen05.wait::st.sync.aligned;
  tcgen05.ld.sync.aligned.32x32b.x4.b32 {%r4, %r5, %r6, %r7}, [%r2];
  ret;
}
"#;
  assert!(has_rule(bad_wait_st, "tcgen05-sync-hazard"));

  let missing_wait_st = r#"
.version 9.1
.target sm_100a
.address_size 64
.visible .entry missing_st_wait(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .b32 %r<8>;
  tcgen05.st.sync.aligned.32x32b.x4.b32 [%r2], {%r4, %r5, %r6, %r7};
  ret;
}
"#;
  assert!(has_rule(missing_wait_st, "tcgen05-sync-hazard"));

  let fa_bad_kv = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry fa_bad_kv(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<3>;
  .reg .b32 %r<12>;
  .reg .b64 %rd<4>;
  cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%r1], [%rd0, {%r2, %r3}], [%r4];
$L__wq:
  mbarrier.try_wait.parity.shared::cta.b64 %p0, [%r4], 0;
  @!%p0 bra $L__wq;
  mov.u32 %r0, 0;
$L__kv:
  cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%r5], [%rd1, {%r2, %r3}], [%r6];
$L__wk:
  mbarrier.try_wait.parity.shared::cta.b64 %p1, [%r6], %r7;
  @!%p1 bra $L__wk;
  add.s32 %r0, %r0, 1;
  setp.lt.s32 %p2, %r0, 16;
  @%p2 bra $L__kv;
  ret;
}
"#;
  assert!(has_rule(fa_bad_kv, "unpipelined-tma-loop"));

  let prologue_loop_ok = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry prologue_loop_tma(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<3>;
  .reg .b32 %r<12>;
  .reg .b64 %rd<4>;
  mov.u32 %r0, 0;
$L__pro:
  cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%r1], [%rd0, {%r2, %r3}], [%r4];
  add.s32 %r0, %r0, 1;
  setp.lt.s32 %p0, %r0, 3;
  @%p0 bra $L__pro;
  mov.u32 %r0, 0;
$L__main:
$L__w:
  mbarrier.try_wait.parity.shared::cta.b64 %p1, [%r4], %r7;
  @!%p1 bra $L__w;
  cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%r1], [%rd0, {%r2, %r3}], [%r4];
  add.s32 %r0, %r0, 1;
  setp.lt.s32 %p2, %r0, 32;
  @%p2 bra $L__main;
  ret;
}
"#;
  assert!(!has_rule(prologue_loop_ok, "unpipelined-tma-loop"));

  let bad_minncta = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry bad_occ(.param .u64 p) .reqntid 256, 1, 1 .minnctapersm 2 .maxnreg 160 {
  ret;
}
"#;
  assert!(has_rule(bad_minncta, "register-pressure-cliff"));

  let bad_setmaxnreg = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry bad_setreg(.param .u64 p) .reqntid 256, 1, 1 {
  setmaxnreg.inc.sync.aligned.u32 264;
  ret;
}
"#;
  assert!(has_rule(bad_setmaxnreg, "register-pressure-cliff"));

  for bad_toml in [
    "[[rule]]\nid = \"e\"\nopcode = []\nmin_loop_depth = 1\nwhy = \"w\"\n",
    "[[rule]]\nid = \"d\"\nopcode = \"wgmma.mma_async\"\nwhy = \"w\"\n",
    "[[rule]]\nid = \"m\"\nmods_all = [\".f32\"]\nwhy = \"w\"\n",
    "[[rule]]\nid = \"o\"\noperand_contains = \"\"\nwhy = \"w\"\n",
    "[[rule]]\nid = \"q\"\nopcode = \"ld\"\nmin_sm = \"90\"\nwhy = \"w\"\n",
    "[[rule]]\nid = \"u\"\nopcode = \"ld\"\nwhy = \"bad\\xescape\"\n",
  ] {
    assert!(parse_rule_file(bad_toml).is_err(), "expected schema error for:\n{bad_toml}");
  }

  let named_bars = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry named_bar(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<4>;
  mov.u32 %r0, 0;
$L__b:
  bar.sync 1, 128;
  ld.shared.v4.b32 {%r1, %r2, %r3, %r0}, [%r1];
  bar.sync 2, 128;
  st.shared.v4.b32 [%r1], {%r1, %r2, %r3, %r0};
  bar.sync 3, 128;
  add.s32 %r0, %r0, 1;
  setp.lt.s32 %p0, %r0, 8;
  @%p0 bra $L__b;
  ret;
}
"#;
  assert!(has_rule(named_bars, "excessive-bar-sync"));
}

#[test]
fn tokamax_calibrations_setmaxnreg_256_elect_tcgen05_commit_and_prologue_dup_bar() {
  let valid_256 = r#"
.version 9.1
.target sm_100a
.address_size 64
.visible .entry ok_setreg(.param .u64 p) .reqntid 256, 1, 1 {
  setmaxnreg.inc.sync.aligned.u32 256;
  ret;
}
"#;
  assert!(
    vet_ptx(valid_256, &VetOptions::default()).unwrap().findings.is_empty(),
    "setmaxnreg.inc 256 must be accepted"
  );

  let elect_commit = r#"
.version 9.1
.target sm_100a
.address_size 64
.visible .entry elect_tcgen05(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<3>;
  .reg .b32 %r<12>;
  .reg .b64 %rd<6>;
  tcgen05.mma.cta_group::1.kind::f16 [%r2], %rd1, %rd2, %r3, %p1;
  @!%p2 bra $L__skip_commit;
  tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%rd4];
$L__skip_commit:
$L__w:
  mbarrier.try_wait.parity.shared.b64 %p0, [%r7], %r8, %r9;
  @!%p0 bra $L__w;
  tcgen05.ld.sync.aligned.32x32b.x4.b32 {%r4, %r5, %r6, %r10}, [%r2];
  tcgen05.wait::ld.sync.aligned;
  ret;
}
"#;
  let rep_elect = vet_ptx(elect_commit, &VetOptions::default()).unwrap();
  assert!(
    rep_elect.findings.is_empty(),
    "elect.sync-branched tcgen05.commit should pass cleanly: {:?}",
    rep_elect.findings
  );

  let prologue_dup = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry pro_bar(.param .u64 p) .maxntid 128, 1, 1 {
  bar.sync 0;
  bar.sync 0;
  ret;
}
"#;
  let rep_bar = vet_ptx(prologue_dup, &VetOptions::default()).unwrap();
  assert_eq!(rep_bar.findings.len(), 1);
  assert_eq!(rep_bar.findings[0].rule_id, "excessive-bar-sync");
  assert_eq!(rep_bar.findings[0].severity, Severity::Warn);

  let epi_tmem_ld = r#"
.version 9.1
.target sm_100a
.address_size 64
.visible .entry epi_ld(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .b32 %r<12>;
  tcgen05.ld.sync.aligned.32x32b.x4.b32 {%r4, %r5, %r6, %r7}, [%r2];
  tcgen05.wait::ld.sync.aligned;
  tcgen05.fence::before_thread_sync;
  tcgen05.ld.sync.aligned.32x32b.x4.b32 {%r8, %r9, %r10, %r11}, [%r2];
  ret;
}
"#;
  assert!(
    vet_ptx(epi_tmem_ld, &VetOptions::default()).unwrap().findings.is_empty(),
    "epilogue tcgen05.ld after waited loop ld should pass cleanly"
  );

  let bad_release_ld = r#"
.version 9.1
.target sm_100a
.address_size 64
.visible .entry bad_rel_ld(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .b32 %r<12>;
  tcgen05.ld.sync.aligned.32x32b.x4.b32 {%r4, %r5, %r6, %r7}, [%r2];
  tcgen05.wait::ld.sync.aligned;
  tcgen05.ld.sync.aligned.32x32b.x4.b32 {%r8, %r9, %r10, %r11}, [%r2];
  tcgen05.fence::before_thread_sync;
  ret;
}
"#;
  assert!(has_rule(bad_release_ld, "tcgen05-sync-hazard"));
}

#[test]
fn code_rigor_r1_regressions_tcgen05_wait_st_rmsnorm_bf16_spin_tma_setmaxnreg_dec_and_trap() {
  let bare_wait_st = r#"
.version 9.1
.target sm_100a
.address_size 64
.visible .entry bare_ld_wait_st(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .b32 %r<12>;
  tcgen05.ld.sync.aligned.32x32b.x4.b32 {%r4, %r5, %r6, %r7}, [%r2];
  tcgen05.wait::ld.sync.aligned;
  tcgen05.ld.sync.aligned.32x32b.x4.b32 {%r8, %r9, %r10, %r11}, [%r2];
  tcgen05.wait::st.sync.aligned;
  tcgen05.fence::before_thread_sync;
  ret;
}
"#;
  assert!(has_rule(bare_wait_st, "tcgen05-sync-hazard"));

  let rmw_tmem = r#"
.version 9.1
.target sm_100a
.address_size 64
.visible .entry rmw_tmem_ok(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .b32 %r<12>;
  tcgen05.ld.sync.aligned.32x32b.x4.b32 {%r4, %r5, %r6, %r7}, [%r2];
  tcgen05.wait::ld.sync.aligned;
  tcgen05.ld.sync.aligned.32x32b.x4.b32 {%r8, %r9, %r10, %r11}, [%r2];
  tcgen05.st.sync.aligned.32x32b.x4.b32 [%r2], {%r8, %r9, %r10, %r11};
  tcgen05.wait::st.sync.aligned;
  tcgen05.fence::before_thread_sync;
  ret;
}
"#;
  assert!(vet_ptx(rmw_tmem, &VetOptions::default()).unwrap().findings.is_empty());

  let bf16_rmsnorm = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry rmsnorm_bf16(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b16 %rs<10>;
  .reg .b32 %r<8>;
  .reg .f32 %f<12>;
  .reg .b64 %rd<4>;
$L__loop:
  ld.global.v4.b32 {%r1, %r2, %r3, %r4}, [%rd1];
  cvt.f32.bf16 %f1, %rs1;
  cvt.f32.bf16 %f2, %rs2;
  fma.rn.f32 %f0, %f1, %f1, %f0;
  fma.rn.f32 %f0, %f2, %f2, %f0;
  fma.rn.f32 %f0, %f3, %f3, %f0;
  fma.rn.f32 %f0, %f4, %f4, %f0;
  fma.rn.f32 %f0, %f5, %f5, %f0;
  fma.rn.f32 %f0, %f6, %f6, %f0;
  fma.rn.f32 %f0, %f7, %f7, %f0;
  fma.rn.f32 %f0, %f8, %f8, %f0;
  @%p1 bra $L__loop;
  ret;
}
"#;
  assert!(
    vet_ptx(bf16_rmsnorm, &VetOptions::default()).unwrap().findings.is_empty(),
    "1D BF16 RMSNorm should not trigger f32-fma-loop-missed-tc"
  );

  let tma_redef_spin = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry tma_redef(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<3>;
  .reg .b32 %r<10>;
  .reg .b64 %rd<4>;
$L__k:
  cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%r1], [%rd1, {%r2, %r3}], [%r7];
  add.u32 %r7, %r7, 8;
$L__wait:
  mbarrier.try_wait.parity.shared.b64 %p0, [%r7], %r8, %r9;
  @!%p0 bra $L__wait;
  @%p1 bra $L__k;
  ret;
}
"#;
  assert!(!has_rule(tma_redef_spin, "unpipelined-tma-loop"));

  let tma_mov_spin = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry tma_mov(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<3>;
  .reg .b32 %r<11>;
  .reg .b64 %rd<4>;
$L__k:
  cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%r1], [%rd1, {%r2, %r3}], [%r7];
  mov.u32 %r10, %r7;
$L__wait:
  mbarrier.try_wait.parity.shared.b64 %p0, [%r10], %r8, %r9;
  @!%p0 bra $L__wait;
  @%p1 bra $L__k;
  ret;
}
"#;
  assert!(has_rule(tma_mov_spin, "unpipelined-tma-loop"));

  let bad_dec = r#"
.version 9.1
.target sm_100a
.address_size 64
.visible .entry bad_setreg_dec(.param .u64 p) .reqntid 256, 1, 1 {
  setmaxnreg.dec.sync.aligned.u32 16;
  ret;
}
"#;
  assert!(has_rule(bad_dec, "register-pressure-cliff"));

  let fp64_mixed = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry fp64_line(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .f32 %f<4>;
  .reg .f64 %fd<4>;
  cvt.f64.f32 %fd0, %f0;
$L__lp:
  mul.f64 %fd1, %fd0, %fd0;
  @%p1 bra $L__lp;
  ret;
}
"#;
  let rep_fp64 = vet_ptx(fp64_mixed, &VetOptions::default()).unwrap();
  assert_eq!(rep_fp64.findings.len(), 1);
  assert_eq!(rep_fp64.findings[0].severity, Severity::Reject);
  assert!(rep_fp64.findings[0].instruction.starts_with("mul.f64"));

  let wgmma_trap = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry wgmma_with_trap(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<3>;
  .reg .f32 %f<4>;
  .reg .b64 %rd<4>;
  wgmma.fence.sync.aligned;
  wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%f0, %f1}, %rd0, %rd1, 1, 1, 1, 0, 0;
  @%p2 bra $L__trap;
  wgmma.commit_group.sync.aligned;
  wgmma.wait_group.sync.aligned 0;
  ret;
$L__trap:
  trap;
}
"#;
  assert!(
    vet_ptx(wgmma_trap, &VetOptions::default()).unwrap().findings.is_empty(),
    "assertion trap branch must not trigger wgmma-sync-hazard"
  );
}

#[test]
fn code_rigor_r2_regressions_warn_shadowing_pure_rmw_f16_parens_and_tma_alias_kill() {
  let nested_narrow_smem = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry outer_warn_inner_rej(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<3>;
  .reg .b32 %r<8>;
$L__outer:
  st.shared.b32 [%r0], %r1;
  st.shared.b32 [%r0+4], %r2;
  st.shared.b32 [%r0+8], %r3;
  st.shared.b32 [%r0+12], %r4;
$L__inner:
  st.shared.b32 [%r0+16], %r1;
  st.shared.b32 [%r0+20], %r2;
  @%p1 bra $L__inner;
  @%p2 bra $L__outer;
  ret;
}
"#;
  let rep_smem = vet_ptx(nested_narrow_smem, &VetOptions::default()).unwrap();
  let smem_f = rep_smem.findings.iter().find(|f| f.rule_id == "narrow-smem-store").unwrap();
  assert_eq!(smem_f.severity, Severity::Reject);

  let two_then_three_bars = r#"
.version 8.0
.target sm_80
.address_size 64
.visible .entry bars_order(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<3>;
  .reg .b32 %r<4>;
$L__lp1:
  bar.sync 0;
  ld.shared.v4.b32 {%r0, %r1, %r2, %r3}, [%r0];
  bar.sync 0;
  @%p1 bra $L__lp1;
$L__lp2:
  bar.sync 0;
  ld.shared.v4.b32 {%r0, %r1, %r2, %r3}, [%r0];
  bar.sync 0;
  ld.shared.v4.b32 {%r0, %r1, %r2, %r3}, [%r0];
  bar.sync 0;
  @%p2 bra $L__lp2;
  ret;
}
"#;
  let rep_bars = vet_ptx(two_then_three_bars, &VetOptions::default()).unwrap();
  let bar_f = rep_bars.findings.iter().find(|f| f.rule_id == "excessive-bar-sync").unwrap();
  assert_eq!(bar_f.severity, Severity::Reject);

  let pure_rmw = r#"
.version 9.1
.target sm_100a
.address_size 64
.visible .entry pure_rmw_tmem(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .b32 %r<8>;
  tcgen05.ld.sync.aligned.32x32b.x4.b32 {%r4, %r5, %r6, %r7}, [%r2];
  tcgen05.st.sync.aligned.32x32b.x4.b32 [%r2], {%r4, %r5, %r6, %r7};
  tcgen05.wait::st.sync.aligned;
  tcgen05.fence::before_thread_sync;
  ret;
}
"#;
  assert!(vet_ptx(pure_rmw, &VetOptions::default()).unwrap().findings.is_empty());

  let f16_1d = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry f16_1d_norm(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b16 %h<10>;
  .reg .b32 %r<6>;
  .reg .b64 %rd<4>;
$L__lp:
  ld.global.v4.b32 {%r0, %r1, %r2, %r3}, [%rd1];
  mov.b32 {%h1, %h2}, %r0;
  fma.rn.f16 %h0, %h1, %h1, %h0;
  fma.rn.f16 %h0, %h2, %h2, %h0;
  fma.rn.f16 %h0, %h3, %h3, %h0;
  fma.rn.f16 %h0, %h4, %h4, %h0;
  fma.rn.f16 %h0, %h5, %h5, %h0;
  fma.rn.f16 %h0, %h6, %h6, %h0;
  fma.rn.f16 %h0, %h7, %h7, %h0;
  fma.rn.f16 %h0, %h8, %h8, %h0;
  @%p1 bra $L__lp;
  ret;
}
"#;
  assert!(vet_ptx(f16_1d, &VetOptions::default()).unwrap().findings.is_empty());

  let paren_const = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry paren_wait(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<4>;
  .reg .b64 %rd<4>;
$L__lp:
  cp.async.ca.shared.global [%r1], [%rd1], (16);
  cp.async.commit_group;
  cp.async.wait_group (0);
  @%p1 bra $L__lp;
  ret;
}
"#;
  assert!(has_rule(paren_const, "cp-async-l1-pollution"));
  assert!(has_rule(paren_const, "unpipelined-async-wait"));

  let alias_killed = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry tma_alias_kill(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<3>;
  .reg .b32 %r<11>;
  .reg .b64 %rd<4>;
$L__k:
  cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%r1], [%rd1, {%r2, %r3}], [%r7];
  mov.u32 %r10, %r7;
  add.u32 %r10, %r10, 8;
$L__wait:
  mbarrier.try_wait.parity.shared.b64 %p0, [%r10], %r8, %r9;
  @!%p0 bra $L__wait;
  @%p1 bra $L__k;
  ret;
}
"#;
  assert!(!has_rule(alias_killed, "unpipelined-tma-loop"));

  let orig_inc_alias_wait = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry tma_orig_inc(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<3>;
  .reg .b32 %r<11>;
  .reg .b64 %rd<4>;
$L__k:
  cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%r1], [%rd1, {%r2, %r3}], [%r7];
  mov.u32 %r10, %r7;
  add.u32 %r7, %r7, 8;
$L__wait:
  mbarrier.try_wait.parity.shared.b64 %p0, [%r10], %r8, %r9;
  @!%p0 bra $L__wait;
  @%p1 bra $L__k;
  ret;
}
"#;
  assert!(has_rule(orig_inc_alias_wait, "unpipelined-tma-loop"));

  let two_hop_alias = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry elect_2hop_alias(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<4>;
  .reg .b32 %r<12>;
  .reg .b64 %rd<4>;
$L__loop:
  elect.sync %r1|%p1, -1;
  @!%p1 bra $L__merge;
  cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%r4], [%rd1, {%r5, %r6}], [%r7];
$L__merge:
  mov.u32 %r9, %r7;
$L__wait:
  mbarrier.try_wait.parity.shared::cta.b64 %p2, [%r9], %r8;
  @!%p2 bra $L__wait;
  @%p3 bra $L__loop;
  ret;
}
"#;
  assert!(has_rule(two_hop_alias, "unpipelined-tma-loop"));

  let two_hop_redef = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry elect_2hop_redef(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<4>;
  .reg .b32 %r<12>;
  .reg .b64 %rd<4>;
$L__loop:
  elect.sync %r1|%p1, -1;
  @!%p1 bra $L__merge;
  cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%r4], [%rd1, {%r5, %r6}], [%r7];
$L__merge:
  add.s32 %r7, %r7, 8;
$L__wait:
  mbarrier.try_wait.parity.shared::cta.b64 %p2, [%r7], %r8;
  @!%p2 bra $L__wait;
  @%p3 bra $L__loop;
  ret;
}
"#;
  assert!(!has_rule(two_hop_redef, "unpipelined-tma-loop"));

  let mov_overwrite_bar = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry mov_overwrite_bar(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<3>;
  .reg .b32 %r<12>;
  .reg .b64 %rd<4>;
$L__k:
  cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%r4], [%rd1, {%r5, %r6}], [%r7];
  mov.u32 %r7, %r10;
$L__wait:
  mbarrier.try_wait.parity.shared::cta.b64 %p0, [%r7], %r8;
  @!%p0 bra $L__wait;
  @%p1 bra $L__k;
  ret;
}
"#;
  assert!(!has_rule(mov_overwrite_bar, "unpipelined-tma-loop"));
}

#[test]
fn quantized_mma_dequant_distinguishes_packed_loads_from_scalar_b8() {
  let good_fp4 = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry good_fp4_mma(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b16 %rs<16>;
  .reg .b32 %r<16>;
  .reg .f32 %f<8>;
$L__k:
  ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r0, %r1, %r2, %r3}, [%r10];
  ld.shared.v2.b8 {%rs0, %rs1}, [%r11];
  ld.shared.v2.b8 {%rs2, %rs3}, [%r11+64];
  ld.shared.v2.b8 {%rs4, %rs5}, [%r11+128];
  ld.shared.v2.b8 {%rs6, %rs7}, [%r11+192];
  ld.shared.v2.b8 {%rs8, %rs9}, [%r11+256];
  ld.shared.v2.b8 {%rs10, %rs11}, [%r11+320];
  ld.shared.b32 %r4, [%r12];
  cvt.rn.f16x2.e2m1x2 %r5, %rs0;
  mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f0, %f1, %f2, %f3}, {%r0, %r1, %r2, %r3}, {%r4, %r5}, {%f0, %f1, %f2, %f3};
  @%p1 bra $L__k;
  ret;
}
"#;
  assert!(
    vet_ptx(good_fp4, &VetOptions::default()).unwrap().findings.is_empty(),
    "vectorized packed FP4 dequant loads must pass cleanly"
  );

  let bad_b8 = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry bad_fp4_b8(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b16 %rs<8>;
  .reg .b32 %r<16>;
  .reg .f32 %f<8>;
$L__k:
  ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r0, %r1, %r2, %r3}, [%r10];
  ld.shared.b8 %rs0, [%r11];
  ld.shared.b8 %rs1, [%r11+4];
  ld.shared.b8 %rs2, [%r11+8];
  ld.shared.b8 %rs3, [%r11+12];
  cvt.rn.f16x2.e2m1x2 %r4, %rs0;
  mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f0, %f1, %f2, %f3}, {%r0, %r1, %r2, %r3}, {%r4, %r5}, {%f0, %f1, %f2, %f3};
  @%p1 bra $L__k;
  ret;
}
"#;
  let rep_b8 = vet_ptx(bad_b8, &VetOptions::default()).unwrap();
  assert!(rep_b8.findings.iter().any(|f| f.rule_id == "scalar-smem-for-mma" && f.severity == Severity::Reject));

  let mut high_b16 = String::from(
    ".version 8.7\n.target sm_120a\n.address_size 64\n.visible .entry warn_b16(.param .u64 p) .maxntid 128, 1, 1 {\n  .reg .pred %p<2>;\n  .reg .b16 %rs<20>;\n  .reg .b32 %r<16>;\n  .reg .f32 %f<8>;\n$L__k:\n  ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r0, %r1, %r2, %r3}, [%r10];\n",
  );
  for i in 0..16 {
    high_b16.push_str(&format!("  ld.shared.b16 %rs{i}, [%r11+{}];\n", i * 8));
  }
  high_b16.push_str(
    "  cvt.rn.f16x2.e4m3x2 %r4, %rs0;\n  mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f0, %f1, %f2, %f3}, {%r0, %r1, %r2, %r3}, {%r4, %r5}, {%f0, %f1, %f2, %f3};\n  @%p1 bra $L__k;\n  ret;\n}\n",
  );
  let rep_b16 = vet_ptx(&high_b16, &VetOptions::default()).unwrap();
  assert!(rep_b16.findings.iter().any(|f| f.rule_id == "scalar-smem-for-mma" && f.severity == Severity::Warn));

  let non_dequant_b32 = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry bad_plain_b32(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<16>;
  .reg .f32 %f<8>;
$L__k:
  ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r0, %r1, %r2, %r3}, [%r10];
  ld.shared.b32 %r4, [%r11];
  ld.shared.b32 %r5, [%r11+4];
  ld.shared.b32 %r6, [%r11+8];
  ld.shared.b32 %r7, [%r11+12];
  ld.shared.b32 %r8, [%r11+16];
  ld.shared.b32 %r9, [%r11+20];
  mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f0, %f1, %f2, %f3}, {%r0, %r1, %r2, %r3}, {%r4, %r5}, {%f0, %f1, %f2, %f3};
  @%p1 bra $L__k;
  ret;
}
"#;
  assert!(has_rule(non_dequant_b32, "scalar-smem-for-mma"));

  let good_q4_f16 = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry good_q4_f16(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b16 %rs<16>;
  .reg .b32 %r<16>;
  .reg .f32 %f<8>;
$L__k:
  ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r0, %r1, %r2, %r3}, [%r10];
  ld.shared.v2.b8 {%rs0, %rs1}, [%r11];
  ld.shared.v2.b8 {%rs2, %rs3}, [%r11+8];
  ld.shared.v2.b8 {%rs4, %rs5}, [%r11+16];
  ld.shared.v2.b8 {%rs6, %rs7}, [%r11+24];
  ld.shared.v2.b8 {%rs8, %rs9}, [%r11+32];
  ld.shared.v2.b8 {%rs10, %rs11}, [%r11+40];
  cvt.rn.f16.u16 %rs12, %rs0;
  mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f0, %f1, %f2, %f3}, {%r0, %r1, %r2, %r3}, {%r4, %r5}, {%f0, %f1, %f2, %f3};
  @%p1 bra $L__k;
  ret;
}
"#;
  assert!(vet_ptx(good_q4_f16, &VetOptions::default()).unwrap().findings.is_empty());

  let swizzle_add_f16x2 = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry non_quant_swizzle(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<16>;
  .reg .f32 %f<8>;
$L__k:
  ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r0, %r1, %r2, %r3}, [%r10];
  xor.b32 %r12, %r11, %r13;
  ld.shared.b32 %r4, [%r12];
  ld.shared.b32 %r5, [%r12+4];
  ld.shared.b32 %r6, [%r12+8];
  ld.shared.b32 %r7, [%r12+12];
  ld.shared.b32 %r8, [%r12+16];
  ld.shared.b32 %r9, [%r12+20];
  add.f16x2 %r4, %r4, %r5;
  mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f0, %f1, %f2, %f3}, {%r0, %r1, %r2, %r3}, {%r4, %r5}, {%f0, %f1, %f2, %f3};
  @%p1 bra $L__k;
  ret;
}
"#;
  assert!(has_rule(swizzle_add_f16x2, "scalar-smem-for-mma"));

  let out_quant_cvt = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry out_quant_fp8(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b16 %rs<4>;
  .reg .b32 %r<16>;
  .reg .f32 %f<8>;
$L__k:
  ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r0, %r1, %r2, %r3}, [%r10];
  ld.shared.b32 %r4, [%r11];
  ld.shared.b32 %r5, [%r11+4];
  ld.shared.b32 %r6, [%r11+8];
  ld.shared.b32 %r7, [%r11+12];
  ld.shared.b32 %r8, [%r11+16];
  ld.shared.b32 %r9, [%r11+20];
  mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f0, %f1, %f2, %f3}, {%r0, %r1, %r2, %r3}, {%r4, %r5}, {%f0, %f1, %f2, %f3};
  cvt.rn.satfinite.e4m3x2.f32 %rs0, %f0, %f1;
  @%p1 bra $L__k;
  ret;
}
"#;
  assert!(has_rule(out_quant_cvt, "scalar-smem-for-mma"));

  let exempt_broadcast_3pro = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry exempt_3pro(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<4>;
  .reg .b32 %r<12>;
  .reg .b64 %rd<6>;
  ld.global.b32 %r0, [%rd0];
  st.shared.b32 [%r8], %r0;
  ld.global.b32 %r1, [%rd0+4];
  st.shared.b32 [%r8+4], %r1;
  ld.global.b32 %r2, [%rd0+8];
  st.shared.b32 [%r8+8], %r2;
$L__outer:
  ld.global.b32 %r3, [%rd1];
  @%p0 st.shared.b32 [%r8+12], %r3;
$L__inner:
  cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%r9], [%rd2, {%r4, %r5}], [%r10];
  @%p1 bra $L__inner;
  @%p2 bra $L__outer;
  ret;
}
"#;
  assert!(!has_rule(exempt_broadcast_3pro, "manual-gmem-to-smem-staging"));

  let exempt_broadcast_4pro = exempt_broadcast_3pro.replace(
    "st.shared.b32 [%r8+8], %r2;",
    "st.shared.b32 [%r8+8], %r2;\n  ld.global.b32 %r11, [%rd0+12];\n  st.shared.b32 [%r8+16], %r11;",
  );
  let rep_4pro = vet_ptx(&exempt_broadcast_4pro, &VetOptions::default()).unwrap();
  let mf = rep_4pro.findings.iter().find(|f| f.rule_id == "manual-gmem-to-smem-staging").unwrap();
  assert_eq!(mf.loop_depth, 0);
  assert_eq!(mf.count, 4);
}

#[test]
fn int4_q4_and_pipelined_drain_regressions() {
  // 1) Vector literal operand `{0, 0, 0, 0}` on st.shared.v4.u32 must satisfy .v4 arity without undeclared-reg errors.
  let vec_lit = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry zero_pad(.param .u64 p) .reqntid 128, 1, 1 {
  .shared .align 16 .b8 smem[256];
  .reg .u32 %r0;
  mov.u32 %r0, smem;
  st.shared.v4.u32 [%r0], {0, 0, 0, 0};
  ret;
}
"#;
  assert!(!has_rule(vec_lit, "reg-def-use-safety"));

  // Wrong literal vector arity ({0, 0} on .v4) must still be rejected.
  let bad_vec_lit = vec_lit.replace("{0, 0, 0, 0}", "{0, 0}");
  assert!(has_rule(&bad_vec_lit, "reg-def-use-safety"));

  // 2) Two-stage software-pipelined loop with `wait_group 1` on steady branch and `wait_group 0` on final drain branch.
  let drain_branch = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry pipe_drain(.param .u64 p) .reqntid 128, 1, 1 {
  .shared .align 16 .b8 smem[512];
  .reg .pred %p_more;
  .reg .u32 %r<4>;
  .reg .u64 %rd<2>;
  ld.param.u64 %rd0, [p];
  mov.u32 %r0, smem;
  mov.u32 %r1, 0;
  cp.async.cg.shared.global [%r0], [%rd0], 16;
  cp.async.commit_group;
LOOP:
  setp.lt.u32 %p_more, %r1, 8;
  @!%p_more bra DRAIN;
  cp.async.cg.shared.global [%r0+256], [%rd0+16], 16;
  cp.async.commit_group;
  cp.async.wait_group 1;
  bra COMP;
DRAIN:
  cp.async.wait_group 0;
COMP:
  bar.sync 0;
  add.u32 %r1, %r1, 1;
  @%p_more bra LOOP;
  ret;
}
"#;
  assert!(!has_rule(drain_branch, "unpipelined-async-wait"));

  // Same-block `wait_group 1; wait_group 0;` still drains every iteration and must be rejected.
  let bad_same_bb = drain_branch.replace("bra COMP;\nDRAIN:\n", "");
  assert!(has_rule(&bad_same_bb, "unpipelined-async-wait"));

  // 3) Fused INT4 Q4 weight-only GEMV (2x 16B INT4 weight loads = 64 nibbles -> 64 FMAs) must count 4-bit lanes.
  let mut q4_fmas = String::new();
  for i in 0..32 {
    q4_fmas.push_str(&format!("  fma.rn.f32 %f0, %f1, %f2, %f0; // g{i}\n"));
    q4_fmas.push_str(&format!("  fma.rn.f32 %f3, %f1, %f2, %f3; // u{i}\n"));
  }
  let q4_geglu_gemv = format!(
    r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry q4_geglu_gemv(.param .u64 p) .reqntid 256, 1, 1 {{
  .shared .align 16 .b8 smem[512];
  .reg .pred %p0;
  .reg .b32 %w<8>, %t<4>;
  .reg .u32 %r<4>;
  .reg .f32 %f<4>;
  .reg .u64 %rd<2>;
  ld.param.u64 %rd0, [p];
  mov.u32 %r0, smem;
  mov.u32 %r1, 0;
  mov.f32 %f0, 0f00000000;
  mov.f32 %f3, 0f00000000;
  mov.f32 %f1, 0f3f800000;
  mov.f32 %f2, 0f3f800000;
LOOP:
  ld.global.cs.v4.b32 {{%w0, %w1, %w2, %w3}}, [%rd0];
  ld.global.cs.v4.b32 {{%w4, %w5, %w6, %w7}}, [%rd0+16];
  ld.shared.v4.b32 {{%t0, %t1, %t2, %t3}}, [%r0];
  prmt.b32 %t0, %w0, 0, 0x4140;
  lop3.b32 %t1, %t0, 0x000F000F, 0x43004300, 0xEA;
  shr.b32 %t2, %t0, 4;
{q4_fmas}
  add.u32 %r1, %r1, 1;
  setp.lt.u32 %p0, %r1, 4;
  @%p0 bra LOOP;
  ret;
}}
"#
  );
  assert!(!has_rule(&q4_geglu_gemv, "f32-fma-loop-missed-tc"));
}
