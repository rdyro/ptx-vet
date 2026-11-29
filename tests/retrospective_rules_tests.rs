use ptx_vet::ir::Arch;
use ptx_vet::liveness_report::analyze_reg_pressure_with_dyn_smem;
use ptx_vet::parser::parse_ptx;
use ptx_vet::rules::{Profile, Severity};
use ptx_vet::{vet_ptx, VetOptions};

fn has_rule(ptx: &str, rule_id: &str, sev: Severity) -> bool {
  let rep = vet_ptx(ptx, &VetOptions::default()).unwrap();
  rep.findings.iter().any(|f| f.rule_id == rule_id && f.severity == sev)
}

fn has_any(ptx: &str, rule_id: &str) -> bool {
  let rep = vet_ptx(ptx, &VetOptions::default()).unwrap();
  rep.findings.iter().any(|f| f.rule_id == rule_id)
}

#[test]
fn dyn_smem_annotation_and_optin_overflow_check() {
  let ptx_ok = r#"
.version 8.8
.target sm_120a
.address_size 64
// @dyn_smem 100672
.extern .shared .align 128 .b8 smem[];
.visible .entry k_dyn_ok(.param .u64 p)
.reqntid 256, 1, 1
{
  ret;
}
"#;
  assert!(!has_any(ptx_ok, "smem-optin-overflow"));
  let module = parse_ptx(ptx_ok).unwrap();
  let rep = analyze_reg_pressure_with_dyn_smem(&module.kernels[0], Arch::parse("sm_120a").unwrap(), None);
  assert_eq!(rep.dyn_smem_bytes, 100_672);
  assert_eq!(rep.est_active_ctas_per_sm, 1);

  // Exceeds 101,376 B opt-in limit on sm_120a -> REJECT!
  let ptx_over = ptx_ok.replace("100672", "101377");
  assert!(has_rule(&ptx_over, "smem-optin-overflow", Severity::Reject));

  // Same 101,377 B fits easily on Hopper sm_90a (232,448 B opt-in limit) -> PASS!
  let h100_opts = VetOptions { arch_override: Some(Arch::parse("sm_90a").unwrap()), ..Default::default() };
  let h100_rep = vet_ptx(&ptx_over, &h100_opts).unwrap();
  assert!(!h100_rep.findings.iter().any(|f| f.rule_id == "smem-optin-overflow"));

  // CLI override `--dyn-smem` overrides inline `// @dyn_smem`!
  let ov_opts = VetOptions { dyn_smem_bytes: Some(102_000), ..Default::default() };
  let ov_rep = vet_ptx(ptx_ok, &ov_opts).unwrap();
  assert!(ov_rep.findings.iter().any(|f| f.rule_id == "smem-optin-overflow" && f.severity == Severity::Reject));
}

#[test]
fn reg_report_surfaces_zero_use_in_loop_spill_culprits_first() {
  let ptx = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_culprit(.param .u64 p_in, .param .u64 p_out, .param .u32 p_n)
.reqntid 128, 1, 1
{
  .reg .pred %p<2>;
  .reg .u32 %r<4>;
  .reg .u64 %rd_in, %rd_out;
  .reg .f32 %f<4>;
  ld.param.u64 %rd_in, [p_in];
  ld.param.u64 %rd_out, [p_out];
  ld.param.u32 %r0, [p_n];
  mov.u32 %r1, 0;
  mov.f32 %f0, 0f00000000;
L_loop:
  ld.global.nc.v4.b32 {%f1, %f2, %f3, %f1}, [%rd_in];
  add.f32 %f0, %f0, %f1;
  add.u32 %r1, %r1, 1;
  setp.lt.u32 %p0, %r1, %r0;
  @%p0 bra L_loop;
  st.global.f32 [%rd_out], %f0;
  ret;
}
"#;
  let module = parse_ptx(ptx).unwrap();
  let rep = analyze_reg_pressure_with_dyn_smem(&module.kernels[0], Arch::parse("sm_120a").unwrap(), None);
  assert!(!rep.peak_culprits.is_empty());
  let top = &rep.peak_culprits[0];
  assert_eq!(top.reg, "%rd_out");
  assert_eq!(top.width_slots, 2);
  assert_eq!(top.uses_in_peak_loop, 0);
  let pretty = rep.format_pretty();
  assert!(pretty.contains("[0-use-in-loop: remat/defer]"), "missing hoisted tag:\n{pretty}");
  let json = rep.to_json();
  assert!(json.contains("\"peak_culprits\":[{\"reg\":\"%rd_out\""), "missing JSON culprit:\n{json}");
}

#[test]
fn cross_bb_redundant_bar_sync_caught_without_false_positive_on_bypass() {
  let ptx_dead_post_loop = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_dead_bar(.param .u32 p_n)
.reqntid 128, 1, 1
{
  .shared .align 16 .b8 smem[512];
  .reg .pred %p<2>;
  .reg .u32 %r<8>;
  ld.param.u32 %r0, [p_n];
  mov.u32 %r1, 0;
  mov.u32 %r2, smem;
L_loop:
  st.shared.u32 [%r2], %r1;
  bar.sync 0;
  add.u32 %r1, %r1, 1;
  setp.lt.u32 %p0, %r1, %r0;
  @%p0 bra L_loop;
L_exit:
  bar.sync 0;
  ret;
}
"#;
  assert!(has_rule(ptx_dead_post_loop, "excessive-bar-sync", Severity::Warn));

  // If a bypass path reaches L_exit without hitting the loop's bar.sync 0, must-analysis stays quiet!
  let ptx_with_bypass = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_bypass_bar(.param .u32 p_n)
.reqntid 128, 1, 1
{
  .shared .align 16 .b8 smem[512];
  .reg .pred %p<2>;
  .reg .u32 %r<8>;
  ld.param.u32 %r0, [p_n];
  setp.eq.u32 %p0, %r0, 0;
  @%p0 bra L_exit;
  mov.u32 %r1, 0;
  mov.u32 %r2, smem;
L_loop:
  st.shared.u32 [%r2], %r1;
  bar.sync 0;
  add.u32 %r1, %r1, 1;
  setp.lt.u32 %p0, %r1, %r0;
  @%p0 bra L_loop;
L_exit:
  bar.sync 0;
  ret;
}
"#;
  assert!(!has_any(ptx_with_bypass, "excessive-bar-sync"));
}

#[test]
fn dynamic_named_barrier_range_and_partial_cta_war_check() {
  // Valid per-warpgroup named barrier: wg = tid.x >> 7 (in [0..=1]), bar_id = wg + 1 (in [1..=2]).
  let ptx_ok = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_wg_ok()
.reqntid 256, 1, 1
{
  .reg .u32 %r<4>;
  mov.u32 %r0, %tid.x;
  shr.u32 %r1, %r0, 7;
  add.u32 %r2, %r1, 1;
  bar.sync 0;
  bar.sync %r2, 128;
  ret;
}
"#;
  assert!(!has_any(ptx_ok, "named-barrier-invalid"));

  // Missing +1 aliases barrier 0 while kernel also uses full-CTA bar.sync 0 -> REJECT!
  let ptx_alias0 = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_wg_alias0()
.reqntid 256, 1, 1
{
  .reg .u32 %r<4>;
  mov.u32 %r0, %tid.x;
  shr.u32 %r1, %r0, 7;
  bar.sync 0;
  bar.sync %r1, 128;
  ret;
}
"#;
  assert!(has_rule(ptx_alias0, "named-barrier-invalid", Severity::Reject));

  // Offset +15 pushes range to [15..=16] (> 15) -> REJECT!
  let ptx_oob = ptx_ok.replace("add.u32 %r2, %r1, 1;", "add.u32 %r2, %r1, 15;");
  assert!(has_rule(&ptx_oob, "named-barrier-invalid", Severity::Reject));

  // Partial-CTA named barrier must NOT clear full-CTA SMEM WAR race in smem-loop-barrier-hazard!
  let ptx_partial_war = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_partial_war(.param .u32 p_n)
.reqntid 256, 1, 1
{
  .shared .align 16 .b8 smem[1024];
  .reg .pred %p<2>;
  .reg .u32 %r<8>;
  ld.param.u32 %r0, [p_n];
  mov.u32 %r1, %tid.x;
  shr.u32 %r2, %r1, 7;
  add.u32 %r3, %r2, 1;
  mov.u32 %r4, smem;
  mov.u32 %r5, 0;
L_loop:
  st.shared.u32 [%r4], %r5;
  bar.sync 0;
  ld.shared.u32 %r6, [%r4];
  bar.sync %r3, 128;
  add.u32 %r5, %r5, 1;
  setp.lt.u32 %p0, %r5, %r0;
  @%p0 bra L_loop;
  ret;
}
"#;
  assert!(has_rule(ptx_partial_war, "smem-loop-barrier-hazard", Severity::Reject));
}

#[test]
fn ftz_norm_rsqrt_warns_on_dynamic_eps_and_harmonizes_with_unapprox_fp32() {
  let ptx_bad = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_norm_bad(.param .f32 p_eps)
.reqntid 128, 1, 1
{
  .reg .f32 %f<4>;
  ld.param.f32 %f1, [p_eps];
  mov.f32 %f0, 0f00000000;
  fma.rn.f32 %f0, %f0, 0f3b800000, %f1;
  rsqrt.approx.ftz.f32 %f0, %f0;
  ret;
}
"#;
  assert!(has_rule(ptx_bad, "ftz-norm-rsqrt", Severity::Warn));

  // Under --profile scientific, ML-tier ftz-norm-rsqrt is disabled.
  let sci_opts = VetOptions { profile: Profile::Scientific, ..Default::default() };
  assert!(!vet_ptx(ptx_bad, &sci_opts).unwrap().findings.iter().any(|f| f.rule_id == "ftz-norm-rsqrt"));

  // Compile-time positive normal FP32 floor (1e-6 = 0f358637bd) is safe!
  let ptx_const_floor = ptx_bad.replace("fma.rn.f32 %f0, %f0, 0f3b800000, %f1;", "fma.rn.f32 %f0, %f0, 0f3b800000, 0f358637bd;");
  assert!(!has_any(&ptx_const_floor, "ftz-norm-rsqrt"));

  // Non-FTZ rsqrt.approx.f32 inside a loop passes BOTH ftz-norm-rsqrt AND unapprox-fp32-in-loop!
  let ptx_non_ftz_loop = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_norm_loop(.param .f32 p_eps, .param .u32 p_n)
.reqntid 128, 1, 1
{
  .reg .pred %p<2>;
  .reg .u32 %r<4>;
  .reg .f32 %f<4>;
  ld.param.f32 %f1, [p_eps];
  ld.param.u32 %r0, [p_n];
  mov.u32 %r1, 0;
  mov.f32 %f0, 0f00000000;
L_loop:
  fma.rn.f32 %f0, %f0, 0f3b800000, %f1;
  rsqrt.approx.f32 %f0, %f0;
  add.u32 %r1, %r1, 1;
  setp.lt.u32 %p0, %r1, %r0;
  @%p0 bra L_loop;
  ret;
}
"#;
  assert!(!has_any(ptx_non_ftz_loop, "ftz-norm-rsqrt"));
  assert!(!has_any(ptx_non_ftz_loop, "unapprox-fp32-in-loop"));
}

#[test]
fn false_positive_pruning_for_u16_grid_dequant_prmt_and_single_scalar_fallback() {
  // 1. ctaid.y * nctaid.z + ctaid.z (< 2^32) + mul.wide.u32 -> 0 u32-gmem-offset-overflow findings!
  let ptx_grid_yz = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_grid_yz(.param .u64 p_q)
.reqntid 128, 1, 1
{
  .reg .u32 %r<6>;
  .reg .u64 %rd<4>;
  ld.param.u64 %rd0, [p_q];
  mov.u32 %r0, %ctaid.y;
  mov.u32 %r1, %ctaid.z;
  mov.u32 %r2, %nctaid.z;
  mad.lo.u32 %r3, %r0, %r2, %r1;
  mul.wide.u32 %rd1, %r3, 16384;
  add.u64 %rd2, %rd0, %rd1;
  ld.global.nc.v4.b32 {%r0, %r1, %r2, %r3}, [%rd2];
  ret;
}
"#;
  assert!(!has_any(ptx_grid_yz, "u32-gmem-offset-overflow"));

  // 2. INT4/INT8 magic-bias dequant loop with 4x prmt.b32 -> exempt from hot-loop-layout-relayout!
  let ptx_dequant = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_dequant(.param .u32 p_n)
.reqntid 128, 1, 1
{
  .reg .pred %p<2>;
  .reg .b32 %r<16>;
  ld.param.u32 %r0, [p_n];
  mov.u32 %r1, 0;
  mov.u32 %r10, 0x43004300;
  mov.u32 %r11, 0x43084308;
  mov.u32 %r12, 0x000F000F;
L_loop:
  prmt.b32 %r2, %r8, 0, 0x4140;
  prmt.b32 %r3, %r8, 0, 0x4342;
  prmt.b32 %r4, %r9, 0, 0x4140;
  prmt.b32 %r5, %r9, 0, 0x4342;
  lop3.b32 %r2, %r2, %r12, %r10, 0xEA;
  sub.rn.bf16x2 %r2, %r2, %r11;
  add.u32 %r1, %r1, 1;
  setp.lt.u32 %p0, %r1, %r0;
  @%p0 bra L_loop;
  ret;
}
"#;
  assert!(!has_any(ptx_dequant, "hot-loop-layout-relayout"));

  // 3. Vectorized 128-bit loop with 1 guarded scalar fallback load -> exempt from narrow-gmem-in-loop!
  let ptx_vec_plus_scalar = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_vec_fb(.param .u64 p_a, .param .u64 p_s, .param .u32 p_n)
.reqntid 128, 1, 1
{
  .reg .pred %p<2>;
  .reg .b16 %h0;
  .reg .b32 %r<8>;
  .reg .u64 %rd<4>;
  ld.param.u64 %rd0, [p_a];
  ld.param.u64 %rd1, [p_s];
  ld.param.u32 %r0, [p_n];
  mov.u32 %r1, 0;
L_loop:
  ld.global.nc.v4.b32 {%r2, %r3, %r4, %r5}, [%rd0];
  ld.global.nc.b16 %h0, [%rd1];
  add.u32 %r1, %r1, 1;
  setp.lt.u32 %p0, %r1, %r0;
  @%p0 bra L_loop;
  ret;
}
"#;
  assert!(!has_any(ptx_vec_plus_scalar, "narrow-gmem-in-loop"));
}

#[test]
fn ptx_syntax_invalid_catches_inner_extern_shared_and_packed_half_immediates() {
  let ptx_inner_extern = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_bad_ext()
.reqntid 128, 1, 1
{
  .extern .shared .align 128 .b8 smem[];
  ret;
}
"#;
  assert!(has_rule(ptx_inner_extern, "ptx-syntax-invalid", Severity::Reject));

  let ptx_packed_imm = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_bad_f16x2()
.reqntid 128, 1, 1
{
  .reg .b32 %r<4>;
  mov.b32 %r0, 0;
  add.f16x2 %r1, %r0, 0xE480E480;
  ret;
}
"#;
  assert!(has_rule(ptx_packed_imm, "ptx-syntax-invalid", Severity::Reject));

  let ptx_packed_reg = ptx_packed_imm.replace("add.f16x2 %r1, %r0, 0xE480E480;", "mov.b32 %r2, 0xE480E480;\n  add.f16x2 %r1, %r0, %r2;");
  assert!(!has_any(&ptx_packed_reg, "ptx-syntax-invalid"));
}

#[test]
fn rigor_r1_regressions_multi_kernel_smem_intervals_bar_id_ftz_and_u16_byte_wrap() {
  // 1. Multi-kernel `// @dyn_smem` binds to the following kernel, never backward to the previous kernel.
  let ptx_multi = r#"
.version 8.8
.target sm_120a
.address_size 64
.extern .shared .align 128 .b8 smem[];
// @dyn_smem 16384
.visible .entry k_small() .reqntid 256, 1, 1 { ret; }
// @dyn_smem 102000
.visible .entry k_huge() .reqntid 256, 1, 1 { ret; }
"#;
  let rep_multi = vet_ptx(ptx_multi, &VetOptions::default()).unwrap();
  let smem_hits: Vec<&str> = rep_multi
    .findings
    .iter()
    .filter(|f| f.rule_id == "smem-optin-overflow")
    .map(|f| f.kernel.as_str())
    .collect();
  assert_eq!(smem_hits, vec!["k_huge"]);

  // 2. u64::MAX dynamic SMEM never panics or wraps to 100% occupancy.
  let (ctas, occ) = ptx_vet::ptxas::estimate_occupancy(Arch::parse("sm_120a").unwrap(), 32, 128, u64::MAX);
  assert_eq!((ctas, occ), (0, 0));

  // 3. Peak outside loops does not emit `[0-use-in-loop: remat/defer]`.
  let ptx_no_loop = ".version 8.8\n.target sm_120a\n.address_size 64\n.visible .entry k_nl() .reqntid 128, 1, 1 { .reg .u32 %r<2>; mov.u32 %r0, 1; mov.u32 %r1, %r0; ret; }\n";
  let m_nl = parse_ptx(ptx_no_loop).unwrap();
  let r_nl = analyze_reg_pressure_with_dyn_smem(&m_nl.kernels[0], Arch::parse("sm_120a").unwrap(), None);
  assert!(!r_nl.peak_in_loop);
  assert!(!r_nl.format_pretty().contains("0-use-in-loop"));

  // 4. Clobbered dynamic barrier ID register is NOT a redundant back-to-back bar.sync.
  let ptx_bar_clobber = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_bar_id() .reqntid 128, 1, 1 {
  .reg .u32 %r0;
  mov.u32 %r0, 1;
  bar.sync %r0;
  add.u32 %r0, %r0, 1;
  bar.sync %r0;
  ret;
}
"#;
  assert!(!has_any(ptx_bar_clobber, "excessive-bar-sync"));

  // 5. Named barrier interval soundness: missing .reqntid, u32 wrap, or-bitcover, warp-spec branch refinement.
  let ptx_no_ntid = ".version 8.8\n.target sm_120a\n.address_size 64\n.visible .entry k_nn() { .reg .u32 %r0; mov.u32 %r0, %warpid; bar.sync %r0, 32; ret; }\n";
  assert!(!has_any(ptx_no_ntid, "named-barrier-invalid"));

  let ptx_or_cover = ".version 8.8\n.target sm_120a\n.address_size 64\n.visible .entry k_or(.param .u32 p) .reqntid 128, 1, 1 { .reg .u32 %r<3>; ld.param.u32 %r0, [p]; and.b32 %r1, %r0, 15; or.b32 %r2, %r1, 1; bar.sync %r2, 64; ret; }\n";
  assert!(!has_any(ptx_or_cover, "named-barrier-invalid"));

  let ptx_warp_spec = r#"
.version 8.8
.target sm_90a
.address_size 64
.visible .entry k_ws() .reqntid 384, 1, 1 {
  .reg .pred %p0;
  .reg .u32 %r<2>;
  bar.sync 0;
  mov.u32 %r0, %tid.x;
  shr.u32 %r1, %r0, 7;
  setp.eq.u32 %p0, %r1, 0;
  @%p0 bra L_prod;
  bar.sync %r1, 128;
L_prod:
  ret;
}
"#;
  assert!(!has_any(ptx_warp_spec, "named-barrier-invalid"));

  // 6. ftz-norm-rsqrt: selp with unsafe arm & predicated add still warn; hoisted mov.f32 constant passes.
  let ptx_selp_bad = ".version 8.8\n.target sm_120a\n.address_size 64\n.visible .entry k_sb(.param .f32 p) .reqntid 128, 1, 1 { .reg .pred %p0; .reg .f32 %f<2>; ld.param.f32 %f0, [p]; setp.gt.f32 %p0, %f0, 0f00000000; selp.f32 %f1, %f0, 0f3f800000, %p0; rsqrt.approx.ftz.f32 %f1, %f1; ret; }\n";
  assert!(has_rule(ptx_selp_bad, "ftz-norm-rsqrt", Severity::Warn));

  let ptx_hoisted_const = ".version 8.8\n.target sm_120a\n.address_size 64\n.visible .entry k_hc(.param .f32 p) .reqntid 128, 1, 1 { .reg .f32 %f<3>; ld.param.f32 %f0, [p]; mov.f32 %f1, 0f358637bd; add.rn.f32 %f0, %f0, %f1; rsqrt.approx.ftz.f32 %f0, %f0; ret; }\n";
  assert!(!has_any(ptx_hoisted_const, "ftz-norm-rsqrt"));

  // 7. u16 grid product followed by 32-bit shl byte scaling STILL rejects (4 GB wrap)!
  let ptx_u16_byte_wrap = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_u16_bw(.param .u64 p_q) .reqntid 128, 1, 1 {
  .reg .u32 %r<6>;
  .reg .u64 %rd<4>;
  ld.param.u64 %rd0, [p_q];
  mov.u32 %r0, %ctaid.y;
  mov.u32 %r1, %ctaid.z;
  mov.u32 %r2, %nctaid.z;
  mad.lo.u32 %r3, %r0, %r2, %r1;
  shl.b32 %r4, %r3, 14;
  cvt.u64.u32 %rd1, %r4;
  add.u64 %rd2, %rd0, %rd1;
  ld.global.nc.v4.b32 {%r0, %r1, %r2, %r3}, [%rd2];
  ret;
}
"#;
  assert!(has_rule(ptx_u16_byte_wrap, "u32-gmem-offset-overflow", Severity::Reject));

  // 8. prmt selector `0x4300` in operand 3 does NOT trigger dequant exemption!
  let ptx_prmt_sel = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_prmt_sel(.param .u32 p_n) .reqntid 128, 1, 1 {
  .reg .pred %p0;
  .reg .b32 %r<8>;
  ld.param.u32 %r0, [p_n];
  mov.u32 %r1, 0;
L_loop:
  prmt.b32 %r2, %r6, %r7, 0x4300;
  prmt.b32 %r3, %r6, %r7, 0x3210;
  prmt.b32 %r4, %r6, %r7, 0x3210;
  prmt.b32 %r5, %r6, %r7, 0x3210;
  add.u32 %r1, %r1, 1;
  setp.lt.u32 %p0, %r1, %r0;
  @%p0 bra L_loop;
  ret;
}
"#;
  assert!(has_rule(ptx_prmt_sel, "hot-loop-layout-relayout", Severity::Warn));
}

#[test]
fn r2_rigor_regression_tests() {
  // 1a. NamedBarrierInvalidRule: compound setp.eq.and must NOT refine fallthrough as != 0
  let ptx_setp_and = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry bar_setp_and(.param .u32 p_flag) .reqntid 384, 1, 1 {
  .reg .u32 %r<4>;
  .reg .pred %p<2>;
  ld.param.u32 %r2, [p_flag];
  setp.ne.u32 %p1, %r2, 0;
  bar.sync 0;
  mov.u32 %r0, %tid.x;
  shr.u32 %r1, %r0, 7;
  setp.eq.and.u32 %p0, %r1, 0, %p1;
  @%p0 bra L_prod;
  bar.sync %r1, 128;
L_prod:
  ret;
}
"#;
  assert!(has_rule(ptx_setp_and, "named-barrier-invalid", Severity::Reject));

  // 1b. NamedBarrierInvalidRule: dual-predicate setp %p0|%p1 respects %p1 inversion
  let ptx_setp_pair = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry bar_setp_pair() .reqntid 384, 1, 1 {
  .reg .u32 %r<2>;
  .reg .pred %p<2>;
  bar.sync 0;
  mov.u32 %r0, %tid.x;
  shr.u32 %r1, %r0, 7;
  setp.eq.u32 %p0|%p1, %r1, 0;
  @%p1 bra L_cons;
  ret;
L_cons:
  bar.sync %r1, 128;
  ret;
}
"#;
  assert!(!has_rule(ptx_setp_pair, "named-barrier-invalid", Severity::Reject));

  // 1c. NamedBarrierInvalidRule: unsigned setp.ge.u32 filters out negative signed wraparound
  let ptx_setp_u32_range = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry bar_setp_u32() .reqntid 512, 1, 1 {
  .reg .s32 %r<3>;
  .reg .pred %p<1>;
  mov.u32 %r0, %tid.x;
  shr.u32 %r1, %r0, 7;
  sub.s32 %r2, %r1, 1;
  setp.ge.u32 %p0, %r2, 16;
  @%p0 bra L_skip;
  bar.sync %r2, 128;
L_skip:
  ret;
}
"#;
  assert!(!has_rule(ptx_setp_u32_range, "named-barrier-invalid", Severity::Reject));

  // 2. NamedBarrierInvalidRule: predicated `@%p0 bar.sync %r1, 128` respects same-block setp guard
  let ptx_pred_bar = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry bar_pred_guard() .reqntid 384, 1, 1 {
  .reg .u32 %r<2>;
  .reg .pred %p<1>;
  bar.sync 0;
  mov.u32 %r0, %tid.x;
  shr.u32 %r1, %r0, 7;
  setp.ne.u32 %p0, %r1, 0;
  @%p0 bar.sync %r1, 128;
  ret;
}
"#;
  assert!(!has_rule(ptx_pred_bar, "named-barrier-invalid", Severity::Reject));

  // 3. NamedBarrierInvalidRule: .maxntid models %nwarpid as [1..=W], catching potential barrier-0 alias
  let ptx_maxntid_nwarp = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry bar_maxntid() .maxntid 512, 1, 1 {
  .reg .u32 %r<2>;
  bar.sync 0;
  mov.u32 %r0, %nwarpid;
  sub.u32 %r1, %r0, 1;
  bar.sync %r1, 32;
  ret;
}
"#;
  assert!(has_rule(ptx_maxntid_nwarp, "named-barrier-invalid", Severity::Reject));

  // 4a. FtzNormRsqrtRule: constant materialized AFTER add must NOT retroactively whitelist add
  let ptx_ftz_after = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry ftz_after(.param .f32 p_eps, .param .f32 p_x) .reqntid 128, 1, 1 {
  .reg .f32 %f<3>;
  ld.param.f32 %f0, [p_x];
  ld.param.f32 %f1, [p_eps];
  add.rn.f32 %f0, %f0, %f1;
  mov.f32 %f1, 0f3f800000;
  rsqrt.approx.ftz.f32 %f0, %f0;
  ret;
}
"#;
  assert!(has_rule(ptx_ftz_after, "ftz-norm-rsqrt", Severity::Warn));

  // 4b. FtzNormRsqrtRule: constant scratch register overwritten AFTER safe add stays safe
  let ptx_ftz_reused_scratch = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry ftz_reused(.param .f32 p_x, .param .f32 p_scale) .reqntid 128, 1, 1 {
  .reg .f32 %f<3>;
  ld.param.f32 %f0, [p_x];
  mov.f32 %f1, 0f358637bd;
  add.rn.f32 %f0, %f0, %f1;
  ld.param.f32 %f1, [p_scale];
  rsqrt.approx.ftz.f32 %f0, %f0;
  ret;
}
"#;
  assert!(!has_rule(ptx_ftz_reused_scratch, "ftz-norm-rsqrt", Severity::Warn));

  // 5. FtzNormRsqrtRule: mov.b32 decimal 1 is subnormal 0x00000001, NOT 1.0f
  let ptx_ftz_b32_dec = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry ftz_b32_subnormal() .reqntid 128, 1, 1 {
  .reg .f32 %f<2>;
  mov.f32 %f0, 0f00000000;
  mov.b32 %f1, 1;
  add.rn.f32 %f0, %f0, %f1;
  rsqrt.approx.ftz.f32 %f0, %f0;
  ret;
}
"#;
  assert!(has_rule(ptx_ftz_b32_dec, "ftz-norm-rsqrt", Severity::Warn));

  // 6a/6b. FtzNormRsqrtRule: selp guard respects dual-predicate %p0|%p1 and rejects compound .or
  let ptx_ftz_selp_pair_bad = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry ftz_selp_pair_bad(.param .f32 p_x) .reqntid 128, 1, 1 {
  .reg .f32 %f<2>;
  .reg .pred %p<2>;
  ld.param.f32 %f0, [p_x];
  setp.gt.f32 %p0|%p1, %f0, 0f358637bd;
  selp.f32 %f1, %f0, 0f358637bd, %p1;
  rsqrt.approx.ftz.f32 %f1, %f1;
  ret;
}
"#;
  assert!(has_rule(ptx_ftz_selp_pair_bad, "ftz-norm-rsqrt", Severity::Warn));

  let ptx_ftz_selp_or_bad = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry ftz_selp_or_bad(.param .f32 p_x, .param .u32 p_f) .reqntid 128, 1, 1 {
  .reg .f32 %f<2>;
  .reg .u32 %r<1>;
  .reg .pred %p<2>;
  ld.param.f32 %f0, [p_x];
  ld.param.u32 %r0, [p_f];
  setp.ne.u32 %p1, %r0, 0;
  setp.gt.or.f32 %p0, %f0, 0f358637bd, %p1;
  selp.f32 %f1, %f0, 0f358637bd, %p0;
  rsqrt.approx.ftz.f32 %f1, %f1;
  ret;
}
"#;
  assert!(has_rule(ptx_ftz_selp_or_bad, "ftz-norm-rsqrt", Severity::Warn));

  // 7. RegPressureReport::to_json includes peak_in_loop
  let module = ptx_vet::parser::parse_ptx(ptx_ftz_reused_scratch).expect("parse");
  let rep = ptx_vet::liveness_report::analyze_reg_pressure(&module.kernels[0], module.arch);
  let js = rep.to_json();
  assert!(js.contains("\"peak_in_loop\":false"), "missing peak_in_loop in JSON: {js}");

  // 8. PtxSyntaxInvalidRule: unary/transcendental/compare packed .f16x2/.bf16x2 immediates
  for bad_inst in [
    "neg.f16x2 %r0, 0x3c003c00;",
    "abs.bf16x2 %r0, 0x3f803f80;",
    "ex2.approx.f16x2 %r0, 0x3c003c00;",
    "tanh.approx.bf16x2 %r0, 0x3f803f80;",
    "set.eq.u32.f16x2 %r0, %r1, 0x3c003c00;",
  ] {
    let ptx = format!(
      ".version 8.8\n.target sm_90a\n.address_size 64\n.visible .entry k() .reqntid 128, 1, 1 {{\n  .reg .b32 %r<2>;\n  mov.b32 %r1, 0;\n  {bad_inst}\n  ret;\n}}\n"
    );
    assert!(
      has_rule(&ptx, "ptx-syntax-invalid", Severity::Reject),
      "expected ptx-syntax-invalid on: {bad_inst}"
    );
  }
}

#[test]
fn r3_rigor_regression_tests() {
  // 1. PtxSyntaxInvalidRule: NegImm and ConstInt on packed .f16x2/.bf16x2
  for bad_inst in [
    "add.f16x2 %r0, %r1, -1;",
    "add.f16x2 %r0, %r1, (0x3c00 << 16) | 0x3c00;",
    "fma.rn.f16x2 %r0, %r1, %r1, -1;",
    "neg.f16x2 %r0, -1;",
  ] {
    let ptx = format!(
      ".version 8.8\n.target sm_90a\n.address_size 64\n.visible .entry k() .reqntid 128, 1, 1 {{\n  .reg .b32 %r<2>;\n  mov.b32 %r1, 0;\n  {bad_inst}\n  ret;\n}}\n"
    );
    assert!(
      has_rule(&ptx, "ptx-syntax-invalid", Severity::Reject),
      "expected ptx-syntax-invalid on: {bad_inst}"
    );
  }

  // 2. NamedBarrierInvalidRule: lexical scope shadowing in find_local_guard (both FN and FP)
  let ptx_bar_shadow_bad = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry bar_shadow_bad() .reqntid 384, 1, 1 {
  .reg .u32 %r<2>;
  .reg .pred %p<1>;
  bar.sync 0;
  mov.u32 %r0, %tid.x;
  shr.u32 %r1, %r0, 7;
  setp.eq.u32 %p0, %r1, 0;
  {
    .reg .pred %p0;
    setp.ne.u32 %p0, %r1, 0;
  }
  @%p0 bar.sync %r1, 128;
  ret;
}
"#;
  assert!(has_rule(ptx_bar_shadow_bad, "named-barrier-invalid", Severity::Reject));

  let ptx_bar_shadow_good = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry bar_shadow_good() .reqntid 384, 1, 1 {
  .reg .u32 %r<2>;
  .reg .pred %p<1>;
  bar.sync 0;
  mov.u32 %r0, %tid.x;
  shr.u32 %r1, %r0, 7;
  setp.ne.u32 %p0, %r1, 0;
  {
    .reg .pred %p0;
    setp.eq.u32 %p0, %r1, 0;
  }
  @%p0 bar.sync %r1, 128;
  ret;
}
"#;
  assert!(!has_rule(ptx_bar_shadow_good, "named-barrier-invalid", Severity::Reject));

  // 3a. FtzNormRsqrtRule: .func param overwritten later must NOT treat entry param as constant
  let ptx_func_param = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .func (.reg .f32 %f_out) norm_fn(.reg .f32 %f_x, .reg .f32 %f_eps) {
  add.rn.f32 %f_x, %f_x, %f_eps;
  mov.f32 %f_eps, 0f3f800000;
  rsqrt.approx.ftz.f32 %f_out, %f_x;
  ret;
}
"#;
  let opts = VetOptions { check_device_funcs: true, ..Default::default() };
  let rep_fn = vet_ptx(ptx_func_param, &opts).expect("vet");
  assert!(rep_fn.findings.iter().any(|f| f.rule_id == "ftz-norm-rsqrt"));

  // 3b. FtzNormRsqrtRule: inner lexical scope mov.f32 must NOT leak to outer register
  let ptx_ftz_shadow = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry ftz_shadow(.param .f32 p_x, .param .f32 p_eps) .reqntid 128, 1, 1 {
  .reg .f32 %f<2>;
  ld.param.f32 %f0, [p_x];
  ld.param.f32 %f1, [p_eps];
  {
    .reg .f32 %f1;
    mov.f32 %f1, 0f358637bd;
  }
  add.rn.f32 %f0, %f0, %f1;
  rsqrt.approx.ftz.f32 %f0, %f0;
  ret;
}
"#;
  assert!(has_rule(ptx_ftz_shadow, "ftz-norm-rsqrt", Severity::Warn));

  // 3c. FtzNormRsqrtRule: multi-BB dominated floor propagates cleanly across branch
  let ptx_ftz_multibb = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry ftz_multibb(.param .f32 p_x, .param .u32 p_flag) .reqntid 128, 1, 1 {
  .reg .f32 %f<3>;
  .reg .u32 %r<1>;
  .reg .pred %p<1>;
  ld.param.f32 %f0, [p_x];
  ld.param.u32 %r0, [p_flag];
  setp.eq.u32 %p0, %r0, 0;
  add.rn.f32 %f1, %f0, 0f358637bd;
  @%p0 bra L_exit;
  rsqrt.approx.ftz.f32 %f2, %f1;
L_exit:
  ret;
}
"#;
  assert!(!has_rule(ptx_ftz_multibb, "ftz-norm-rsqrt", Severity::Warn));

  // 4a/4b/4c. FtzNormRsqrtRule: floored reg in fma addend, predicated rsqrt, U-suffix + selp.b32
  let ptx_ftz_idioms = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry ftz_idioms(.param .f32 p_x, .param .f32 p_eps) .reqntid 128, 1, 1 {
  .reg .f32 %f<8>;
  .reg .pred %p<2>;
  ld.param.f32 %f0, [p_x];
  ld.param.f32 %f1, [p_eps];
  max.f32 %f2, %f1, 0f358637bd;
  fma.rn.f32 %f3, %f0, 0f3b800000, %f2;
  rsqrt.approx.ftz.f32 %f4, %f3;
  setp.ge.f32 %p0, %f0, 0f358637bd;
  @%p0 rsqrt.approx.ftz.f32 %f5, %f0;
  mov.b32 %f6, 0x358637bdU;
  selp.b32 %f7, %f0, %f6, %p0;
  rsqrt.approx.ftz.f32 %f7, %f7;
  ret;
}
"#;
  assert!(!has_rule(ptx_ftz_idioms, "ftz-norm-rsqrt", Severity::Warn));
}

#[test]
fn r4_rigor_regression_tests() {
  // 1. PtxSyntaxInvalidRule: 4-operand .f16x2 set/setp boolean combiner allows immediate pred 0/1
  for ok_inst in [
    "set.eq.and.u32.f16x2 %r0, %r1, %r2, 1;",
    "setp.eq.and.f16x2 %p0, %r1, %r2, 1;",
    "set.eq.and.f16x2.f16x2 %r0, %r1, %r2, 1;",
  ] {
    let ptx = format!(
      ".version 8.8\n.target sm_90a\n.address_size 64\n.visible .entry k() .reqntid 128, 1, 1 {{\n  .reg .b32 %r<3>;\n  .reg .pred %p<1>;\n  mov.b32 %r1, 0;\n  mov.b32 %r2, 0;\n  {ok_inst}\n  ret;\n}}\n"
    );
    assert!(
      !has_rule(&ptx, "ptx-syntax-invalid", Severity::Reject),
      "unexpected ptx-syntax-invalid on valid PTX: {ok_inst}"
    );
  }
  // Operand 3 immediate on .bf16x2 still rejected by ptxas -> still rejects
  let ptx_bf16_imm3 = r#"
.version 8.8
.target sm_90a
.address_size 64
.visible .entry k() .reqntid 128, 1, 1 {
  .reg .b32 %r<3>;
  mov.b32 %r1, 0;
  mov.b32 %r2, 0;
  set.eq.and.u32.bf16x2 %r0, %r1, %r2, 1;
  ret;
}
"#;
  assert!(has_rule(ptx_bf16_imm3, "ptx-syntax-invalid", Severity::Reject));

  // 2a. FtzNormRsqrtRule: strictly monotone multi-guard setp converges without oscillation (no FP)
  let ptx_ftz_osc = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry ftz_osc(.param .u32 p_n, .param .f32 p_u) .reqntid 128, 1, 1 {
  .reg .u32 %r<3>;
  .reg .f32 %f<3>;
  .reg .pred %p<3>;
  ld.param.u32 %r0, [p_n];
  mov.u32 %r1, 0;
  mov.f32 %f0, 0f3f800000;
  mov.f32 %f1, 0f3f800000;
L_hdr:
  setp.ge.u32 %p2, %r1, %r0;
  @%p2 bra L_exit;
  and.b32 %r2, %r1, 1;
  setp.eq.u32 %p1, %r2, 0;
  @%p1 bra L_b1;
  ld.param.f32 %f1, [p_u];
  setp.gt.f32 %p0, 0f3f800000, %f1;
  bra L_join;
L_b1:
  setp.gt.f32 %p0, %f0, %f1;
L_join:
  selp.f32 %f1, 0f3f800000, %f1, %p0;
  add.u32 %r1, %r1, 1;
  bra L_hdr;
L_exit:
  rsqrt.approx.ftz.f32 %f2, %f1;
  ret;
}
"#;
  assert!(!has_rule(ptx_ftz_osc, "ftz-norm-rsqrt", Severity::Warn));

  // 2b. FtzNormRsqrtRule: 18-stage shift chain widens soundly past iter 16 (catches FN)
  let mut shift_ptx = String::from(
    ".version 8.8\n.target sm_120a\n.address_size 64\n.visible .entry ftz_shift17(.param .u32 p_n, .param .f32 p_eps) .reqntid 128, 1, 1 {\n  .reg .u32 %r<2>;\n  .reg .f32 %f<19>;\n  .reg .pred %p<1>;\n  ld.param.u32 %r0, [p_n];\n  mov.u32 %r1, 0;\n",
  );
  for i in 0..18 {
    shift_ptx.push_str(&format!("  mov.f32 %f{i}, 0f3f800000;\n"));
  }
  shift_ptx.push_str("L_loop:\n  rsqrt.approx.ftz.f32 %f18, %f17;\n");
  for i in (1..18).rev() {
    shift_ptx.push_str(&format!("  mov.f32 %f{i}, %f{};\n", i - 1));
  }
  shift_ptx.push_str(
    "  ld.param.f32 %f0, [p_eps];\n  add.u32 %r1, %r1, 1;\n  setp.lt.u32 %p0, %r1, %r0;\n  @%p0 bra L_loop;\n  ret;\n}\n",
  );
  assert!(has_rule(&shift_ptx, "ftz-norm-rsqrt", Severity::Warn));

  // 3a. FtzNormRsqrtRule: vector-lane .x write must NOT mark .y floored
  let ptx_ftz_vec = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry ftz_vec(.param .f32 p_eps) .reqntid 128, 1, 1 {
  .reg .v2 .f32 %vf;
  .reg .f32 %f_out;
  ld.param.f32 %vf.y, [p_eps];
  mov.f32 %vf.x, 0f3f800000;
  rsqrt.approx.ftz.f32 %f_out, %vf.y;
  ret;
}
"#;
  assert!(has_rule(ptx_ftz_vec, "ftz-norm-rsqrt", Severity::Warn));

  // 3b. NamedBarrierInvalidRule: vector-lane .x = 20 must NOT cause hard-reject FP on .y = 1
  let ptx_bar_vec_ok = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry bar_vec_ok() .reqntid 256, 1, 1 {
  .reg .v2 .u32 %vr;
  mov.u32 %vr.y, 1;
  mov.u32 %vr.x, 20;
  bar.sync %vr.y, 128;
  ret;
}
"#;
  assert!(!has_rule(ptx_bar_vec_ok, "named-barrier-invalid", Severity::Reject));
}

#[test]
fn r5_rigor_regression_tests() {
  // 1a. FtzNormRsqrtRule + parser: `!%p0` negated predicate on selp (FN + FP)
  let ptx_selp_neg_bad = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry ftz_selp_neg_bad(.param .f32 p_x) .reqntid 128, 1, 1 {
  .reg .f32 %f<2>;
  .reg .pred %p<1>;
  ld.param.f32 %f0, [p_x];
  setp.ge.f32 %p0, %f0, 0f358637bd;
  selp.f32 %f1, %f0, 0f358637bd, !%p0;
  rsqrt.approx.ftz.f32 %f1, %f1;
  ret;
}
"#;
  assert!(has_rule(ptx_selp_neg_bad, "ftz-norm-rsqrt", Severity::Warn));

  let ptx_selp_neg_good = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry ftz_selp_neg_good(.param .f32 p_x) .reqntid 128, 1, 1 {
  .reg .f32 %f<2>;
  .reg .pred %p<1>;
  ld.param.f32 %f0, [p_x];
  setp.ge.f32 %p0, %f0, 0f358637bd;
  selp.f32 %f1, 0f358637bd, %f0, !%p0;
  rsqrt.approx.ftz.f32 %f1, %f1;
  ret;
}
"#;
  assert!(!has_rule(ptx_selp_neg_good, "ftz-norm-rsqrt", Severity::Warn));

  // 1b. FtzNormRsqrtRule: setp %p0|_ sink preserves %p0 guard
  let ptx_setp_sink = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry ftz_setp_sink(.param .f32 p_x) .reqntid 128, 1, 1 {
  .reg .f32 %f<2>;
  .reg .pred %p<1>;
  ld.param.f32 %f0, [p_x];
  setp.ge.f32 %p0|_, %f0, 0f358637bd;
  selp.f32 %f1, %f0, 0f358637bd, %p0;
  rsqrt.approx.ftz.f32 %f1, %f1;
  ret;
}
"#;
  assert!(!has_rule(ptx_setp_sink, "ftz-norm-rsqrt", Severity::Warn));

  // 2. NamedBarrierInvalidRule: 9-stage shift chain widens cleanly (no stale [16..=16] FP)
  let mut bar_shift = String::from(
    ".version 8.8\n.target sm_120a\n.address_size 64\n.visible .entry bar_shift9(.param .u32 p_n) .reqntid 128, 1, 1 {\n  .reg .u32 %r<12>;\n  .reg .pred %p<2>;\n  ld.param.u32 %r10, [p_n];\n  mov.u32 %r11, 0;\n  mov.u32 %r0, 1;\n",
  );
  for i in 1..=9 {
    bar_shift.push_str(&format!("  mov.u32 %r{i}, 16;\n"));
  }
  bar_shift.push_str("L_loop:\n  setp.ge.u32 %p0, %r11, 9;\n  @%p0 bar.sync %r9, 128;\n");
  for i in (1..=9).rev() {
    bar_shift.push_str(&format!("  mov.u32 %r{i}, %r{};\n", i - 1));
  }
  bar_shift.push_str(
    "  add.u32 %r11, %r11, 1;\n  setp.lt.u32 %p1, %r11, %r10;\n  @%p1 bra L_loop;\n  ret;\n}\n",
  );
  assert!(!has_rule(&bar_shift, "named-barrier-invalid", Severity::Reject));

  // 3a. NamedBarrierInvalidRule: hoisted warp-spec guard across loop
  let ptx_hoisted_ws = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry bar_hoisted_ws(.param .u32 p_n) .reqntid 384, 1, 1 {
  .reg .u32 %r<4>;
  .reg .pred %p<2>;
  ld.param.u32 %r2, [p_n];
  mov.u32 %r3, 0;
  bar.sync 0;
  mov.u32 %r0, %tid.x;
  shr.u32 %r1, %r0, 7;
  setp.ne.u32 %p0, %r1, 0;
L_loop:
  @%p0 bar.sync %r1, 128;
  add.u32 %r3, %r3, 1;
  setp.lt.u32 %p1, %r3, %r2;
  @%p1 bra L_loop;
  ret;
}
"#;
  assert!(!has_rule(ptx_hoisted_ws, "named-barrier-invalid", Severity::Reject));

  // 3b. NamedBarrierInvalidRule: selp barrier clamping with predicate guards
  let ptx_selp_clamp_bar0 = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry bar_selp_clamp0() .reqntid 256, 1, 1 {
  .reg .u32 %r<3>;
  .reg .pred %p<1>;
  bar.sync 0;
  mov.u32 %r0, %tid.x;
  shr.u32 %r1, %r0, 7;
  setp.eq.u32 %p0, %r1, 0;
  selp.u32 %r2, 1, %r1, %p0;
  bar.sync %r2, 128;
  ret;
}
"#;
  assert!(!has_rule(ptx_selp_clamp_bar0, "named-barrier-invalid", Severity::Reject));

  let ptx_selp_clamp_max = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry bar_selp_clamp15() .reqntid 256, 1, 1 {
  .reg .u32 %r<4>;
  .reg .pred %p<2>;
  mov.u32 %r0, %tid.x;
  shr.u32 %r3, %r0, 3;
  setp.lt.u32 %p1, %r3, 16;
  selp.u32 %r3, %r3, 15, %p1;
  bar.sync %r3, 32;
  ret;
}
"#;
  assert!(!has_rule(ptx_selp_clamp_max, "named-barrier-invalid", Severity::Reject));

  // 4a. NamedBarrierInvalidRule: signed refine on [1..=0xffffffff]
  let ptx_s32_split = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry bar_s32_split(.param .u32 p_f) .reqntid 256, 1, 1 {
  .reg .u32 %r<4>;
  .reg .pred %p<3>;
  ld.param.u32 %r0, [p_f];
  setp.ne.u32 %p1, %r0, 0;
  mov.u32 %r1, 1;
  selp.u32 %r2, 0xffffffff, %r1, %p1;
  setp.lt.s32 %p0, %r2, 0;
  @%p0 bra L_skip;
  setp.ge.s32 %p2, %r2, 16;
  @%p2 bra L_skip;
  bar.sync %r2, 128;
L_skip:
  ret;
}
"#;
  assert!(!has_rule(ptx_s32_split, "named-barrier-invalid", Severity::Reject));

  // 4b. NamedBarrierInvalidRule: float add.f32 must NOT be evaluated as integer addition
  let ptx_f32_add = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry bar_f32_add() .reqntid 256, 1, 1 {
  .reg .b32 %r<3>;
  mov.b32 %r0, 0x40000000;
  add.f32 %r1, %r0, %r0;
  shr.u32 %r2, %r1, 27;
  bar.sync %r2, 128;
  ret;
}
"#;
  assert!(!has_rule(ptx_f32_add, "named-barrier-invalid", Severity::Reject));
}

#[test]
fn r6_rigor_regression_tests() {
  // 1. unguarded-gmem-tail-oob: selp with `!%p0` negated predicate operand
  let ptx_tail_neg_selp = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry tail_neg_selp(.param .u64 p_in, .param .u64 p_out, .param .u32 p_n) .reqntid 128, 1, 1 {
  .reg .u64 %rd<4>;
  .reg .u32 %r<8>;
  .reg .pred %p<1>;
  ld.param.u64 %rd0, [p_in];
  ld.param.u64 %rd1, [p_out];
  ld.param.u32 %r0, [p_n];
  mov.u32 %r1, %ctaid.x;
  mov.u32 %r2, %tid.x;
  mad.lo.u32 %r4, %r1, 128, %r2;
  sub.u32 %r5, %r0, 1;
  setp.lt.u32 %p0, %r4, %r0;
  selp.u32 %r6, %r5, %r4, !%p0;
  mad.wide.u32 %rd2, %r6, 4, %rd0;
  ld.global.u32 %r7, [%rd2];
  mad.wide.u32 %rd3, %r4, 4, %rd1;
  @%p0 st.global.u32 [%rd3], %r7;
  ret;
}
"#;
  assert!(!has_rule(ptx_tail_neg_selp, "unguarded-gmem-tail-oob", Severity::Reject));

  // 2. WarpSim::eval_pred_3val: `mov.pred %p1, !%p0;` tracks single active lane (non-vacuous 32-way baseline)
  let ptx_warp_neg_pred_unguarded = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry warp_neg_pred_bad(.param .u32 p_n) .reqntid 128, 1, 1 {
  .shared .align 16 .b8 smem[4096];
  .reg .u32 %r<6>;
  .reg .pred %p<3>;
  ld.param.u32 %r0, [p_n];
  mov.u32 %r1, %laneid;
  shl.b32 %r5, %r1, 7;
  mov.u32 %r2, smem;
  add.u32 %r2, %r2, %r5;
  mov.u32 %r3, 0;
  mov.u32 %r4, 42;
L_loop:
  st.shared.u32 [%r2], %r4;
  add.u32 %r3, %r3, 1;
  setp.lt.u32 %p2, %r3, %r0;
  @%p2 bra L_loop;
  ret;
}
"#;
  assert!(has_rule(ptx_warp_neg_pred_unguarded, "smem-bank-conflict-sim", Severity::Reject));

  let ptx_warp_neg_pred = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry warp_neg_pred(.param .u32 p_n) .reqntid 128, 1, 1 {
  .shared .align 16 .b8 smem[4096];
  .reg .u32 %r<6>;
  .reg .pred %p<3>;
  ld.param.u32 %r0, [p_n];
  mov.u32 %r1, %laneid;
  shl.b32 %r5, %r1, 7;
  mov.u32 %r2, smem;
  add.u32 %r2, %r2, %r5;
  mov.u32 %r3, 0;
  mov.u32 %r4, 42;
  setp.eq.u32 %p0, %r1, 0;
  mov.pred %p1, !%p0;
L_loop:
  @!%p1 st.shared.u32 [%r2], %r4;
  add.u32 %r3, %r3, 1;
  setp.lt.u32 %p2, %r3, %r0;
  @%p2 bra L_loop;
  ret;
}
"#;
  assert!(!has_rule(ptx_warp_neg_pred, "smem-bank-conflict-sim", Severity::Reject));

  // 3. CmpKind::refine: mixed signed/unsigned range [-1..=0x80000000] refined by setp.ge.u32
  let ptx_mixed_range = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry bar_mixed_range(.param .u32 p_f) .reqntid 256, 1, 1 {
  .reg .u32 %r<5>;
  .reg .pred %p<2>;
  ld.param.u32 %r4, [p_f];
  setp.ne.u32 %p0, %r4, 0;
  mov.u32 %r0, %tid.x;
  shr.u32 %r1, %r0, 7;
  sub.s32 %r2, %r1, 1;
  selp.u32 %r3, 0x80000000, %r2, %p0;
  setp.ge.u32 %p1, %r3, 16;
  @%p1 bra L_skip;
  bar.sync %r3, 128;
L_skip:
  ret;
}
"#;
  assert!(!has_rule(ptx_mixed_range, "named-barrier-invalid", Severity::Reject));

  // 4a & 4b. Predicated early-exit `@%p0 ret;` refinement in NamedBarrierInvalidRule & FtzNormRsqrtRule
  let ptx_bar_early_ret = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry bar_early_ret() .reqntid 384, 1, 1 {
  .reg .u32 %r<2>;
  .reg .pred %p<1>;
  bar.sync 0;
  mov.u32 %r0, %tid.x;
  shr.u32 %r1, %r0, 7;
  setp.eq.u32 %p0, %r1, 0;
  @%p0 ret;
  bar.sync %r1, 128;
  ret;
}
"#;
  assert!(!has_rule(ptx_bar_early_ret, "named-barrier-invalid", Severity::Reject));

  let ptx_ftz_early_ret = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry ftz_early_ret(.param .f32 p_x) .reqntid 128, 1, 1 {
  .reg .f32 %f<2>;
  .reg .pred %p<1>;
  ld.param.f32 %f0, [p_x];
  setp.lt.f32 %p0, %f0, 0f358637bd;
  @%p0 ret;
  rsqrt.approx.ftz.f32 %f1, %f0;
  ret;
}
"#;
  assert!(!has_rule(ptx_ftz_early_ret, "ftz-norm-rsqrt", Severity::Warn));

  // 5. Identity `and.b32` and `rem.u32` preserve non-zero lower bound [1..=2]
  let ptx_bar_and_rem_id = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry bar_and_rem_id() .reqntid 256, 1, 1 {
  .reg .u32 %r<5>;
  bar.sync 0;
  mov.u32 %r0, %tid.x;
  shr.u32 %r1, %r0, 7;
  add.u32 %r2, %r1, 1;
  and.b32 %r3, %r2, 15;
  bar.sync %r3, 128;
  rem.u32 %r4, %r2, 16;
  bar.sync %r4, 128;
  ret;
}
"#;
  assert!(!has_rule(ptx_bar_and_rem_id, "named-barrier-invalid", Severity::Reject));
}

#[test]
fn r7_rigor_regression_tests() {
  // 1. WarpSim::step_selp with immediate predicate `1` writes selected operand (no stale 32-way conflict)
  let ptx_selp_imm_pred = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry selp_imm_pred(.param .u32 p_n) .reqntid 128, 1, 1 {
  .shared .align 16 .b8 smem[4096];
  .reg .u32 %r<8>;
  .reg .pred %p<1>;
  ld.param.u32 %r0, [p_n];
  mov.u32 %r1, %laneid;
  shl.b32 %r2, %r1, 7;
  shl.b32 %r3, %r1, 2;
  mov.u32 %r5, smem;
  add.u32 %r4, %r5, %r2;
  add.u32 %r6, %r5, %r3;
  selp.u32 %r4, %r6, %r4, 1;
  mov.u32 %r7, 0;
L_loop:
  st.shared.u32 [%r4], %r7;
  add.u32 %r7, %r7, 1;
  setp.lt.u32 %p0, %r7, %r0;
  @%p0 bra L_loop;
  ret;
}
"#;
  assert!(!has_rule(ptx_selp_imm_pred, "smem-bank-conflict-sim", Severity::Reject));

  // 2. CmpKind::refine: unsigned ge 1 + le 15 on [-1..=1] (.reqntid 384 -> shr 7 in [0..=2] -> sub 1 in [-1..=1])
  let ptx_u32_no_zero_bridge = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry bar_u32_no_zero_bridge() .reqntid 384, 1, 1 {
  .reg .u32 %r<3>;
  .reg .pred %p<2>;
  bar.sync 0;
  mov.u32 %r0, %tid.x;
  shr.u32 %r1, %r0, 7;
  sub.s32 %r2, %r1, 1;
  setp.ge.u32 %p0, %r2, 1;
  @!%p0 bra L_skip;
  setp.le.u32 %p1, %r2, 15;
  @!%p1 bra L_skip;
  bar.sync %r2, 128;
L_skip:
  ret;
}
"#;
  assert!(!has_rule(ptx_u32_no_zero_bridge, "named-barrier-invalid", Severity::Reject));
  // Non-vacuity companion: prove %r2 is truly Bounded(1, 1) rather than Unknown
  let ptx_u32_no_zero_bridge_check = ptx_u32_no_zero_bridge.replace(
    "  bar.sync %r2, 128;",
    "  add.u32 %r2, %r2, 100;\n  bar.sync %r2, 128;",
  );
  assert!(has_rule(&ptx_u32_no_zero_bridge_check, "named-barrier-invalid", Severity::Reject));

  // 3a. 32-bit immediate truncation on and.b32 / rem.u32 (no FP on 0x10000000f / 0x100000010)
  let ptx_trunc_ok = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry bar_trunc_ok(.param .u32 p_x) .reqntid 128, 1, 1 {
  .reg .u32 %r<3>;
  ld.param.u32 %r0, [p_x];
  and.b32 %r1, %r0, 0x10000000f;
  bar.sync %r1, 128;
  rem.u32 %r2, %r0, 0x100000010;
  bar.sync %r2, 128;
  ret;
}
"#;
  assert!(!has_rule(ptx_trunc_ok, "named-barrier-invalid", Severity::Reject));

  // 3b. 32-bit immediate truncation on rem.u32 catches bar0 alias (0x100000002 -> mod 2 -> 0)
  let ptx_trunc_bar0_bad = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry bar_trunc_bad() .reqntid 256, 1, 1 {
  .reg .u32 %r<5>;
  bar.sync 0;
  mov.u32 %r0, %tid.x;
  shr.u32 %r1, %r0, 7;
  add.u32 %r2, %r1, 1;
  rem.u32 %r4, %r2, 0x100000002;
  bar.sync %r4, 128;
  ret;
}
"#;
  assert!(has_rule(ptx_trunc_bar0_bad, "named-barrier-invalid", Severity::Reject));
}

#[test]
fn r8_rigor_regression_tests() {
  // Monotone negative Bounded inputs on `and.b32` and `rem.u32`
  let ptx_neg_const_and_bad = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry bar_neg_and_bad() .reqntid 128, 1, 1 {
  .reg .s32 %r<2>;
  mov.s32 %r0, -1;
  and.b32 %r1, %r0, 31;
  bar.sync %r1, 128;
  ret;
}
"#;
  assert!(has_rule(ptx_neg_const_and_bad, "named-barrier-invalid", Severity::Reject));

  let ptx_neg_const_and_ok = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry bar_neg_and_ok() .reqntid 256, 1, 1 {
  .reg .s32 %r<2>;
  bar.sync 0;
  mov.s32 %r0, -1;
  and.b32 %r1, %r0, 15;
  bar.sync %r1, 128;
  ret;
}
"#;
  assert!(!has_rule(ptx_neg_const_and_ok, "named-barrier-invalid", Severity::Reject));

  let ptx_neg_const_rem_bad = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry bar_neg_rem_bad() .reqntid 128, 1, 1 {
  .reg .s32 %r<2>;
  mov.s32 %r0, -1;
  rem.u32 %r1, %r0, 32;
  bar.sync %r1, 128;
  ret;
}
"#;
  assert!(has_rule(ptx_neg_const_rem_bad, "named-barrier-invalid", Severity::Reject));

  let ptx_neg_range_and_bar0 = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry bar_neg_range_bar0() .reqntid 256, 1, 1 {
  .reg .s32 %r<4>;
  bar.sync 0;
  mov.u32 %r0, %tid.x;
  shr.u32 %r1, %r0, 7;
  sub.s32 %r2, %r1, 1;
  and.b32 %r3, %r2, 15;
  bar.sync %r3, 128;
  ret;
}
"#;
  assert!(has_rule(ptx_neg_range_and_bar0, "named-barrier-invalid", Severity::Reject));

  let ptx_neg_range_rem_oob = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry bar_neg_range_rem_oob() .reqntid 256, 1, 1 {
  .reg .s32 %r<4>;
  mov.u32 %r0, %tid.x;
  shr.u32 %r1, %r0, 7;
  sub.s32 %r2, %r1, 1;
  rem.u32 %r3, %r2, 32;
  bar.sync %r3, 128;
  ret;
}
"#;
  assert!(has_rule(ptx_neg_range_rem_oob, "named-barrier-invalid", Severity::Reject));
}
