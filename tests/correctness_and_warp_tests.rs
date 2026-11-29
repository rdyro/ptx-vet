use ptx_vet::parser::parse_ptx;
use ptx_vet::rules::Severity;
use ptx_vet::warp_sim::{analyze_warp_smem, diff_warp_layouts};
use ptx_vet::{vet_ptx, VetOptions};

fn has_rule(ptx: &str, rule_id: &str, sev: Severity) -> bool {
  let rep = vet_ptx(ptx, &VetOptions::default()).expect("parse failed");
  rep.findings.iter().any(|f| f.rule_id == rule_id && f.severity == sev)
}

#[test]
fn reg_def_use_safety_catches_undeclared_oob_arity_width_and_uninit() {
  // 1. Undeclared register %r99
  let ptx_undecl = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry k_undecl() {
  .reg .b32 %r<4>;
  mov.u32 %r0, 1;
  add.u32 %r1, %r0, %r99;
  ret;
}
"#;
  assert!(has_rule(ptx_undecl, "reg-def-use-safety", Severity::Reject));

  // 2. Out-of-bounds %r4 when .reg .b32 %r<4> (valid: 0..=3)
  let ptx_oob = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry k_oob() {
  .reg .b32 %r<4>;
  mov.u32 %r0, 1;
  mov.u32 %r4, %r0;
  ret;
}
"#;
  assert!(has_rule(ptx_oob, "reg-def-use-safety", Severity::Reject));

  // 3. Vector arity mismatch (.v4 expects 4 registers, got 2)
  let ptx_vec = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry k_vec(.param .u64 p) {
  .reg .b64 %rd<2>;
  .reg .b32 %r<4>;
  ld.param.u64 %rd0, [p];
  ld.global.v4.b32 {%r0, %r1}, [%rd0];
  ret;
}
"#;
  assert!(has_rule(ptx_vec, "reg-def-use-safety", Severity::Reject));

  // 4. ldmatrix.x4 arity mismatch (expects 4 dst regs, got 2)
  let ptx_ldm = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry k_ldm() {
  .shared .align 16 .b8 buf[512];
  .reg .b64 %rd<2>;
  .reg .b32 %r<4>;
  cvta.to.shared.u64 %rd0, buf;
  ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r0, %r1}, [%rd0];
  ret;
}
"#;
  assert!(has_rule(ptx_ldm, "reg-def-use-safety", Severity::Reject));

  // 5. Scalar register width mismatch (16-bit %rs used in 32-bit add.u32)
  let ptx_width = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry k_width() {
  .reg .b16 %rs<4>;
  mov.u16 %rs1, 1;
  mov.u16 %rs2, 2;
  add.u32 %rs0, %rs1, %rs2;
  ret;
}
"#;
  assert!(has_rule(ptx_width, "reg-def-use-safety", Severity::Reject));

  // 6. Uninitialized register read on full kernel (with ld.param)
  let ptx_uninit = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry k_uninit(.param .u64 out_p) {
  .reg .b64 %rd<2>;
  .reg .b32 %r<4>;
  ld.param.u64 %rd0, [out_p];
  add.u32 %r1, %r2, 1;
  st.global.u32 [%rd0], %r1;
  ret;
}
"#;
  assert!(has_rule(ptx_uninit, "reg-def-use-safety", Severity::Reject));

  // 7. Clean kernel (including LLVM half-defined pack mov.b32 %r, {%rs_def, %rs_undef}) passes!
  let ptx_clean = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry k_clean(.param .u64 out_p) {
  .reg .b64 %rd<2>;
  .reg .b32 %r<4>;
  .reg .b16 %rs<4>;
  ld.param.u64 %rd0, [out_p];
  mov.u16 %rs0, 7;
  mov.b32 %r0, {%rs0, %rs1};
  st.global.u32 [%rd0], %r0;
  ret;
}
"#;
  assert!(!has_rule(ptx_clean, "reg-def-use-safety", Severity::Reject));
}

#[test]
fn divergent_sync_hazard_rejects_lane_pred_and_allows_warp_uniform_and_tma() {
  // 1. Lane-divergent bar.sync -> REJECT
  let ptx_div_bar = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry k_div_bar() {
  .reg .b32 %r<2>;
  .reg .pred %p<2>;
  mov.u32 %r0, %laneid;
  setp.lt.u32 %p0, %r0, 16;
  @%p0 bar.sync 0;
  ret;
}
"#;
  assert!(has_rule(ptx_div_bar, "divergent-sync-hazard", Severity::Reject));

  // 2. elect.sync predicating ldmatrix.sync -> REJECT
  let ptx_div_ldm = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry k_div_ldm() {
  .shared .align 16 .b8 buf[512];
  .reg .b64 %rd<2>;
  .reg .b32 %r<4>;
  .reg .pred %p<2>;
  cvta.to.shared.u64 %rd0, buf;
  elect.sync _|%p0, 0xffffffff;
  @%p0 ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r0, %r1, %r2, %r3}, [%rd0];
  ret;
}
"#;
  assert!(has_rule(ptx_div_ldm, "divergent-sync-hazard", Severity::Reject));

  // 3. Warp-uniform (%tid.x >> 5) predicating bar.sync -> PASS
  let ptx_warp_uni = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry k_warp_uni() {
  .reg .b32 %r<2>;
  .reg .pred %p<2>;
  mov.u32 %r0, %tid.x;
  shr.u32 %r1, %r0, 5;
  setp.eq.u32 %p0, %r1, 0;
  @%p0 bar.sync 1, 32;
  ret;
}
"#;
  assert!(!has_rule(ptx_warp_uni, "divergent-sync-hazard", Severity::Reject));

  // 4. elect.sync predicating TMA bulk copy (single-lane guard) -> PASS
  let ptx_tma_elect = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry k_tma_elect(.param .u64 desc) {
  .shared .align 128 .b8 buf[4096];
  .reg .b64 %rd<2>;
  .reg .b32 %r<4>;
  .reg .pred %p<2>;
  ld.param.u64 %rd0, [desc];
  mov.u32 %r0, 0;
  mov.u32 %r1, 0;
  mov.u32 %r2, buf;
  elect.sync _|%p0, 0xffffffff;
  @%p0 cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%rd0, {%r0, %r1}], [%r2];
  ret;
}
"#;
  assert!(!has_rule(ptx_tma_elect, "divergent-sync-hazard", Severity::Reject));
}

#[test]
fn tma_store_ordering_hazard_requires_fence_proxy_async() {
  // Missing fence.proxy.async between st.shared and TMA store -> REJECT
  let ptx_missing_fence = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry k_tma_no_fence(.param .u64 desc) {
  .shared .align 128 .b8 buf[1024];
  .reg .b64 %rd<2>;
  .reg .b32 %r<4>;
  ld.param.u64 %rd0, [desc];
  mov.u32 %r0, 0;
  mov.u32 %r1, 42;
  mov.u32 %r2, buf;
  st.shared.b32 [buf], %r1;
  bar.sync 0;
  cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%rd0, {%r0, %r0}], [%r2];
  ret;
}
"#;
  assert!(has_rule(ptx_missing_fence, "tma-store-ordering-hazard", Severity::Reject));

  // With fence.proxy.async.shared::cta -> PASS
  let ptx_with_fence = ptx_missing_fence.replace("bar.sync 0;", "fence.proxy.async.shared::cta;\n  bar.sync 0;");
  assert!(!has_rule(&ptx_with_fence, "tma-store-ordering-hazard", Severity::Reject));
}

#[test]
fn smem_static_oob_catches_overflow_and_ignores_dynamic_anchors() {
  // Static array [1024] accessed at +1022 with 4B load -> REJECT (1022..1026 > 1024)
  let ptx_oob = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry k_oob() {
  .shared .align 16 .b8 buf[1024];
  .reg .b32 %r<2>;
  ld.shared.b32 %r0, [buf+1022];
  ret;
}
"#;
  assert!(has_rule(ptx_oob, "smem-static-oob", Severity::Reject));

  // In-bounds [buf+1020] (1020..1024 <= 1024) -> PASS
  let ptx_ok = ptx_oob.replace("[buf+1022]", "[buf+1020]");
  assert!(!has_rule(&ptx_ok, "smem-static-oob", Severity::Reject));

  // NVPTX demoted dynamic SMEM anchor (non-array `.shared .align 16 .b8 __dynamic_shmem__0;`) -> PASS
  let ptx_dyn = r#"
.version 8.5
.target sm_100a
.address_size 64
.extern .shared .align 16 .b8 ext_smem[];
.shared .align 16 .b8 __dynamic_shmem__0;
.visible .entry k_dyn() {
  .reg .b32 %r<3>;
  ld.shared.b32 %r0, [ext_smem+4096];
  ld.shared.b32 %r1, [__dynamic_shmem__0+4096];
  ret;
}
"#;
  assert!(!has_rule(ptx_dyn, "smem-static-oob", Severity::Reject));
}

#[test]
fn smem_bank_conflict_sim_distinguishes_unswizzled_vs_swizzled_and_misaligned() {
  // 1. Unswizzled 8-way ldmatrix inside loop (row stride = 128B -> all 8 rows hit banks 0..3!) -> REJECT
  let ptx_8way = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry k_8way() {
  .shared .align 128 .b8 buf[4096];
  .reg .b64 %rd<4>;
  .reg .b32 %r<10>;
  .reg .pred %p<2>;
  cvta.to.shared.u64 %rd0, buf;
  mov.u32 %r0, %laneid;
  shl.b32 %r1, %r0, 7;
  cvt.u64.u32 %rd1, %r1;
  add.u64 %rd2, %rd0, %rd1;
  mov.u32 %r8, 0;
L_loop:
  ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r4, %r5, %r6, %r7}, [%rd2];
  add.u32 %r8, %r8, 1;
  setp.lt.u32 %p0, %r8, 8;
  @%p0 bra L_loop;
  ret;
}
"#;
  assert!(has_rule(ptx_8way, "smem-bank-conflict-sim", Severity::Reject));
  let m = parse_ptx(ptx_8way).unwrap();
  let sum = analyze_warp_smem(&m.kernels[0], 0);
  assert_eq!(sum.max_loop_bank_ways, 8);

  // 2. Swizzled 1-way ldmatrix inside loop (row_off = row * 128 + ((row & 7) << 4)) -> PASS (1-way!)
  let ptx_swiz = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry k_swiz() {
  .shared .align 128 .b8 buf[4096];
  .reg .b64 %rd<4>;
  .reg .b32 %r<12>;
  .reg .pred %p<2>;
  cvta.to.shared.u64 %rd0, buf;
  mov.u32 %r0, %laneid;
  shl.b32 %r1, %r0, 7;
  and.b32 %r2, %r0, 7;
  shl.b32 %r3, %r2, 4;
  xor.b32 %r9, %r1, %r3;
  cvt.u64.u32 %rd1, %r9;
  add.u64 %rd2, %rd0, %rd1;
  mov.u32 %r8, 0;
L_loop:
  ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r4, %r5, %r6, %r7}, [%rd2];
  add.u32 %r8, %r8, 1;
  setp.lt.u32 %p0, %r8, 8;
  @%p0 bra L_loop;
  ret;
}
"#;
  assert!(!has_rule(ptx_swiz, "smem-bank-conflict-sim", Severity::Reject));
  assert!(!has_rule(ptx_swiz, "smem-bank-conflict-sim", Severity::Warn));
  let ms = parse_ptx(ptx_swiz).unwrap();
  let ss = analyze_warp_smem(&ms.kernels[0], 0);
  assert_eq!(ss.max_loop_bank_ways, 1);

  // 3. Misaligned ldmatrix (+4 bytes, not 16B aligned) -> REJECT
  let ptx_misalign = ptx_swiz.replace("[%rd2]", "[%rd2+4]");
  assert!(has_rule(&ptx_misalign, "smem-bank-conflict-sim", Severity::Reject));
}

#[test]
fn diff_warp_layouts_verifies_smem_to_mma_and_st_shared_vs_stmatrix_epilogue() {
  // Test A: 4x ld.shared.b8 + pack vs 1x ld.shared.b32 feeding mma.sync -> MATCH!
  let ptx_b8 = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry k_b8() {
  .shared .align 128 .b8 buf[4096];
  .reg .b64 %rd<4>;
  .reg .b32 %r<16>;
  .reg .b16 %rs<4>;
  cvta.to.shared.u64 %rd0, buf;
  mov.u32 %r0, %laneid;
  shl.b32 %r1, %r0, 2;
  cvt.u64.u32 %rd1, %r1;
  add.u64 %rd2, %rd0, %rd1;
  ld.shared.u8 %rs0, [%rd2+0];
  ld.shared.u8 %rs1, [%rd2+1];
  ld.shared.u8 %rs2, [%rd2+2];
  ld.shared.u8 %rs3, [%rd2+3];
  mov.b32 %r2, {%rs0, %rs1, %rs2, %rs3};
  mov.u32 %r10, 0;
  mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%r10,%r11,%r12,%r13}, {%r2,%r2,%r2,%r2}, {%r2,%r2}, {%r10,%r10,%r10,%r10};
  ret;
}
"#;
  let ptx_b32 = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry k_b32() {
  .shared .align 128 .b8 buf[4096];
  .reg .b64 %rd<4>;
  .reg .b32 %r<16>;
  cvta.to.shared.u64 %rd0, buf;
  mov.u32 %r0, %laneid;
  shl.b32 %r1, %r0, 2;
  cvt.u64.u32 %rd1, %r1;
  add.u64 %rd2, %rd0, %rd1;
  ld.shared.b32 %r2, [%rd2];
  mov.u32 %r10, 0;
  mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%r10,%r11,%r12,%r13}, {%r2,%r2,%r2,%r2}, {%r2,%r2}, {%r10,%r10,%r10,%r10};
  ret;
}
"#;
  let rep_ok = diff_warp_layouts(ptx_b8, ptx_b32, 0).unwrap();
  assert!(rep_ok.matched, "expected 4x b8 pack == 1x b32 load, got {:?}", rep_ok.mismatches);
  assert_eq!(rep_ok.mma_ops_compared, 1);

  // Swap bytes 2 and 3 -> MISMATCH on every lane!
  let ptx_bad = ptx_b8.replace("mov.b32 %r2, {%rs0, %rs1, %rs2, %rs3};", "mov.b32 %r2, {%rs0, %rs1, %rs3, %rs2};");
  let rep_bad = diff_warp_layouts(ptx_b32, &ptx_bad, 0).unwrap();
  assert!(!rep_bad.matched);
  assert!(!rep_bad.mismatches.is_empty());

  // Test B: Acc -> SMEM epilogue: 4x st.shared.b32 vs 1x stmatrix.sync.aligned.m8n8.x4.shared.b16!
  // For a 32-row x 16B-wide SMEM buffer (row stride = 16B):
  //   stmatrix.x4 writes matrix m (0..4), lane l -> row = m*8 + l/4, col_off = (l%4)*4 (4 bytes).
  //   Equivalent st.shared.b32 for matrix m writes at addr = (m*8 + l/4)*16 + (l%4)*4 = m*128 + l*4!
  let ptx_st_shared = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry k_epi_st() {
  .shared .align 128 .b8 out[512];
  .reg .b64 %rd<4>;
  .reg .b32 %r<16>;
  mov.u32 %r0, 0;
  mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%r4,%r5,%r6,%r7}, {%r0,%r0,%r0,%r0}, {%r0,%r0}, {%r0,%r0,%r0,%r0};
  mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%r8,%r9,%r10,%r11}, {%r0,%r0,%r0,%r0}, {%r0,%r0}, {%r0,%r0,%r0,%r0};
  cvt.rn.f16x2.f32 %r12, %r5, %r4;
  cvt.rn.f16x2.f32 %r13, %r7, %r6;
  cvt.rn.f16x2.f32 %r14, %r9, %r8;
  cvt.rn.f16x2.f32 %r15, %r11, %r10;
  cvta.to.shared.u64 %rd0, out;
  mov.u32 %r1, %laneid;
  shl.b32 %r2, %r1, 2;
  cvt.u64.u32 %rd1, %r2;
  add.u64 %rd2, %rd0, %rd1;
  st.shared.b32 [%rd2+0], %r12;
  st.shared.b32 [%rd2+128], %r13;
  st.shared.b32 [%rd2+256], %r14;
  st.shared.b32 [%rd2+384], %r15;
  ret;
}
"#;
  let ptx_stmatrix = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry k_epi_stmatrix() {
  .shared .align 128 .b8 out[512];
  .reg .b64 %rd<4>;
  .reg .b32 %r<16>;
  mov.u32 %r0, 0;
  mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%r4,%r5,%r6,%r7}, {%r0,%r0,%r0,%r0}, {%r0,%r0}, {%r0,%r0,%r0,%r0};
  mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%r8,%r9,%r10,%r11}, {%r0,%r0,%r0,%r0}, {%r0,%r0}, {%r0,%r0,%r0,%r0};
  cvt.rn.f16x2.f32 %r12, %r5, %r4;
  cvt.rn.f16x2.f32 %r13, %r7, %r6;
  cvt.rn.f16x2.f32 %r14, %r9, %r8;
  cvt.rn.f16x2.f32 %r15, %r11, %r10;
  cvta.to.shared.u64 %rd0, out;
  mov.u32 %r1, %laneid;
  shl.b32 %r2, %r1, 4;
  cvt.u64.u32 %rd1, %r2;
  add.u64 %rd2, %rd0, %rd1;
  stmatrix.sync.aligned.m8n8.x4.shared.b16 [%rd2], {%r12, %r13, %r14, %r15};
  ret;
}
"#;
  let rep_epi = diff_warp_layouts(ptx_st_shared, ptx_stmatrix, 0).unwrap();
  assert!(rep_epi.matched, "expected st.shared.b32 == stmatrix.x4, got {:?}", rep_epi.mismatches);
  assert_eq!(rep_epi.smem_bytes_compared, 512);

  // Swap %r13 and %r14 in stmatrix -> MISMATCH!
  let ptx_stmatrix_bad = ptx_stmatrix.replace("{%r12, %r13, %r14, %r15}", "{%r12, %r14, %r13, %r15}");
  let rep_epi_bad = diff_warp_layouts(ptx_st_shared, &ptx_stmatrix_bad, 0).unwrap();
  assert!(!rep_epi_bad.matched);
  assert_eq!(rep_epi_bad.mismatches[0].kind, "smem_store");
}

#[test]
fn code_rigor_r1_regressions_32way_warp_spec_mul_hi_m16n16_div_bra_multi_shared() {
  // 1. 32-way SMEM bank conflict must NOT panic (was OOB on seen_words[16] for >=18-way!).
  let ptx_32way = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry k_32way() {
  .shared .align 128 .b8 buf[8192];
  .reg .b64 %rd<4>;
  .reg .b32 %r<8>;
  .reg .pred %p<2>;
  cvta.to.shared.u64 %rd0, buf;
  mov.u32 %r0, %laneid;
  shl.b32 %r1, %r0, 7;
  cvt.u64.u32 %rd1, %r1;
  add.u64 %rd2, %rd0, %rd1;
  mov.u32 %r4, 0;
L_loop:
  ld.shared.b32 %r2, [%rd2];
  add.u32 %r4, %r4, 1;
  setp.lt.u32 %p0, %r4, 4;
  @%p0 bra L_loop;
  ret;
}
"#;
  let m32 = parse_ptx(ptx_32way).unwrap();
  let s32 = analyze_warp_smem(&m32.kernels[0], 0);
  assert_eq!(s32.max_loop_bank_ways, 32);
  assert!(has_rule(ptx_32way, "smem-bank-conflict-sim", Severity::Reject));

  // 2. Warp-specialized CFG pruning: warp 0 takes producer branch, skipping consumer `warp_id - 1` underflow!
  let ptx_ws = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry k_ws() {
  .shared .align 128 .b8 buf[4096];
  .reg .b64 %rd<4>;
  .reg .b32 %r<10>;
  .reg .pred %p<2>;
  cvta.to.shared.u64 %rd0, buf;
  mov.u32 %r0, %tid.x;
  shr.u32 %r1, %r0, 5;
  setp.eq.u32 %p0, %r1, 0;
  @%p0 bra L_prod;
  sub.u32 %r2, %r1, 1;
  shl.b32 %r3, %r2, 4;
  add.u32 %r3, %r3, 4;
  cvt.u64.u32 %rd1, %r3;
  add.u64 %rd2, %rd0, %rd1;
  ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r4,%r5,%r6,%r7}, [%rd2];
L_prod:
  ret;
}
"#;
  assert!(!has_rule(ptx_ws, "smem-bank-conflict-sim", Severity::Reject));

  // 3. Blackwell ldmatrix.m16n16.x2 (takes 4 regs, not 2) must PASS reg-def-use-safety.
  let ptx_m16 = r#"
.version 8.6
.target sm_100a
.address_size 64
.visible .entry k_m16() {
  .shared .align 128 .b8 buf[2048];
  .reg .b32 %r<6>;
  mov.u32 %r4, buf;
  ldmatrix.sync.aligned.m16n16.x2.trans.shared::cta.b8 {%r0, %r1, %r2, %r3}, [%r4];
  ret;
}
"#;
  assert!(!has_rule(ptx_m16, "reg-def-use-safety", Severity::Reject));

  // 4. Divergent branch around bar.sync (`@%p_div bra L_skip; bar.sync 0; L_skip:`) -> REJECT;
  //    whereas `if (elect) { tma; } bar.sync 0;` (post-dominates!) -> PASS.
  let ptx_div_bra = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry k_div_bra() {
  .reg .b32 %r<2>;
  .reg .pred %p<2>;
  mov.u32 %r0, %laneid;
  setp.lt.u32 %p0, %r0, 16;
  @%p0 bra L_skip;
  bar.sync 0;
L_skip:
  ret;
}
"#;
  assert!(has_rule(ptx_div_bra, "divergent-sync-hazard", Severity::Reject));

  let ptx_postdom_bar = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry k_postdom_bar() {
  .reg .b32 %r<2>;
  .reg .pred %p<2>;
  elect.sync _|%p0, 0xffffffff;
  @!%p0 bra L_after;
  mov.u32 %r0, 1;
L_after:
  bar.sync 0;
  ret;
}
"#;
  assert!(!has_rule(ptx_postdom_bar, "divergent-sync-hazard", Severity::Reject));

  // 5. Multi-var .shared declaration + compound `[a + 4 * 32]` OOB + local-over-global shadowing.
  let ptx_multi_shared = r#"
.version 8.5
.target sm_90
.address_size 64
.shared .align 16 .b8 shadowed[64];
.visible .entry k_ms() {
  .shared .align 16 .b8 shadowed[4096];
  .shared .align 16 .b8 a[128], b[256];
  .reg .b32 %r<4>;
  ld.shared.b32 %r0, [shadowed+128];
  ld.shared.b32 %r1, [a+4*32];
  ret;
}
"#;
  assert!(has_rule(ptx_multi_shared, "smem-static-oob", Severity::Reject));
  let ptx_multi_ok = ptx_multi_shared.replace("[a+4*32]", "[b+252]");
  assert!(!has_rule(&ptx_multi_ok, "smem-static-oob", Severity::Reject));

  // 6. TMA ordering catches atom.shared and rejects predicated / global-only fence.proxy.async.
  let ptx_atom_tma = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry k_atom_tma(.param .u64 desc) {
  .shared .align 128 .b8 buf[1024];
  .reg .b64 %rd<2>;
  .reg .b32 %r<4>;
  .reg .pred %p<2>;
  ld.param.u64 %rd0, [desc];
  mov.u32 %r0, 0;
  mov.u32 %r2, buf;
  atom.shared.add.u32 %r1, [buf], 1;
  fence.proxy.async.global;
  cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%rd0, {%r0, %r0}], [%r2];
  ret;
}
"#;
  assert!(has_rule(ptx_atom_tma, "tma-store-ordering-hazard", Severity::Reject));

  // 7. Vacuous diff_warp_layouts (0 mma ops, 0 SMEM store bytes) must NOT silently match!
  let ptx_empty = ".version 8.5\n.target sm_90\n.address_size 64\n.visible .entry k() { ret; }\n";
  let vac = diff_warp_layouts(ptx_empty, ptx_empty, 0).unwrap();
  assert!(!vac.matched);
  assert_eq!(vac.mismatches[0].kind, "no_comparable_ops");
}

#[test]
fn code_rigor_r2_regressions_loop_exit_m16n16_inplace_fp_2d_cta_and_warp_setp() {
  // 1. Counted loop exit must NEVER be pruned: post-loop misaligned st.shared MUST be caught!
  let ptx_loop_epi = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry k_loop_epi() {
  .shared .align 128 .b8 buf[4096];
  .reg .b64 %rd<4>;
  .reg .b32 %r<8>;
  .reg .pred %p<2>;
  cvta.to.shared.u64 %rd0, buf;
  mov.u32 %r0, %laneid;
  shl.b32 %r1, %r0, 4;
  cvt.u64.u32 %rd1, %r1;
  add.u64 %rd2, %rd0, %rd1;
  mov.u32 %r4, 0;
L_loop:
  add.u32 %r4, %r4, 1;
  setp.lt.u32 %p0, %r4, 8;
  @%p0 bra L_loop;
  st.shared.v4.b32 [%rd2+4], {%r0, %r0, %r0, %r0};
  ret;
}
"#;
  assert!(has_rule(ptx_loop_epi, "smem-bank-conflict-sim", Severity::Reject));

  // 2. 8-reg Blackwell m16n16.x4 ldmatrix in diff_warp_layouts must NOT panic!
  let ptx_m16_x4 = r#"
.version 8.6
.target sm_100a
.address_size 64
.visible .entry k_m16_x4() {
  .shared .align 128 .b8 buf[4096];
  .reg .b32 %r<10>;
  mov.u32 %r8, buf;
  ldmatrix.sync.aligned.m16n16.x4.trans.shared::cta.b8 {%r0,%r1,%r2,%r3,%r4,%r5,%r6,%r7}, [%r8];
  ret;
}
"#;
  let _ = diff_warp_layouts(ptx_m16_x4, ptx_m16_x4, 0).unwrap();

  // 3. In-place FP scaling `mul.f32 %r4, %r4, %r0` preserves acc tags through epilogue diff!
  let ptx_inplace_scale = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry k_scale() {
  .shared .align 128 .b8 out[512];
  .reg .b64 %rd<4>;
  .reg .b32 %r<10>;
  mov.u32 %r0, 0;
  mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%r4,%r5,%r6,%r7}, {%r0,%r0,%r0,%r0}, {%r0,%r0}, {%r0,%r0,%r0,%r0};
  mul.f32 %r4, %r4, %r0;
  mul.f32 %r5, %r5, %r0;
  cvt.rn.f16x2.f32 %r8, %r5, %r4;
  cvta.to.shared.u64 %rd0, out;
  mov.u32 %r1, %laneid;
  shl.b32 %r2, %r1, 2;
  cvt.u64.u32 %rd1, %r2;
  add.u64 %rd2, %rd0, %rd1;
  st.shared.b32 [%rd2], %r8;
  ret;
}
"#;
  let rep_sc = diff_warp_layouts(ptx_inplace_scale, ptx_inplace_scale, 0).unwrap();
  assert!(rep_sc.matched && rep_sc.smem_bytes_compared == 128, "rep={rep_sc:?}");

  // 4. Warp-boundary `setp.lt.u32 %p, %tid, 128` -> PASS; non-multiple `div %tid, 48` -> REJECT!
  let ptx_wg_setp = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry k_wg() {
  .reg .b32 %r<2>;
  .reg .pred %p<2>;
  mov.u32 %r0, %tid.x;
  setp.lt.u32 %p0, %r0, 128;
  @%p0 bra L_wg0;
  bar.sync 1, 128;
L_wg0:
  ret;
}
"#;
  assert!(!has_rule(ptx_wg_setp, "divergent-sync-hazard", Severity::Reject));

  let ptx_div48 = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry k_div48() {
  .reg .b32 %r<3>;
  .reg .pred %p<2>;
  mov.u32 %r0, %tid.x;
  div.u32 %r1, %r0, 48;
  setp.eq.u32 %p0, %r1, 0;
  @%p0 bar.sync 0;
  ret;
}
"#;
  assert!(has_rule(ptx_div48, "divergent-sync-hazard", Severity::Reject));

  // 5. 2D CTA `.reqntid 4, 32, 1`: `tid.x * 128 + tid.y * 4` is 4-way (Warn), NOT 32-way (Reject)!
  let ptx_2d_cta = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry k_2d()
.reqntid 4, 32, 1
{
  .shared .align 128 .b8 buf[4096];
  .reg .b64 %rd<4>;
  .reg .b32 %r<8>;
  .reg .pred %p<2>;
  cvta.to.shared.u64 %rd0, buf;
  mov.u32 %r0, %tid.x;
  mov.u32 %r1, %tid.y;
  shl.b32 %r2, %r0, 7;
  shl.b32 %r3, %r1, 2;
  add.u32 %r4, %r2, %r3;
  cvt.u64.u32 %rd1, %r4;
  add.u64 %rd2, %rd0, %rd1;
  mov.u32 %r5, 0;
L_loop:
  ld.shared.b32 %r6, [%rd2];
  add.u32 %r5, %r5, 1;
  setp.lt.u32 %p0, %r5, 4;
  @%p0 bra L_loop;
  ret;
}
"#;
  let m2d = parse_ptx(ptx_2d_cta).unwrap();
  assert_eq!(analyze_warp_smem(&m2d.kernels[0], 0).max_loop_bank_ways, 4);
  assert!(!has_rule(ptx_2d_cta, "smem-bank-conflict-sim", Severity::Reject));
  assert!(has_rule(ptx_2d_cta, "smem-bank-conflict-sim", Severity::Warn));

  // 6. Mixed-precision mma.sync.m16n8k16.f16.f16.f16.f32 (D={2}, A={4}, B={2}, C={4}) -> PASS!
  let ptx_mma_mixed = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry k_mma_mixed() {
  .reg .b32 %r<10>;
  .reg .f32 %f<4>;
  mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f32 {%r0,%r1}, {%r2,%r3,%r4,%r5}, {%r6,%r7}, {%f0,%f1,%f2,%f3};
  ret;
}
"#;
  assert!(!has_rule(ptx_mma_mixed, "reg-def-use-safety", Severity::Reject));
}

#[test]
fn code_rigor_r3_regressions_subwarp_mask_b128_fp8_cvt_mad_f32_pmask_and_m16n16_lanes() {
  // 1. Sub-warp bar.warp.sync & shfl.sync with partial membermask -> PASS!
  let ptx_subwarp = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry k_subwarp() {
  .reg .b32 %r<3>;
  .reg .pred %p<2>;
  mov.u32 %r0, %laneid;
  setp.lt.u32 %p0, %r0, 16;
  @!%p0 bra L_skip;
  bar.warp.sync 0x0000ffff;
L_skip:
  @%p0 shfl.sync.down.b32 %r1, %r0, 1, 31, 0x0000ffff;
  ret;
}
"#;
  assert!(!has_rule(ptx_subwarp, "divergent-sync-hazard", Severity::Reject));

  // 2. .b128 shr / mul.hi must NOT shift-overflow panic in WarpSim.
  let ptx_b128 = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry k_b128() {
  .shared .align 16 .b8 buf[256];
  .reg .b128 %q<3>;
  .reg .b32 %r<2>;
  mov.u32 %r0, 64;
  shr.b128 %q1, %q0, 64;
  mul.hi.b128 %q2, %q0, %q0;
  ld.shared.b32 %r1, [buf];
  ret;
}
"#;
  let m128 = parse_ptx(ptx_b128).unwrap();
  let _ = analyze_warp_smem(&m128.kernels[0], 0);

  // 3. FP8 packed cvt.rn.satfinite.e4m3x2.f32 tracks BOTH sources (1 byte each) + mad.rn.f32 preserves acc tags!
  let ptx_fp8_a = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry k_fp8() {
  .shared .align 128 .b8 out[512];
  .reg .b64 %rd<4>;
  .reg .b32 %r<10>;
  .reg .b16 %rs<2>;
  mov.u32 %r0, 0;
  mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%r4,%r5,%r6,%r7}, {%r0,%r0,%r0,%r0}, {%r0,%r0}, {%r0,%r0,%r0,%r0};
  mad.rn.f32 %r4, %r4, %r0, %r0;
  mad.rn.f32 %r5, %r5, %r0, %r0;
  cvt.rn.satfinite.e4m3x2.f32 %rs0, %r5, %r4;
  cvta.to.shared.u64 %rd0, out;
  mov.u32 %r1, %laneid;
  shl.b32 %r2, %r1, 1;
  cvt.u64.u32 %rd1, %r2;
  add.u64 %rd2, %rd0, %rd1;
  st.shared.b16 [%rd2], %rs0;
  ret;
}
"#;
  let ptx_fp8_b = ptx_fp8_a.replace("cvt.rn.satfinite.e4m3x2.f32 %rs0, %r5, %r4;", "cvt.rn.satfinite.e4m3x2.f32 %rs0, %r7, %r4;");
  let rep_fp8_ok = diff_warp_layouts(ptx_fp8_a, ptx_fp8_a, 0).unwrap();
  assert!(rep_fp8_ok.matched && rep_fp8_ok.smem_bytes_compared == 64, "rep={rep_fp8_ok:?}");
  let rep_fp8_bad = diff_warp_layouts(ptx_fp8_a, &ptx_fp8_b, 0).unwrap();
  assert!(!rep_fp8_bad.matched, "swapping upper FP8 source must mismatch!");

  // 4. User register `%pmask` must NOT be swallowed as a `%pm` special register!
  let ptx_pmask = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry k_pmask() {
  .reg .b32 %r<2>;
  .reg .pred %pmask;
  mov.u32 %r0, %laneid;
  setp.lt.u32 %pmask, %r0, 16;
  @%pmask bar.sync 0;
  ret;
}
"#;
  assert!(has_rule(ptx_pmask, "divergent-sync-hazard", Severity::Reject));

  // 5. Blackwell m16n16.x1 upper lanes 8..15 misalignment MUST be caught!
  let ptx_m16_upper = r#"
.version 8.6
.target sm_100a
.address_size 64
.visible .entry k_m16_upper() {
  .shared .align 128 .b8 buf[4096];
  .reg .b64 %rd<4>;
  .reg .b32 %r<8>;
  .reg .pred %p<2>;
  cvta.to.shared.u64 %rd0, buf;
  mov.u32 %r0, %laneid;
  setp.ge.u32 %p0, %r0, 8;
  selp.u32 %r1, 4, 0, %p0;
  shl.b32 %r2, %r0, 4;
  add.u32 %r3, %r2, %r1;
  cvt.u64.u32 %rd1, %r3;
  add.u64 %rd2, %rd0, %rd1;
  ldmatrix.sync.aligned.m16n16.x1.trans.shared::cta.b8 {%r4, %r5}, [%rd2];
  ret;
}
"#;
  assert!(has_rule(ptx_m16_upper, "smem-bank-conflict-sim", Severity::Reject));

  // 6. Non-multiple-of-32 CTA `.reqntid 48, 2, 1`: `%tid.y` varies within warp 1 -> REJECT!
  let ptx_48x2 = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry k_48x2()
.reqntid 48, 2, 1
{
  .reg .b32 %r<2>;
  .reg .pred %p<2>;
  mov.u32 %r0, %tid.y;
  setp.eq.u32 %p0, %r0, 0;
  @%p0 bar.sync 0;
  ret;
}
"#;
  assert!(has_rule(ptx_48x2, "divergent-sync-hazard", Severity::Reject));

  // 7. Segmented shfl.sync.idx (`c = 0x181f`, 8-lane segments) is NOT warp-uniform -> REJECT!
  let ptx_seg_shfl = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry k_seg() {
  .reg .b32 %r<3>;
  .reg .pred %p<2>;
  mov.u32 %r0, %laneid;
  shfl.sync.idx.b32 %r1, %r0, 0, 0x181f, 0xffffffff;
  setp.eq.u32 %p0, %r1, 0;
  @%p0 bar.sync 0;
  ret;
}
"#;
  assert!(has_rule(ptx_seg_shfl, "divergent-sync-hazard", Severity::Reject));
}

#[test]
fn special_reg_shadowing_and_divergent_branch_shfl_sync_rejected() {
  // 1. Declaring `.reg .b32 %pm<16>;` shadows PTX special regs %pm0..%pm7 (silently read as 0!) -> REJECT!
  let ptx_pm_shadow = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_pm() {
  .reg .b32 %pm<16>;
  mov.u32 %pm0, 1;
  ret;
}
"#;
  assert!(has_rule(ptx_pm_shadow, "reg-def-use-safety", Severity::Reject));

  // Renaming `%pm<16>` -> `%pf<16>` passes cleanly!
  let ptx_pf_ok = ptx_pm_shadow.replace("%pm", "%pf");
  assert!(!has_rule(&ptx_pf_ok, "reg-def-use-safety", Severity::Reject));

  // 2. Full-mask `shfl.sync` inside a lane-divergent branch (`tid < 8`) -> hardware deadlock -> REJECT!
  let ptx_div_shfl = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_div_shfl()
.reqntid 256, 1, 1
{
  .reg .pred %p<2>;
  .reg .b32 %r<4>;
  .reg .f32 %f<2>;
  mov.u32 %r0, %tid.x;
  setp.lt.u32 %p0, %r0, 8;
  @!%p0 bra L_after;
  mov.f32 %f0, 0f3f800000;
  shfl.sync.bfly.b32 %f1, %f0, 4, 31, -1;
L_after:
  ret;
}
"#;
  assert!(has_rule(ptx_div_shfl, "divergent-sync-hazard", Severity::Reject));

  // 3. Same `shfl.sync` under warp-uniform branch (`tid < 32`) -> PASS!
  let ptx_uni_shfl = ptx_div_shfl.replace("setp.lt.u32 %p0, %r0, 8;", "setp.lt.u32 %p0, %r0, 32;");
  assert!(!has_rule(&ptx_uni_shfl, "divergent-sync-hazard", Severity::Reject));
}

#[test]
fn unguarded_gmem_tail_oob_catches_partial_guards_and_allows_safe_idioms() {
  // 1. Buggy Q4 GEMV pattern: W_q guarded by `col < N` while W_s cp.async on `%ctaid.x` is unguarded -> REJECT!
  let ptx_buggy_ws = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_buggy_ws(.param .u64 p_wq, .param .u64 p_ws, .param .u32 p_N)
.reqntid 128, 1, 1
{
  .shared .align 128 .b8 smem[1024];
  .reg .pred %p<4>;
  .reg .u32 %r<16>;
  .reg .u64 %rd<8>;
  ld.param.u64 %rd0, [p_wq];
  ld.param.u64 %rd1, [p_ws];
  ld.param.u32 %r0, [p_N];
  mov.u32 %r1, %tid.x;
  mov.u32 %r2, %ctaid.x;
  shl.b32 %r3, %r2, 5;
  add.u32 %r4, %r3, %r1;
  setp.lt.u32 %p0, %r4, %r0;
  @!%p0 bra L_skip_wq;
  mul.wide.u32 %rd2, %r4, 16;
  add.u64 %rd3, %rd0, %rd2;
  mov.u32 %r5, smem;
  cp.async.cg.shared.global [%r5], [%rd3], 16;
L_skip_wq:
  setp.lt.u32 %p1, %r1, 32;
  @!%p1 bra L_done;
  mul.wide.u32 %rd4, %r3, 2;
  add.u64 %rd5, %rd1, %rd4;
  mov.u32 %r6, smem;
  add.u32 %r6, %r6, 512;
  cp.async.cg.shared.global [%r6], [%rd5], 16;
L_done:
  cp.async.commit_group;
  cp.async.wait_group 0;
  ret;
}
"#;
  assert!(has_rule(ptx_buggy_ws, "unguarded-gmem-tail-oob", Severity::Reject));

  // 2. Adding `setp.lt.u32 %p2, %r3, %r0; @!%p2 bra L_done;` before W_s cp.async -> PASS!
  let ptx_fixed_ws = ptx_buggy_ws.replace(
    "mul.wide.u32 %rd4, %r3, 2;",
    "setp.lt.u32 %p2, %r3, %r0;\n  @!%p2 bra L_done;\n  mul.wide.u32 %rd4, %r3, 2;",
  );
  assert!(!has_rule(&ptx_fixed_ws, "unguarded-gmem-tail-oob", Severity::Reject));

  // 3. Guarding W_s via `cp.async` 4th `src-size` operand -> PASS!
  let ptx_src_size = ptx_buggy_ws.replace(
    "cp.async.cg.shared.global [%r6], [%rd5], 16;",
    "setp.lt.u32 %p2, %r3, %r0;\n  selp.u32 %r7, 16, 0, %p2;\n  cp.async.cg.shared.global [%r6], [%rd5], 16, %r7;",
  );
  assert!(!has_rule(&ptx_src_size, "unguarded-gmem-tail-oob", Severity::Reject));

  // 4. L2-swizzled GEMM: M checked via `cp.async` src-size while N is tile-multiple -> PASS!
  //    (Separates grouped vs ungrouped axes so checking M does not falsely flag N-tile B loads.)
  let ptx_l2_swiz_m_only = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_l2_swiz(.param .u64 p_a, .param .u64 p_b, .param .u32 p_M)
.reqntid 128, 1, 1
{
  .shared .align 128 .b8 smem[1024];
  .reg .pred %p<4>;
  .reg .u32 %r<20>;
  .reg .u64 %rd<8>;
  ld.param.u64 %rd0, [p_a];
  ld.param.u64 %rd1, [p_b];
  ld.param.u32 %r0, [p_M];
  mov.u32 %r1, %ctaid.x;
  mov.u32 %r2, %ctaid.y;
  mov.u32 %r3, %nctaid.x;
  mov.u32 %r4, %nctaid.y;
  mad.lo.u32 %r5, %r2, %r3, %r1;
  shl.b32 %r6, %r3, 3;
  div.u32 %r7, %r5, %r6;
  shl.b32 %r8, %r7, 3;
  sub.u32 %r9, %r4, %r8;
  min.u32 %r10, %r9, 8;
  rem.u32 %r11, %r5, %r6;
  rem.u32 %r12, %r11, %r10;
  add.u32 %r13, %r8, %r12;
  div.u32 %r14, %r11, %r10;
  shl.b32 %r15, %r13, 7;
  setp.lt.u32 %p0, %r15, %r0;
  selp.u32 %r16, 16, 0, %p0;
  mul.wide.u32 %rd2, %r15, 16;
  add.u64 %rd3, %rd0, %rd2;
  mov.u32 %r17, smem;
  cp.async.cg.shared.global [%r17], [%rd3], 16, %r16;
  shl.b32 %r18, %r14, 7;
  mul.wide.u32 %rd4, %r18, 16;
  add.u64 %rd5, %rd1, %rd4;
  add.u32 %r17, %r17, 512;
  cp.async.cg.shared.global [%r17], [%rd5], 16;
  cp.async.commit_group;
  cp.async.wait_group 0;
  ret;
}
"#;
  assert!(!has_rule(ptx_l2_swiz_m_only, "unguarded-gmem-tail-oob", Severity::Reject));

  // 5. Constant CTA role dispatch (`setp.lt %bid, 16`) + `rem` ring wrap -> PASS (no false positive)!
  let ptx_role_dispatch = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_role(.param .u64 p_in, .param .u64 p_out, .param .u32 p_T)
.reqntid 32, 1, 1
{
  .reg .pred %p<2>;
  .reg .u32 %r<8>;
  .reg .u64 %rd<6>;
  ld.param.u64 %rd0, [p_in];
  ld.param.u64 %rd1, [p_out];
  ld.param.u32 %r0, [p_T];
  mov.u32 %r1, %ctaid.x;
  mov.u32 %r2, %ctaid.y;
  mov.u32 %r3, %tid.x;
  mad.lo.u32 %r4, %r1, 32, %r3;
  mul.wide.u32 %rd2, %r4, 4;
  add.u64 %rd3, %rd0, %rd2;
  ld.global.u32 %r5, [%rd3];
  setp.lt.u32 %p0, %r1, 16;
  @!%p0 bra L_done;
  rem.u32 %r6, %r2, %r0;
  mul.wide.u32 %rd4, %r6, 4;
  add.u64 %rd5, %rd1, %rd4;
  st.global.u32 [%rd5], %r5;
L_done:
  ret;
}
"#;
  assert!(!has_rule(ptx_role_dispatch, "unguarded-gmem-tail-oob", Severity::Reject));
}

#[test]
fn u32_gmem_offset_overflow_rejects_4gb_byte_wrap_and_warns_elem_wrap() {
  // 1. Dynamic `mul.lo.u32` + `shl.b32` + `cvt.u64.u32` -> wraps at 4 GB bytes -> REJECT!
  let ptx_byte_wrap = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_byte_ovf(.param .u64 p_y, .param .u32 p_N)
.reqntid 128, 1, 1
{
  .reg .u32 %r<8>;
  .reg .u64 %rd<4>;
  ld.param.u64 %rd0, [p_y];
  ld.param.u32 %r0, [p_N];
  mov.u32 %r1, %ctaid.y;
  mov.u32 %r2, %tid.x;
  mad.lo.u32 %r3, %r1, %r0, %r2;
  shl.b32 %r4, %r3, 1;
  cvt.u64.u32 %rd1, %r4;
  add.u64 %rd2, %rd0, %rd1;
  st.global.b16 [%rd2], 0;
  ret;
}
"#;
  assert!(has_rule(ptx_byte_wrap, "u32-gmem-offset-overflow", Severity::Reject));

  // 2. Dynamic `mad.lo.u32` + `mul.wide.u32` -> wraps at 2^32 elements -> WARN (not Reject)!
  let ptx_elem_wrap = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_elem_ovf(.param .u64 p_y, .param .u32 p_N)
.reqntid 128, 1, 1
{
  .reg .u32 %r<8>;
  .reg .u64 %rd<4>;
  ld.param.u64 %rd0, [p_y];
  ld.param.u32 %r0, [p_N];
  mov.u32 %r1, %ctaid.y;
  mov.u32 %r2, %tid.x;
  mad.lo.u32 %r3, %r1, %r0, %r2;
  mul.wide.u32 %rd1, %r3, 2;
  add.u64 %rd2, %rd0, %rd1;
  st.global.b16 [%rd2], 0;
  ret;
}
"#;
  assert!(has_rule(ptx_elem_wrap, "u32-gmem-offset-overflow", Severity::Warn));
  assert!(!has_rule(ptx_elem_wrap, "u32-gmem-offset-overflow", Severity::Reject));

  // 3. Proper 64-bit `mul.wide.u32` + `add.u64` + `shl.b64` -> PASS (0 findings)!
  let ptx_safe_64 = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_safe64(.param .u64 p_y, .param .u32 p_N)
.reqntid 128, 1, 1
{
  .reg .u32 %r<8>;
  .reg .u64 %rd<6>;
  ld.param.u64 %rd0, [p_y];
  ld.param.u32 %r0, [p_N];
  mov.u32 %r1, %ctaid.y;
  mov.u32 %r2, %tid.x;
  mul.wide.u32 %rd1, %r1, %r0;
  cvt.u64.u32 %rd2, %r2;
  add.u64 %rd1, %rd1, %rd2;
  shl.b64 %rd1, %rd1, 1;
  add.u64 %rd3, %rd0, %rd1;
  st.global.b16 [%rd3], 0;
  ret;
}
"#;
  assert!(!has_rule(ptx_safe_64, "u32-gmem-offset-overflow", Severity::Warn));
  assert!(!has_rule(ptx_safe_64, "u32-gmem-offset-overflow", Severity::Reject));
}

#[test]
fn smem_static_oob_catches_cp_async_and_symbolic_reg_offsets() {
  // Out-of-bounds cp.async through `mov %r, smem; add %r, %r, 504; cp.async [%r], [%rd], 16` on 512B smem -> REJECT!
  let ptx_cp_oob = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_cp_oob(.param .u64 p_x)
.reqntid 128, 1, 1
{
  .shared .align 128 .b8 smem[512];
  .reg .u32 %r<4>;
  .reg .u64 %rd<2>;
  ld.param.u64 %rd0, [p_x];
  mov.u32 %r0, smem;
  add.u32 %r1, %r0, 504;
  cp.async.cg.shared.global [%r1], [%rd0], 16;
  cp.async.commit_group;
  cp.async.wait_group 0;
  ret;
}
"#;
  assert!(has_rule(ptx_cp_oob, "smem-static-oob", Severity::Reject));

  // In-bounds offset 496 + 16 == 512 -> PASS!
  let ptx_cp_ok = ptx_cp_oob.replace("504", "496");
  assert!(!has_rule(&ptx_cp_ok, "smem-static-oob", Severity::Reject));
}

#[test]
fn smem_loop_barrier_hazard_catches_post_loop_epilogue_war_reuse() {
  // Multi-warp multistage loop exits after `ld.shared` and immediately reuses single `smem` for `st.shared` -> REJECT!
  let ptx_post_war = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_post_war(.param .u64 p_x, .param .u32 p_K)
.reqntid 256, 1, 1
{
  .shared .align 128 .b8 smem[2048];
  .reg .pred %p<2>;
  .reg .u32 %r<8>;
  .reg .u64 %rd<2>;
  ld.param.u64 %rd0, [p_x];
  ld.param.u32 %r0, [p_K];
  mov.u32 %r1, 0;
  mov.u32 %r2, smem;
L_loop:
  cp.async.cg.shared.global [%r2], [%rd0], 16;
  cp.async.commit_group;
  cp.async.wait_group 1;
  bar.sync 0;
  ld.shared.u32 %r3, [%r2];
  add.u32 %r1, %r1, 1;
  setp.lt.u32 %p0, %r1, %r0;
  @%p0 bra L_loop;
  // BUG: missing `bar.sync 0;` before epilogue warp-reduction write into `smem`!
  st.shared.u32 [%r2], %r3;
  bar.sync 0;
  ret;
}
"#;
  assert!(has_rule(ptx_post_war, "smem-loop-barrier-hazard", Severity::Reject));

  // Inserting `bar.sync 0;` before epilogue `st.shared` -> PASS!
  let ptx_post_ok = ptx_post_war.replace(
    "st.shared.u32 [%r2], %r3;",
    "bar.sync 0;\n  st.shared.u32 [%r2], %r3;",
  );
  assert!(!has_rule(&ptx_post_ok, "smem-loop-barrier-hazard", Severity::Reject));

  // Top-tested `while` loop exiting from `L_hdr` with live read across back-edge -> REJECT!
  let ptx_top_tested = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_top_war(.param .u64 p_x, .param .u32 p_K)
.reqntid 256, 1, 1
{
  .shared .align 128 .b8 smem[2048];
  .reg .pred %p<2>;
  .reg .u32 %r<8>;
  .reg .u64 %rd<2>;
  ld.param.u64 %rd0, [p_x];
  ld.param.u32 %r0, [p_K];
  mov.u32 %r1, 0;
  mov.u32 %r2, smem;
L_hdr:
  setp.ge.u32 %p0, %r1, %r0;
  @%p0 bra L_exit;
  cp.async.cg.shared.global [%r2], [%rd0], 16;
  cp.async.commit_group;
  cp.async.wait_group 1;
  bar.sync 0;
  ld.shared.u32 %r3, [%r2];
  add.u32 %r1, %r1, 1;
  bra L_hdr;
L_exit:
  st.shared.u32 [%r2], %r3;
  bar.sync 0;
  ret;
}
"#;
  assert!(has_rule(ptx_top_tested, "smem-loop-barrier-hazard", Severity::Reject));

  // Coexisting `.extern .shared` + disjoint static `.shared` -> PASS (total_shared_decls == 2)!
  let ptx_two_bufs = format!(".extern .shared .align 128 .b8 tile_smem[];\n{ptx_post_war}");
  assert!(!has_rule(&ptx_two_bufs, "smem-loop-barrier-hazard", Severity::Reject));
}

#[test]
fn audit_r1_edge_cases_for_oob_and_u32_overflow() {
  // 1. SmemStaticOob: 32-bit two's-complement `0xfffffff0` (-16) from +64 -> +48 (in bounds!) -> PASS!
  let ptx_neg_wrap_ok = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_wrap()
{
  .shared .align 128 .b8 smem[512];
  .reg .u32 %r<4>;
  mov.u32 %r0, smem;
  add.u32 %r1, %r0, 64;
  add.u32 %r2, %r1, 0xfffffff0;
  ld.shared.u32 %r3, [%r2];
  ret;
}
"#;
  assert!(!has_rule(ptx_neg_wrap_ok, "smem-static-oob", Severity::Reject));

  // 2. UnguardedGmemTailOob: chained `setp.lt.and.u32 %p1, %tid, 32, %p0` preserves `%p0` taint -> PASS!
  let ptx_chained_setp = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_chain(.param .u64 p_a, .param .u64 p_b, .param .u32 p_N)
.reqntid 128, 1, 1
{
  .reg .pred %p<2>;
  .reg .u32 %r<8>;
  .reg .u64 %rd<6>;
  ld.param.u64 %rd0, [p_a];
  ld.param.u64 %rd1, [p_b];
  ld.param.u32 %r0, [p_N];
  mov.u32 %r1, %tid.x;
  mov.u32 %r2, %ctaid.x;
  mad.lo.u32 %r3, %r2, 128, %r1;
  setp.lt.u32 %p0, %r3, %r0;
  mul.wide.u32 %rd2, %r3, 4;
  add.u64 %rd3, %rd0, %rd2;
  @%p0 ld.global.u32 %r4, [%rd3];
  setp.lt.and.u32 %p1, %r1, 32, %p0;
  add.u64 %rd4, %rd1, %rd2;
  @%p1 ld.global.u32 %r5, [%rd4];
  ret;
}
"#;
  assert!(!has_rule(ptx_chained_setp, "unguarded-gmem-tail-oob", Severity::Reject));

  // 3. UnguardedGmemTailOob: early exit in guarded arm must NOT mark reconverged L_skip as guarded -> REJECT!
  let ptx_early_exit_reconv = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_early(.param .u64 p_wq, .param .u64 p_ws, .param .u32 p_N)
.reqntid 128, 1, 1
{
  .shared .align 128 .b8 smem[1024];
  .reg .pred %p<4>;
  .reg .u32 %r<10>;
  .reg .u64 %rd<8>;
  ld.param.u64 %rd0, [p_wq];
  ld.param.u64 %rd1, [p_ws];
  ld.param.u32 %r0, [p_N];
  mov.u32 %r1, %tid.x;
  mov.u32 %r2, %ctaid.x;
  mad.lo.u32 %r3, %r2, 32, %r1;
  setp.lt.u32 %p0, %r3, %r0;
  @!%p0 bra L_skip;
  setp.lt.u32 %p1, %r1, 64;
  @!%p1 bra L_done;
  mul.wide.u32 %rd2, %r3, 16;
  add.u64 %rd3, %rd0, %rd2;
  mov.u32 %r4, smem;
  cp.async.cg.shared.global [%r4], [%rd3], 16;
L_skip:
  mul.wide.u32 %rd4, %r3, 2;
  add.u64 %rd5, %rd1, %rd4;
  mov.u32 %r5, smem;
  add.u32 %r5, %r5, 512;
  cp.async.cg.shared.global [%r5], [%rd5], 16;
L_done:
  cp.async.commit_group;
  cp.async.wait_group 0;
  ret;
}
"#;
  assert!(has_rule(ptx_early_exit_reconv, "unguarded-gmem-tail-oob", Severity::Reject));

  // 4. U32GmemOffsetOverflow: intra-CTA `tid.y * ntid.x + tid.x` (< 1024) -> PASS!
  let ptx_cta_small = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_cta_small(.param .u64 p_y)
{
  .reg .u32 %r<6>;
  .reg .u64 %rd<4>;
  ld.param.u64 %rd0, [p_y];
  mov.u32 %r0, %tid.y;
  mov.u32 %r1, %ntid.x;
  mov.u32 %r2, %tid.x;
  mad.lo.u32 %r3, %r0, %r1, %r2;
  shl.b32 %r4, %r3, 2;
  cvt.u64.u32 %rd1, %r4;
  add.u64 %rd2, %rd0, %rd1;
  st.global.u32 [%rd2], 0;
  ret;
}
"#;
  assert!(!has_rule(ptx_cta_small, "u32-gmem-offset-overflow", Severity::Reject));
  assert!(!has_rule(ptx_cta_small, "u32-gmem-offset-overflow", Severity::Warn));

  // 5. U32GmemOffsetOverflow: fused `mad.wide.u32` caught as Warn!
  let ptx_mad_wide = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_mad_wide(.param .u64 p_y, .param .u32 p_N)
{
  .reg .u32 %r<6>;
  .reg .u64 %rd<4>;
  ld.param.u64 %rd0, [p_y];
  ld.param.u32 %r0, [p_N];
  mov.u32 %r1, %ctaid.y;
  mov.u32 %r2, %tid.x;
  mad.lo.u32 %r3, %r1, %r0, %r2;
  mad.wide.u32 %rd2, %r3, 2, %rd0;
  st.global.b16 [%rd2], 0;
  ret;
}
"#;
  assert!(has_rule(ptx_mad_wide, "u32-gmem-offset-overflow", Severity::Warn));

  // 6. UnguardedGmemTailOob: loop exit block after guarded loop header must NOT be marked guarded -> REJECT!
  let ptx_loop_epilogue_oob = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_loop_epi(.param .u64 p_a, .param .u64 p_out, .param .u32 p_N)
.reqntid 128, 1, 1
{
  .reg .pred %p<2>;
  .reg .u32 %r<8>;
  .reg .u64 %rd<6>;
  ld.param.u64 %rd0, [p_a];
  ld.param.u64 %rd1, [p_out];
  ld.param.u32 %r0, [p_N];
  mov.u32 %r1, %tid.x;
  mov.u32 %r2, %ctaid.x;
  mad.lo.u32 %r3, %r2, 128, %r1;
L_hdr:
  setp.lt.u32 %p0, %r3, %r0;
  @!%p0 bra L_exit;
  mul.wide.u32 %rd2, %r3, 4;
  add.u64 %rd3, %rd0, %rd2;
  ld.global.u32 %r4, [%rd3];
  add.u32 %r3, %r3, 128;
  bra L_hdr;
L_exit:
  mad.lo.u32 %r6, %r2, 128, %r1;
  mul.wide.u32 %rd4, %r6, 4;
  add.u64 %rd5, %rd1, %rd4;
  ld.global.u32 %r7, [%rd5];
  ret;
}
"#;
  assert!(has_rule(ptx_loop_epilogue_oob, "unguarded-gmem-tail-oob", Severity::Reject));

  // 7. U32GmemOffsetOverflow: loop vars initialized from `mov 0` must NOT retain CTA_SMALL -> REJECT!
  let ptx_loop_ovf = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_loop_ovf(.param .u64 p_y, .param .u32 p_M, .param .u32 p_N)
.reqntid 128, 1, 1
{
  .reg .pred %p<2>;
  .reg .u32 %r<10>;
  .reg .u64 %rd<4>;
  ld.param.u64 %rd0, [p_y];
  ld.param.u32 %r0, [p_M];
  ld.param.u32 %r1, [p_N];
  mov.u32 %r2, 0;
  mov.u32 %r3, 0;
  mov.u32 %r4, %tid.x;
L_loop:
  mad.lo.u32 %r5, %r2, %r3, %r4;
  shl.b32 %r6, %r5, 2;
  cvt.u64.u32 %rd1, %r6;
  add.u64 %rd2, %rd0, %rd1;
  st.global.u32 [%rd2], 0;
  add.u32 %r2, %r2, %r0;
  add.u32 %r3, %r3, %r1;
  setp.lt.u32 %p0, %r2, %r1;
  @%p0 bra L_loop;
  ret;
}
"#;
  assert!(has_rule(ptx_loop_ovf, "u32-gmem-offset-overflow", Severity::Reject));

  // 8. U32GmemOffsetOverflow: `shl.b32` by small shift on `%tid.y` preserves CTA_SMALL -> PASS!
  let ptx_cta_shl_small = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_cta_shl(.param .u64 p_y)
{
  .reg .u32 %r<8>;
  .reg .u64 %rd<4>;
  ld.param.u64 %rd0, [p_y];
  mov.u32 %r0, %tid.y;
  shl.b32 %r1, %r0, 2;
  mov.u32 %r2, %ntid.x;
  mov.u32 %r3, %tid.x;
  mad.lo.u32 %r4, %r1, %r2, %r3;
  shl.b32 %r5, %r4, 2;
  cvt.u64.u32 %rd1, %r5;
  add.u64 %rd2, %rd0, %rd1;
  st.global.u32 [%rd2], 0;
  ret;
}
"#;
  assert!(!has_rule(ptx_cta_shl_small, "u32-gmem-offset-overflow", Severity::Reject));
  assert!(!has_rule(ptx_cta_shl_small, "u32-gmem-offset-overflow", Severity::Warn));
}

#[test]
fn named_barrier_invalid_rejects_bad_id_and_counts() {
  let mk = |bar_inst: &str| {
    format!(
      ".version 8.8\n.target sm_120a\n.address_size 64\n\
       .visible .entry k_bar(.param .u32 pn)\n.reqntid 256, 1, 1\n{{\n\
         .reg .u32 %r<4>;\n  ld.param.u32 %r0, [pn];\n  {bar_inst};\n  ret;\n}}\n"
    )
  };
  assert!(has_rule(&mk("bar.sync 16, 64"), "named-barrier-invalid", Severity::Reject));
  assert!(has_rule(&mk("bar.sync 1, 0"), "named-barrier-invalid", Severity::Reject));
  assert!(has_rule(&mk("bar.sync 1, 48"), "named-barrier-invalid", Severity::Reject));
  assert!(has_rule(&mk("bar.sync 1, 512"), "named-barrier-invalid", Severity::Reject));
  assert!(has_rule(&mk("bar.arrive 17, 64"), "named-barrier-invalid", Severity::Reject));
  assert!(!has_rule(&mk("bar.sync 1, 64"), "named-barrier-invalid", Severity::Reject));
  assert!(!has_rule(&mk("bar.sync %r0, 64"), "named-barrier-invalid", Severity::Reject));
  assert!(!has_rule(&mk("bar.sync 0"), "named-barrier-invalid", Severity::Reject));
  assert!(!has_rule(&mk("bar.warp.sync 0xffffffff"), "named-barrier-invalid", Severity::Reject));
}

#[test]
fn loop_ptr_reg_clobber_catches_and_allows_legit_updates() {
  // 1. Live-in SMEM pointer `%r54` read via `ld.shared [%r54]`, then clobbered by `and.b32 %r54, %r10, 0xffff0000` -> REJECT!
  let bad_clobber = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_clobber(.param .u32 pn)
.reqntid 128, 1, 1
{
  .shared .align 128 .b8 smem[1024];
  .reg .pred %p<2>;
  .reg .u32 %r<64>;
  ld.param.u32 %r0, [pn];
  mov.u32 %r54, smem;
  mov.u32 %r1, 0;
  mov.u32 %r10, 0x3f800000;
L_main:
  ld.shared.b32 %r2, [%r54];
  and.b32 %r54, %r10, 0xffff0000;
  add.u32 %r1, %r1, 1;
  setp.lt.u32 %p0, %r1, %r0;
  @%p0 bra L_main;
  ret;
}
"#;
  assert!(has_rule(bad_clobber, "loop-ptr-reg-clobber", Severity::Reject));

  // 2. Self-referencing pointer advance (`add.u32 %r54, %r54, 4`) or stage flip (`xor.b32 %r54, %r54, 512`) -> PASS!
  let legit_advance = bad_clobber.replace("and.b32 %r54, %r10, 0xffff0000;", "add.u32 %r54, %r54, 4;");
  assert!(!has_rule(&legit_advance, "loop-ptr-reg-clobber", Severity::Reject));

  let legit_xor = bad_clobber.replace("and.b32 %r54, %r10, 0xffff0000;", "xor.b32 %r54, %r54, 512;");
  assert!(!has_rule(&legit_xor, "loop-ptr-reg-clobber", Severity::Reject));

  // 3. Temporary scratch recomputed before use inside loop (not live-in!) -> PASS!
  let legit_recompute = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_recomp(.param .u32 pn)
.reqntid 128, 1, 1
{
  .shared .align 128 .b8 smem[1024];
  .reg .pred %p<2>;
  .reg .u32 %r<16>;
  ld.param.u32 %r0, [pn];
  mov.u32 %r2, smem;
  mov.u32 %r1, 0;
L_main:
  shl.b32 %r3, %r1, 2;
  add.u32 %r3, %r2, %r3;
  ld.shared.b32 %r4, [%r3];
  add.u32 %r1, %r1, 1;
  setp.lt.u32 %p0, %r1, %r0;
  @%p0 bra L_main;
  ret;
}
"#;
  assert!(!has_rule(legit_recompute, "loop-ptr-reg-clobber", Severity::Reject));

  // 4. Clobbered then unconditionally restored before backedge -> PASS!
  let legit_restored = bad_clobber.replace(
    "and.b32 %r54, %r10, 0xffff0000;",
    "and.b32 %r54, %r10, 0xffff0000;\n  mov.u32 %r54, smem;",
  );
  assert!(!has_rule(&legit_restored, "loop-ptr-reg-clobber", Severity::Reject));
}

#[test]
fn code_rigor_r2_regressions_fabs_mask_dyn_ret_symexpr_setp4_and_extern_reset() {
  // 1. `and.b64 %rd0, %rd1, 0x7fffffffffffffff` inside a loop must NOT overflow `c + 1` in debug mode.
  let fabs_loop = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_fabs(.param .u64 p_x)
.reqntid 128, 1, 1
{
  .reg .pred %p<2>;
  .reg .u32 %r<4>;
  .reg .b64 %rd<4>;
  ld.param.u64 %rd0, [p_x];
  mov.u32 %r0, 0;
L_lp:
  ld.global.b64 %rd1, [%rd0];
  and.b64 %rd2, %rd1, 0x7fffffffffffffff;
  st.global.b64 [%rd0], %rd2;
  add.u64 %rd0, %rd0, 8;
  add.u32 %r0, %r0, 1;
  setp.lt.u32 %p0, %r0, 16;
  @%p0 bra L_lp;
  ret;
}
"#;
  let _ = vet_ptx(fabs_loop, &VetOptions::default()).unwrap();

  // 2. Dynamic `@%p0 ret;` must NOT drop subsequent blocks in warp_sim (`smem-bank-conflict-sim`).
  let dyn_ret_bank = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_dyn_ret(.param .u32 p_n, .param .u64 p_out)
.reqntid 128, 1, 1
{
  .shared .align 128 .b8 smem[4096];
  .reg .pred %p<2>;
  .reg .u32 %r<8>;
  .reg .u64 %rd<2>;
  ld.param.u32 %r0, [p_n];
  ld.param.u64 %rd0, [p_out];
  mov.u32 %r1, %tid.x;
  setp.ge.u32 %p0, %r1, %r0;
  @%p0 ret;
  and.b32 %r2, %r1, 31;
  shl.b32 %r3, %r2, 7;
  mov.u32 %r4, smem;
  add.u32 %r4, %r4, %r3;
  mov.u32 %r5, 0;
L_lp:
  ld.shared.u32 %r6, [%r4];
  add.u32 %r5, %r5, 1;
  setp.lt.u32 %p1, %r5, 8;
  @%p1 bra L_lp;
  st.global.u32 [%rd0], %r6;
  ret;
}
"#;
  assert!(has_rule(dyn_ret_bank, "smem-bank-conflict-sim", Severity::Reject));

  // 3. `Operand::SymExpr` (`mov.u32 %r0, smem+128`) and stale `.extern .texref` reset -> OOB caught!
  let symexpr_oob = r#"
.version 8.8
.target sm_120a
.address_size 64
.extern .texref tex0;
.shared .b8 buf[128];
.visible .entry k_symexpr()
.reqntid 32, 1, 1
{
  .reg .u32 %r<2>;
  mov.u32 %r0, buf+128;
  st.shared.u32 [%r0], %r1;
  ret;
}
"#;
  assert!(has_rule(symexpr_oob, "smem-static-oob", Severity::Reject));

  // 4. 4-operand NVCC-fused warp-boundary `setp.lt.and.u32` is warp-uniform -> PASS!
  let setp4_uni = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_setp4(.param .u32 p_k)
.reqntid 256, 1, 1
{
  .reg .pred %p<2>;
  .reg .u32 %r<4>;
  ld.param.u32 %r1, [p_k];
  mov.u32 %r0, %tid.x;
  setp.gt.u32 %p0, %r1, 0;
  setp.lt.and.u32 %p1, %r0, 128, %p0;
  @!%p1 bra L_skip;
  bar.sync 1, 128;
L_skip:
  ret;
}
"#;
  assert!(!has_rule(setp4_uni, "divergent-sync-hazard", Severity::Reject));
}

#[test]
fn thunderkittens_and_mok_audit_regressions() {
  use ptx_vet::ir::{Arch, GpuGen};

  // 1a. WarpSim branch-narrowed lane-0 guard (`absmax_kernel` pattern): only lane 0 executes
  //     `st.shared.b16 [base + (tid >> 4)]` -> even byte offset for lane 0 -> NO misalignment!
  let lane0_st_b16 = r#"
.version 8.8
.target sm_103a
.address_size 64
.visible .entry k_lane0()
.reqntid 256, 1, 1
{
  .shared .align 16 .b8 sbuf[64];
  .reg .pred %p<2>;
  .reg .b16 %rs<2>;
  .reg .u32 %r<8>;
  mov.u32 %r1, %tid.x;
  and.b32 %r3, %r1, 31;
  setp.ne.b32 %p0, %r3, 0;
  @%p0 bra L_skip;
  shr.u32 %r4, %r1, 4;
  mov.u32 %r5, sbuf;
  add.u32 %r6, %r5, %r4;
  st.shared.b16 [%r6], %rs0;
L_skip:
  bar.sync 0;
  ret;
}
"#;
  assert!(
    !has_rule(lane0_st_b16, "smem-bank-conflict-sim", Severity::Reject),
    "lane-0 guarded st.shared.b16 must not report misalignment"
  );

  // 1b. Removing the branch guard exposes 16/32 misaligned lanes -> MUST still Reject!
  let unguarded_st_b16 = lane0_st_b16.replace("@%p0 bra L_skip;", "");
  assert!(has_rule(&unguarded_st_b16, "smem-bank-conflict-sim", Severity::Reject));

  // 2. WarpSim 3-valued `or.pred` with unknown dynamic predicate + `lane_id != 0` (`MoK CLC_HANDLE` pattern).
  let clc_or_pred = r#"
.version 8.8
.target sm_103a
.address_size 64
.visible .entry k_clc(.param .u32 p_flag)
.reqntid 256, 1, 1
{
  .shared .align 16 .b8 clc[256];
  .reg .pred %p<4>;
  .reg .u32 %r<8>;
  .reg .b128 %v<2>;
  ld.param.u32 %r0, [p_flag];
  mov.u32 %r1, %tid.x;
  setp.eq.u32 %p0, %r0, 0;
  not.pred %p1, %p0;
  and.b32 %r2, %r1, 31;
  setp.ne.b32 %p2, %r2, 0;
  or.pred %p3, %p1, %p2;
  @%p3 bra L_skip;
  shr.u32 %r3, %r1, 1;
  mov.u32 %r4, clc;
  add.u32 %r5, %r4, %r3;
  ld.shared.b128 %v0, [%r5];
L_skip:
  ret;
}
"#;
  assert!(
    !has_rule(clc_or_pred, "smem-bank-conflict-sim", Severity::Reject),
    "partial-known or.pred lane-0 guard must narrow active_mask for ld.shared.b128"
  );

  // 3. NVCC `x % d` (`div + mul.lo + sub`) remainder must NOT taint 64-bit stride/byte offsets,
  //    even when the dividend `x` itself comes from a 32-bit persistent `mad.lo` (`iter * nctaid + ctaid`).
  let nvcc_rem_64bit = r#"
.version 8.8
.target sm_103a
.address_size 64
.visible .entry k_rem(.param .u64 p_out, .param .u32 p_d, .param .u32 p_stride, .param .u32 p_iter)
.reqntid 128, 1, 1
{
  .reg .u32 %r<12>;
  .reg .u64 %rd<8>;
  ld.param.u64 %rd0, [p_out];
  ld.param.u32 %r1, [p_d];
  ld.param.u32 %r2, [p_stride];
  ld.param.u32 %r7, [p_iter];
  mov.u32 %r8, %nctaid.x;
  mov.u32 %r9, %ctaid.x;
  mad.lo.s32 %r0, %r7, %r8, %r9;
  div.s32 %r3, %r0, %r1;
  mul.lo.s32 %r4, %r3, %r1;
  sub.s32 %r5, %r0, %r4;
  shl.b32 %r6, %r5, 7;
  cvt.s64.s32 %rd1, %r6;
  cvt.s64.s32 %rd2, %r2;
  mul.lo.s64 %rd3, %rd1, %rd2;
  shl.b64 %rd4, %rd3, 2;
  add.s64 %rd5, %rd0, %rd4;
  st.global.b32 [%rd5], %r0;
  ret;
}
"#;
  assert!(
    !has_rule(nvcc_rem_64bit, "u32-gmem-offset-overflow", Severity::Reject)
      && !has_rule(nvcc_rem_64bit, "u32-gmem-offset-overflow", Severity::Warn),
    "div+mul.lo+sub remainder widened before 64-bit stride/byte scaling must not trigger u32-gmem-offset-overflow"
  );

  // 4. TMA store global-visibility drain (`cp.async.bulk.wait_group 0`) before inter-SM `red.release.gpu.global.add`
  //    is semantically mandatory (not unpipelined), and leader-guarded `red.release` warns instead of rejecting.
  let publish_drain = r#"
.version 8.8
.target sm_103a
.address_size 64
.visible .entry k_pub(.param .u64 p_desc, .param .u64 p_bar, .param .u32 p_n)
.reqntid 128, 1, 1
{
  .shared .align 128 .b8 smem[4096];
  .reg .pred %p<3>;
  .reg .u32 %r<8>;
  .reg .u64 %rd<4>;
  ld.param.u64 %rd0, [p_desc];
  ld.param.u64 %rd1, [p_bar];
  ld.param.u32 %r0, [p_n];
  mov.u32 %r1, %tid.x;
  mov.u32 %r2, 0;
  mov.u32 %r3, smem;
L_lp:
  cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%rd0, {%r2, %r2}], [%r3];
  cp.async.bulk.commit_group;
  cp.async.bulk.wait_group 0;
  bar.sync 0;
  setp.ne.b32 %p0, %r1, 0;
  @%p0 bra L_skip_arr;
  red.release.gpu.global.add.s32 [%rd1], 1;
L_skip_arr:
  add.u32 %r2, %r2, 1;
  setp.lt.u32 %p1, %r2, %r0;
  @%p1 bra L_lp;
  ret;
}
"#;
  assert!(
    !has_rule(publish_drain, "unpipelined-async-wait", Severity::Reject),
    "wait_group 0 before inter-SM red.release publish must not trigger unpipelined-async-wait"
  );
  assert!(
    has_rule(publish_drain, "serializing-atomics-in-loop", Severity::Warn)
      && !has_rule(publish_drain, "serializing-atomics-in-loop", Severity::Reject),
    "leader-guarded inter-SM red.release should Warn, not Reject"
  );
  // `.read 0` (SMEM-read drain, NOT global-visibility drain) MUST still Reject even with red.release!
  let read_drain = publish_drain.replace("cp.async.bulk.wait_group 0;", "cp.async.bulk.wait_group.read 0;");
  assert!(has_rule(&read_drain, "unpipelined-async-wait", Severity::Reject));

  // 5. Vera Rubin `sm_107a` / `vr200` arch classification and 327 KB SMEM limit.
  let vr = Arch::parse("sm_107a").unwrap();
  assert_eq!(vr.gen(), GpuGen::Rubin);
  assert!(vr.has_tcgen05());
  assert_eq!(vr.max_smem_bytes(), 327 * 1024);
  assert_eq!(Arch::parse("vr200").unwrap(), vr);

  // 6. Small <=32B `.local` array with low live regs clarifies dynamic stack array in diagnostic.
  let small_local = r#"
.version 8.8
.target sm_100a
.address_size 64
.visible .entry k_loc()
.reqntid 128, 1, 1
{
  .local .align 8 .b8 __local_depot[8];
  .reg .u32 %r<4>;
  .reg .u64 %rd<2>;
  mov.u64 %rd0, __local_depot;
  st.local.v2.b32 [%rd0], {%r0, %r1};
  ld.local.b32 %r2, [%rd0];
  ret;
}
"#;
  let rep_loc = vet_ptx(small_local, &VetOptions::default()).unwrap();
  let loc_f = rep_loc.findings.iter().find(|f| f.rule_id == "local-mem-spill").unwrap();
  assert!(loc_f.why_slow.contains("dynamically indexed stack array"));
}

#[test]
fn audit_rigor_r1_regressions_warpsim_divrem_pipeline_atomics_and_rubin_custom() {
  use ptx_vet::rules::custom::parse_rule_file;

  // 1. Unknown-predicate write must NOT overwrite `reg_vals` to Uniform(0) (must collapse to Unknown).
  let pred_clobber = r#"
.version 8.8
.target sm_103a
.address_size 64
.visible .entry k_pred_clobber(.param .u32 p_flag)
.reqntid 32, 1, 1
{
  .shared .align 16 .b8 buf[4096];
  .reg .pred %p<4>;
  .reg .u32 %r<8>;
  ld.param.u32 %r0, [p_flag];
  mov.u32 %r1, %laneid;
  setp.eq.u32 %p0, %r0, 0;
  setp.ne.b32 %p1, %r1, 0;
  and.pred %p2, %p0, %p1;
  mov.u32 %r2, 2;
  @%p2 mov.u32 %r2, 0;
  mov.u32 %r3, buf;
  add.u32 %r4, %r3, %r2;
  st.shared.b32 [%r4], %r1;
  ret;
}
"#;
  let w_rep = ptx_vet::warp_sim::analyze_warp_smem(&ptx_vet::parser::parse_ptx(pred_clobber).unwrap().kernels[0], 0);
  assert_eq!(w_rep.simulated_smem_ops, 0, "uncertain predicated overwrite must collapse to Unknown, not 0");

  // 2. `elect.sync` inside narrowed active_mask (lanes 16..31) must NOT silently drop `@%p1` misaligned store.
  let elect_narrow = r#"
.version 8.8
.target sm_103a
.address_size 64
.visible .entry k_elect_narrow()
.reqntid 32, 1, 1
{
  .shared .align 16 .b8 buf[4096];
  .reg .pred %p<3>;
  .reg .u32 %r<6>;
  mov.u32 %r0, %laneid;
  setp.lt.u32 %p0, %r0, 16;
  @%p0 bra L_skip;
  elect.sync _|%p1, 0xffffffff;
  mov.u32 %r1, buf;
  add.u32 %r2, %r1, 2;
  @%p1 st.shared.b32 [%r2], %r0;
L_skip:
  ret;
}
"#;
  assert!(has_rule(elect_narrow, "smem-bank-conflict-sim", Severity::Reject));

  // 3. Disjoint-branch `merge_from` preserves lane-0 misalignment after one-sided `if (lane == 0) %r1 = 2;`.
  let disjoint_merge = r#"
.version 8.8
.target sm_103a
.address_size 64
.visible .entry k_disjoint()
.reqntid 32, 1, 1
{
  .shared .align 16 .b8 buf[4096];
  .reg .pred %p<2>;
  .reg .u32 %r<6>;
  mov.u32 %r0, %laneid;
  mov.u32 %r1, 0;
  setp.ne.u32 %p0, %r0, 0;
  @%p0 bra L_join;
  mov.u32 %r1, 2;
L_join:
  mov.u32 %r2, buf;
  add.u32 %r3, %r2, %r1;
  st.shared.b32 [%r3], %r0;
  ret;
}
"#;
  assert!(has_rule(disjoint_merge, "smem-bank-conflict-sim", Severity::Reject));

  // 4. Backward branch with partial `must_taken` must NOT drop lanes from the fallthrough.
  let backedge_partial = r#"
.version 8.8
.target sm_103a
.address_size 64
.visible .entry k_backedge()
.reqntid 32, 1, 1
{
  .shared .align 16 .b8 buf[4096];
  .reg .pred %p<3>;
  .reg .u32 %r<8>;
  mov.u32 %r0, %laneid;
  mov.u32 %r4, %r0;
L_loop:
  setp.eq.u32 %p0, %r4, 0;
  add.u32 %r4, %r4, 1;
  @%p0 bra L_loop;
  setp.eq.u32 %p1, %r0, 0;
  selp.u32 %r5, 2, 16, %p1;
  mov.u32 %r6, buf;
  add.u32 %r7, %r6, %r5;
  st.shared.b32 [%r7], %r0;
  setp.lt.u32 %p2, %r4, 8;
  @%p2 bra L_loop;
  ret;
}
"#;
  assert!(has_rule(backedge_partial, "smem-bank-conflict-sim", Severity::Reject));

  // 5a. Constant-divisor `x % 12` (`div + mul.lo + sub`) must NOT false-reject `u32-gmem-offset-overflow`.
  let const_rem = r#"
.version 8.8
.target sm_103a
.address_size 64
.visible .entry k_crem(.param .u64 p_out, .param .u32 p_stride, .param .u32 p_iter)
.reqntid 128, 1, 1
{
  .reg .u32 %r<12>;
  .reg .u64 %rd<8>;
  ld.param.u64 %rd0, [p_out];
  ld.param.u32 %r2, [p_stride];
  ld.param.u32 %r7, [p_iter];
  mov.u32 %r8, %nctaid.x;
  mov.u32 %r9, %ctaid.x;
  mad.lo.s32 %r0, %r7, %r8, %r9;
  div.s32 %r3, %r0, 12;
  mul.lo.s32 %r4, %r3, 12;
  sub.s32 %r5, %r0, %r4;
  shl.b32 %r6, %r5, 7;
  cvt.s64.s32 %rd1, %r6;
  cvt.s64.s32 %rd2, %r2;
  mul.lo.s64 %rd3, %rd1, %rd2;
  shl.b64 %rd4, %rd3, 2;
  add.s64 %rd5, %rd0, %rd4;
  st.global.b32 [%rd5], %r0;
  ret;
}
"#;
  assert!(
    !has_rule(const_rem, "u32-gmem-offset-overflow", Severity::Reject)
      && !has_rule(const_rem, "u32-gmem-offset-overflow", Severity::Warn)
  );

  // 5b. Unrelated reverse-strided `mul.lo + sub` after `div` MUST STILL Reject `u32-gmem-offset-overflow`!
  let reverse_stride_overflow = r#"
.version 8.8
.target sm_103a
.address_size 64
.visible .entry k_rev(.param .u64 p_out, .param .u32 p_blk, .param .u32 p_stride, .param .u32 p_end)
.reqntid 128, 1, 1
{
  .reg .u32 %r<10>;
  .reg .u64 %rd<4>;
  ld.param.u64 %rd0, [p_out];
  ld.param.u32 %r1, [p_blk];
  ld.param.u32 %r2, [p_stride];
  ld.param.u32 %r7, [p_end];
  mov.u32 %r0, %ctaid.x;
  div.u32 %r3, %r0, %r1;
  mul.lo.u32 %r4, %r3, %r2;
  sub.u32 %r5, %r7, %r4;
  shl.b32 %r6, %r5, 2;
  cvt.u64.u32 %rd1, %r6;
  add.u64 %rd2, %rd0, %rd1;
  st.global.b32 [%rd2], %r0;
  ret;
}
"#;
  assert!(has_rule(reverse_stride_overflow, "u32-gmem-offset-overflow", Severity::Reject));

  // 6. `UnpipelinedAsyncWaitRule` rejects `wait_group 0` when `red.release` precedes it or has `.cta` scope,
  //    and `SerializingAtomicsRule` rejects unconditional `red.release.gpu.global.add` in top-tested loops.
  let top_tested_bad = r#"
.version 8.8
.target sm_103a
.address_size 64
.visible .entry k_top(.param .u64 p_desc, .param .u64 p_bar, .param .u32 p_n)
.reqntid 128, 1, 1
{
  .shared .align 128 .b8 smem[4096];
  .reg .pred %p<2>;
  .reg .u32 %r<6>;
  .reg .u64 %rd<4>;
  ld.param.u64 %rd0, [p_desc];
  ld.param.u64 %rd1, [p_bar];
  ld.param.u32 %r0, [p_n];
  mov.u32 %r2, 0;
  mov.u32 %r3, smem;
L_hdr:
  setp.ge.u32 %p0, %r2, %r0;
  @%p0 bra L_exit;
  red.release.gpu.global.add.s32 [%rd1], 1;
  cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%rd0, {%r2, %r2}], [%r3];
  cp.async.bulk.commit_group;
  cp.async.bulk.wait_group 0;
  add.u32 %r2, %r2, 1;
  bra L_hdr;
L_exit:
  ret;
}
"#;
  assert!(has_rule(top_tested_bad, "unpipelined-async-wait", Severity::Reject));
  assert!(has_rule(top_tested_bad, "serializing-atomics-in-loop", Severity::Reject));

  // 7. Custom rule targeting `gen = ["rubin"]` runs on `sm_107a` (VR200).
  let loaded = parse_rule_file(
    r#"
[[rule]]
id = "rubin-only-check"
gen = ["rubin"]
severity = "reject"
mode = "forbid"
opcode = "mma"
why = "test rubin on sm_107a"
fix = "use tcgen05"
"#,
  )
  .unwrap();
  let mut vr_opts = VetOptions::default();
  vr_opts.apply_rule_file(loaded);
  let sm107_ptx = r#"
.version 8.8
.target sm_107a
.address_size 64
.visible .entry k_vr()
.reqntid 128, 1, 1
{
  .reg .b32 %r<8>;
  mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%r0,%r1,%r2,%r3}, {%r4,%r5}, {%r6}, {%r0,%r1,%r2,%r3};
  ret;
}
"#;
  let rep_vr = vet_ptx(sm107_ptx, &vr_opts).unwrap();
  assert!(
    rep_vr.findings.iter().any(|f| f.rule_id == "rubin-only-check"),
    "gen=[\"rubin\"] custom rule must fire on sm_107a: {:?}",
    rep_vr.findings
  );

  // 8. In-place `div` (`q == x`) must NOT trigger `rem_sub` and clear `MUL32_DYN` taint.
  let inplace_div_ovf = r#"
.version 8.8
.target sm_103a
.address_size 64
.visible .entry k_inplace_div(.param .u64 p_out, .param .u32 p_a, .param .u32 p_b, .param .u32 p_d)
.reqntid 128, 1, 1
{
  .reg .u32 %r<10>;
  .reg .u64 %rd<4>;
  ld.param.u64 %rd0, [p_out];
  ld.param.u32 %r7, [p_a];
  ld.param.u32 %r8, [p_b];
  ld.param.u32 %r2, [p_d];
  mul.lo.u32 %r1, %r7, %r8;
  div.u32 %r1, %r1, %r2;
  mul.lo.u32 %r3, %r1, %r2;
  sub.u32 %r4, %r1, %r3;
  shl.b32 %r5, %r4, 2;
  cvt.u64.u32 %rd1, %r5;
  add.u64 %rd2, %rd0, %rd1;
  st.global.b32 [%rd2], %r1;
  ret;
}
"#;
  assert!(has_rule(inplace_div_ovf, "u32-gmem-offset-overflow", Severity::Reject));

  // 9. Unconditional `red.release.gpu.global.add.s32` in a post-`if` join block inside an innermost
  //    loop executes on ALL threads and MUST Reject (not be treated as leader-branched).
  let post_if_join_red = r#"
.version 8.8
.target sm_103a
.address_size 64
.visible .entry k_join_red(.param .u64 p_bar, .param .u32 p_n)
.reqntid 128, 1, 1
{
  .reg .pred %p<2>;
  .reg .u32 %r<6>;
  .reg .u64 %rd<2>;
  ld.param.u64 %rd0, [p_bar];
  ld.param.u32 %r0, [p_n];
  mov.u32 %r1, %tid.x;
  mov.u32 %r2, 0;
L_lp:
  setp.eq.u32 %p0, %r1, 0;
  @%p0 bra L_join;
  add.u32 %r3, %r2, 1;
L_join:
  red.release.gpu.global.add.s32 [%rd0], 1;
  add.u32 %r2, %r2, 1;
  setp.lt.u32 %p1, %r2, %r0;
  @%p1 bra L_lp;
  ret;
}
"#;
  assert!(has_rule(post_if_join_red, "serializing-atomics-in-loop", Severity::Reject));

  // 10. Unconditional `red.release.gpu.global.add.s32` immediately after an inner `mbarrier.try_wait`
  //     spin loop executes on ALL threads and MUST Reject (inner loop latch has loop_depth > lp.depth).
  let post_spin_red = r#"
.version 8.8
.target sm_103a
.address_size 64
.visible .entry k_spin_red(.param .u64 p_bar, .param .u32 p_n)
.reqntid 128, 1, 1
{
  .shared .align 8 .b64 mbar[1];
  .reg .pred %p<3>;
  .reg .u32 %r<6>;
  .reg .u64 %rd<2>;
  ld.param.u64 %rd0, [p_bar];
  ld.param.u32 %r0, [p_n];
  mov.u32 %r1, mbar;
  mov.u32 %r2, 0;
L_lp:
L_spin:
  mbarrier.try_wait.parity.shared::cta.b64 %p0, [%r1], 0;
  @!%p0 bra L_spin;
  red.release.gpu.global.add.s32 [%rd0], 1;
  add.u32 %r2, %r2, 1;
  setp.lt.u32 %p1, %r2, %r0;
  @%p1 bra L_lp;
  ret;
}
"#;
  assert!(has_rule(post_spin_red, "serializing-atomics-in-loop", Severity::Reject));
}

#[test]
fn gmem_256b_v8_arch_ptx_version_and_32b_alignment() {
  // 1. Valid 32B-aligned v8 load/store on sm_100a + PTX 8.8 (shl 5, +32, loop +32, runtime row stride) -> PASS.
  let valid_v8 = r#"
.version 8.8
.target sm_100a
.address_size 64
.visible .entry v8_aligned(.param .u64 p_in, .param .u64 p_out, .param .u32 p_k)
.reqntid 128, 1, 1
{
  .reg .pred %p<2>;
  .reg .b32 %r<20>;
  .reg .b64 %rd<8>;
  ld.param.u64 %rd0, [p_in];
  ld.param.u64 %rd4, [p_out];
  ld.param.u32 %r16, [p_k];
  mov.u32 %r1, %tid.x;
  shl.b32 %r2, %r1, 5;
  cvt.u64.u32 %rd1, %r2;
  add.u64 %rd3, %rd0, %rd1;
  mov.u32 %r17, %ctaid.x;
  mul.lo.u32 %r18, %r17, %r16;
  shl.b32 %r19, %r18, 1;
  cvt.u64.u32 %rd5, %r19;
  add.u64 %rd6, %rd4, %rd5;
  mov.u32 %r0, 0;
L_lp:
  ld.global.nc.L1::no_allocate.v8.b32 {%r4,%r5,%r6,%r7,%r8,%r9,%r10,%r11}, [%rd3];
  ld.global.nc.L1::no_allocate.v8.b32 {%r4,%r5,%r6,%r7,%r8,%r9,%r10,%r11}, [%rd3+32];
  st.global.v8.b32 [%rd6], {%r4,%r5,%r6,%r7,%r8,%r9,%r10,%r11};
  add.u64 %rd3, %rd3, 32;
  add.u32 %r0, %r0, 1;
  setp.lt.u32 %p0, %r0, 16;
  @%p0 bra L_lp;
  ret;
}
"#;
  let rep_ok = vet_ptx(valid_v8, &VetOptions::default()).unwrap();
  assert!(
    !rep_ok.findings.iter().any(|f| f.rule_id == "gmem-256b-legality"),
    "valid 32B-aligned v8 kernel must pass cleanly: {:?}",
    rep_ok.findings
  );

  // Even-masked lane `(tid.x & -2) << 4` is 32B-aligned -> PASS.
  let even_lane = valid_v8.replace(
    "shl.b32 %r2, %r1, 5;",
    "and.b32 %r1, %r1, -2;\n  shl.b32 %r2, %r1, 4;",
  );
  assert!(!has_rule(&even_lane, "gmem-256b-legality", Severity::Reject));

  // Realigned `add +16` followed by `[%rd+16]` (= +32) -> PASS.
  let realigned = r#"
.version 8.8
.target sm_100a
.address_size 64
.visible .entry v8_realign(.param .u64 p_in) .reqntid 128, 1, 1 {
  .reg .b32 %r<8>;
  .reg .b64 %rd<2>;
  ld.param.u64 %rd0, [p_in];
  add.u64 %rd1, %rd0, 16;
  ld.global.nc.L1::no_allocate.v8.b32 {%r0,%r1,%r2,%r3,%r4,%r5,%r6,%r7}, [%rd1+16];
  ret;
}
"#;
  assert!(!has_rule(realigned, "gmem-256b-legality", Severity::Reject));

  // 2. Arch legality: pre-Blackwell (< sm_100) -> REJECT (both .v8.b32 and .v4.b64).
  let bad_sm90 = valid_v8.replace(".target sm_100a", ".target sm_90a");
  assert!(has_rule(&bad_sm90, "gmem-256b-legality", Severity::Reject));
  let bad_v4b64_sm90 = r#"
.version 8.8
.target sm_90a
.address_size 64
.visible .entry v4_b64(.param .u64 p_in) .reqntid 128, 1, 1 {
  .reg .b64 %rd<5>;
  ld.param.u64 %rd0, [p_in];
  ld.global.v4.b64 {%rd1,%rd2,%rd3,%rd4}, [%rd0];
  ret;
}
"#;
  assert!(has_rule(bad_v4b64_sm90, "gmem-256b-legality", Severity::Reject));

  // 3. PTX version legality: .version < 8.8 even on sm_100a/sm_120a -> REJECT.
  let bad_ver = valid_v8.replace(".version 8.8", ".version 8.7");
  assert!(has_rule(&bad_ver, "gmem-256b-legality", Severity::Reject));

  // 4. Static 32B alignment failures -> REJECT.
  // 4a. Immediate offset +16 (not divisible by 32).
  let bad_imm = valid_v8.replace("[%rd3+32]", "[%rd3+16]");
  assert!(has_rule(&bad_imm, "gmem-256b-legality", Severity::Reject));

  // 4b. Unaligned lane shift `shl 4` (16B stride per thread).
  let bad_shift = valid_v8.replace("shl.b32 %r2, %r1, 5;", "shl.b32 %r2, %r1, 4;");
  assert!(has_rule(&bad_shift, "gmem-256b-legality", Severity::Reject));

  // 4c. Unaligned loop pointer stride `add.u64 %rd3, %rd3, 16;`.
  let bad_loop_stride = valid_v8.replace("add.u64 %rd3, %rd3, 32;", "add.u64 %rd3, %rd3, 16;");
  assert!(has_rule(&bad_loop_stride, "gmem-256b-legality", Severity::Reject));

  // 4d. Unaligned `mul.wide.u32` stride (16B per lane) on st.global.v8.f32.
  let bad_st_mul = r#"
.version 8.8
.target sm_100a
.address_size 64
.visible .entry v8_bad_st(.param .u64 p_out) .reqntid 128, 1, 1 {
  .reg .b32 %r<2>;
  .reg .f32 %f<8>;
  .reg .b64 %rd<3>;
  ld.param.u64 %rd0, [p_out];
  mov.u32 %r0, %tid.x;
  mul.wide.u32 %rd1, %r0, 16;
  add.u64 %rd2, %rd0, %rd1;
  st.global.v8.f32 [%rd2], {%f0,%f1,%f2,%f3,%f4,%f5,%f6,%f7};
  ret;
}
"#;
  assert!(has_rule(bad_st_mul, "gmem-256b-legality", Severity::Reject));

  // 5. Soundness regressions:
  // 5a. VaryingMod(s) * Coset(32, c) with s*c % 32 == 0 is UniformPow2(tz(c)), NOT Coset(32, 0):
  //     (%ctaid.x + %laneid*4)*8 has alignment 8B, so +4 breaks 8B alignment (REJECT),
  //     while +16 can align when %ctaid.x is even (PASS, no false positive).
  let varying_mul_bad = r#"
.version 8.8
.target sm_100a
.address_size 64
.visible .entry v8_var_mul(.param .u64 p_in) .reqntid 128, 1, 1 {
  .reg .b32 %r<12>;
  .reg .b64 %rd<3>;
  ld.param.u64 %rd0, [p_in];
  mov.u32 %r0, %ctaid.x;
  mov.u32 %r1, %laneid;
  mad.lo.u32 %r2, %r1, 4, %r0;
  mul.wide.u32 %rd1, %r2, 8;
  add.u64 %rd2, %rd0, %rd1;
  ld.global.v8.b32 {%r4,%r5,%r6,%r7,%r8,%r9,%r10,%r11}, [%rd2+4];
  ret;
}
"#;
  assert!(has_rule(varying_mul_bad, "gmem-256b-legality", Severity::Reject));
  let varying_mul_maybe_ok = varying_mul_bad.replace("[%rd2+4]", "[%rd2+16]");
  assert!(!has_rule(&varying_mul_maybe_ok, "gmem-256b-legality", Severity::Reject));

  // 5b. Unknown pointer from ld.global.u64 + immediate offset +16 could realign -> must NOT false-positive.
  let unknown_base_realign = r#"
.version 8.8
.target sm_100a
.address_size 64
.visible .entry v8_unk_base(.param .u64 p_tbl) .reqntid 128, 1, 1 {
  .reg .b32 %r<8>;
  .reg .b64 %rd<2>;
  ld.param.u64 %rd0, [p_tbl];
  ld.global.u64 %rd1, [%rd0];
  ld.global.v8.b32 {%r0,%r1,%r2,%r3,%r4,%r5,%r6,%r7}, [%rd1+16];
  ret;
}
"#;
  assert!(!has_rule(unknown_base_realign, "gmem-256b-legality", Severity::Reject));

  // 5c. Guarded selp choosing between 0-mod-32 and 16-mod-32 pointer -> must NOT false-positive.
  //     Also ld.param.s64 is a signed scalar (not an assumed 32B-aligned pointer).
  let selp_and_s64 = r#"
.version 8.8
.target sm_100a
.address_size 64
.visible .entry v8_selp(.param .u64 p_in, .param .s64 p_off) .reqntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<8>;
  .reg .s64 %sd<2>;
  .reg .b64 %rd<5>;
  ld.param.u64 %rd0, [p_in];
  ld.param.s64 %sd0, [p_off];
  add.u64 %rd1, %rd0, 16;
  setp.eq.s64 %p0, %sd0, 0;
  selp.u64 %rd2, %rd0, %rd1, %p0;
  @%p0 ld.global.v8.b32 {%r0,%r1,%r2,%r3,%r4,%r5,%r6,%r7}, [%rd2];
  add.u64 %rd3, %rd0, %sd0;
  ld.global.v8.b32 {%r0,%r1,%r2,%r3,%r4,%r5,%r6,%r7}, [%rd3+16];
  ret;
}
"#;
  assert!(!has_rule(selp_and_s64, "gmem-256b-legality", Severity::Reject));

  // 5d. Predicated 64-bit init in a full kernel does not join with a phantom 32B-aligned seed.
  let pred_init = r#"
.version 8.8
.target sm_100a
.address_size 64
.visible .entry v8_pred_init(.param .u64 p_in, .param .u32 p_flag) .reqntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<9>;
  .reg .b64 %rd<2>;
  ld.param.u64 %rd0, [p_in];
  ld.param.u32 %r8, [p_flag];
  setp.ne.u32 %p0, %r8, 0;
  @%p0 add.u64 %rd1, %rd0, 16;
  @%p0 ld.global.v8.b32 {%r0,%r1,%r2,%r3,%r4,%r5,%r6,%r7}, [%rd1];
  ret;
}
"#;
  assert!(has_rule(pred_init, "gmem-256b-legality", Severity::Reject));

  // 6. R2 soundness regressions:
  // 6a. Predicated alignment peeling (`@%p0 add.u64 %rd0, %rd0, 16;`) must NOT false-positive.
  let pred_peel = r#"
.version 8.8
.target sm_100a
.address_size 64
.visible .entry v8_peel(.param .u64 p_in) .reqntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<8>;
  .reg .b64 %rd<2>;
  ld.param.u64 %rd0, [p_in];
  and.b64 %rd1, %rd0, 16;
  setp.ne.u64 %p0, %rd1, 0;
  @%p0 add.u64 %rd0, %rd0, 16;
  ld.global.v8.b32 {%r0,%r1,%r2,%r3,%r4,%r5,%r6,%r7}, [%rd0];
  ret;
}
"#;
  assert!(!has_rule(pred_peel, "gmem-256b-legality", Severity::Reject));

  // 6b. Consecutive bitmasks on %laneid (`(%laneid & 3) & -4 == 0`) must NOT false-positive.
  let mask_zero = r#"
.version 8.8
.target sm_100a
.address_size 64
.visible .entry v8_mask_zero(.param .u64 p_in) .reqntid 128, 1, 1 {
  .reg .b32 %r<11>;
  .reg .b64 %rd<3>;
  ld.param.u64 %rd0, [p_in];
  mov.u32 %r0, %laneid;
  and.b32 %r1, %r0, 3;
  and.b32 %r2, %r1, -4;
  cvt.u64.u32 %rd1, %r2;
  add.u64 %rd2, %rd0, %rd1;
  ld.global.v8.b32 {%r3,%r4,%r5,%r6,%r7,%r8,%r9,%r10}, [%rd2];
  ret;
}
"#;
  assert!(!has_rule(mask_zero, "gmem-256b-legality", Severity::Reject));

  // 6c. Saturating cvt.sat.u32.s32 clamps negative -16 to 0 -> must NOT false-positive.
  let cvt_sat = r#"
.version 8.8
.target sm_100a
.address_size 64
.visible .entry v8_cvt_sat(.param .u64 p_in) .reqntid 128, 1, 1 {
  .reg .b32 %r<10>;
  .reg .b64 %rd<3>;
  ld.param.u64 %rd0, [p_in];
  mov.s32 %r0, -16;
  cvt.sat.u32.s32 %r1, %r0;
  cvt.u64.u32 %rd1, %r1;
  add.u64 %rd2, %rd0, %rd1;
  ld.global.v8.b32 {%r2,%r3,%r4,%r5,%r6,%r7,%r8,%r9}, [%rd2];
  ret;
}
"#;
  assert!(!has_rule(cvt_sat, "gmem-256b-legality", Severity::Reject));

  // 6d. UniformCoset preserves remainder through register `add.u64 +4` (catches `[%rd3]`) and realigns at `[%rd3+4]`.
  let uniform_coset_bad = r#"
.version 8.8
.target sm_100a
.address_size 64
.visible .entry v8_ucoset(.param .u64 p_in) .reqntid 128, 1, 1 {
  .reg .b32 %r<12>;
  .reg .b64 %rd<4>;
  ld.param.u64 %rd0, [p_in];
  mov.u32 %r0, %ctaid.x;
  mov.u32 %r1, %laneid;
  mad.lo.u32 %r2, %r1, 4, %r0;
  mul.wide.u32 %rd1, %r2, 8;
  add.u64 %rd2, %rd0, %rd1;
  add.u64 %rd3, %rd2, 4;
  ld.global.v8.b32 {%r4,%r5,%r6,%r7,%r8,%r9,%r10,%r11}, [%rd3];
  ret;
}
"#;
  assert!(has_rule(uniform_coset_bad, "gmem-256b-legality", Severity::Reject));
  let uniform_coset_realigned = uniform_coset_bad.replace("[%rd3]", "[%rd3+4]");
  assert!(!has_rule(&uniform_coset_realigned, "gmem-256b-legality", Severity::Reject));

  // 7. R3 soundness regressions:
  // 7a. Lane-divergent selp (24 vs 8, or two Uniform params) added to lane-varying offset -> 32B aligned, PASS.
  let selp_cancel = r#"
.version 8.8
.target sm_100a
.address_size 64
.visible .entry v8_selp_cancel(.param .u64 p_in, .param .u32 p_even, .param .u32 p_odd) .reqntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<16>;
  .reg .b64 %rd<4>;
  ld.param.u64 %rd0, [p_in];
  ld.param.u32 %r13, [p_even];
  ld.param.u32 %r14, [p_odd];
  mov.u32 %r0, %tid.x;
  shl.b32 %r1, %r0, 4;
  add.u32 %r2, %r1, 8;
  and.b32 %r3, %r0, 1;
  setp.eq.u32 %p0, %r3, 0;
  selp.u32 %r4, 24, 8, %p0;
  add.u32 %r4, %r2, %r4;
  cvt.u64.u32 %rd1, %r4;
  add.u64 %rd2, %rd0, %rd1;
  ld.global.v8.b32 {%r5,%r6,%r7,%r8,%r9,%r10,%r11,%r12}, [%rd2];
  selp.u32 %r15, %r13, %r14, %p0;
  add.u32 %r15, %r1, %r15;
  cvt.u64.u32 %rd3, %r15;
  add.u64 %rd3, %rd0, %rd3;
  ld.global.v8.b32 {%r5,%r6,%r7,%r8,%r9,%r10,%r11,%r12}, [%rd3];
  ret;
}
"#;
  assert!(!has_rule(selp_cancel, "gmem-256b-legality", Severity::Reject));

  // 7b. Opposing-stride loop (`%rd0 += 16`, `%r0 -= 16`) stays 32B-aligned -> PASS.
  let opposing_stride = r#"
.version 8.8
.target sm_100a
.address_size 64
.visible .entry v8_opposing(.param .u64 p_in, .param .u32 p_off) .reqntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<12>;
  .reg .b64 %rd<3>;
  ld.param.u64 %rd0, [p_in];
  ld.param.u32 %r0, [p_off];
  mov.u32 %r1, 0;
L_lp:
  cvt.u64.u32 %rd1, %r0;
  add.u64 %rd2, %rd0, %rd1;
  ld.global.v8.b32 {%r4,%r5,%r6,%r7,%r8,%r9,%r10,%r11}, [%rd2];
  add.u64 %rd0, %rd0, 16;
  sub.u32 %r0, %r0, 16;
  add.u32 %r1, %r1, 1;
  setp.lt.u32 %p0, %r1, 4;
  @%p0 bra L_lp;
  ret;
}
"#;
  assert!(!has_rule(opposing_stride, "gmem-256b-legality", Severity::Reject));

  // 7c. Multiplying lane-varying pointer by 1 and subtracting the lane term cancels cleanly -> PASS.
  let mul1_cancel = r#"
.version 8.8
.target sm_100a
.address_size 64
.visible .entry v8_mul1(.param .u64 p_in) .reqntid 128, 1, 1 {
  .reg .b32 %r<10>;
  .reg .b64 %rd<5>;
  ld.param.u64 %rd0, [p_in];
  mov.u32 %r0, %tid.x;
  shl.b32 %r1, %r0, 4;
  cvt.u64.u32 %rd1, %r1;
  add.u64 %rd2, %rd0, %rd1;
  mul.lo.u64 %rd3, %rd2, 1;
  sub.u64 %rd4, %rd3, %rd1;
  ld.global.v8.b32 {%r2,%r3,%r4,%r5,%r6,%r7,%r8,%r9}, [%rd4];
  ret;
}
"#;
  assert!(!has_rule(mul1_cancel, "gmem-256b-legality", Severity::Reject));

  // 7d. Loop header merging two forward preds (+4 and +20) + backedge keeps +4 (mod 16) -> REJECT regardless of pred order.
  let two_pred_loop = r#"
.version 8.8
.target sm_100a
.address_size 64
.visible .entry v8_two_pred(.param .u64 p_in, .param .u32 p_flag) .reqntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<10>;
  .reg .b64 %rd<2>;
  ld.param.u64 %rd0, [p_in];
  ld.param.u32 %r0, [p_flag];
  setp.eq.u32 %p0, %r0, 0;
  @%p0 bra L_p2;
  add.u64 %rd1, %rd0, 4;
  bra L_lp;
L_p2:
  add.u64 %rd1, %rd0, 20;
L_lp:
  ld.global.v8.b32 {%r2,%r3,%r4,%r5,%r6,%r7,%r8,%r9}, [%rd1];
  add.u32 %r0, %r0, 1;
  setp.lt.u32 %p0, %r0, 4;
  @%p0 bra L_lp;
  ret;
}
"#;
  assert!(has_rule(two_pred_loop, "gmem-256b-legality", Severity::Reject));

  // 8. R4 soundness regressions:
  // 8a. Lane-predicated round-up of `tid.x << 4` via selp aligns every lane to 32B -> PASS.
  let selp_roundup = r#"
.version 8.8
.target sm_100a
.address_size 64
.visible .entry v8_selp_up(.param .u64 p_in) .reqntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<13>;
  .reg .b64 %rd<3>;
  ld.param.u64 %rd0, [p_in];
  mov.u32 %r0, %tid.x;
  shl.b32 %r1, %r0, 4;
  add.u32 %r2, %r1, 16;
  and.b32 %r3, %r0, 1;
  setp.eq.u32 %p0, %r3, 0;
  selp.u32 %r4, %r1, %r2, %p0;
  cvt.u64.u32 %rd1, %r4;
  add.u64 %rd2, %rd0, %rd1;
  ld.global.v8.b32 {%r5,%r6,%r7,%r8,%r9,%r10,%r11,%r12}, [%rd2];
  ret;
}
"#;
  assert!(!has_rule(selp_roundup, "gmem-256b-legality", Severity::Reject));

  // 8b. Lane-divergent loop accumulating a runtime Uniform param does not preserve Uniform at exit -> PASS.
  let div_loop_uniform = r#"
.version 8.8
.target sm_100a
.address_size 64
.visible .entry v8_div_lp(.param .u64 p_in, .param .u32 p_step) .reqntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<14>;
  .reg .b64 %rd<3>;
  ld.param.u64 %rd0, [p_in];
  ld.param.u32 %r10, [p_step];
  mov.u32 %r0, %tid.x;
  and.b32 %r1, %r0, 1;
  add.u32 %r1, %r1, 1;
  mov.u32 %r2, 0;
  mov.u32 %r3, 0;
L_lp:
  add.u32 %r2, %r2, %r10;
  add.u32 %r3, %r3, 1;
  setp.lt.u32 %p0, %r3, %r1;
  @%p0 bra L_lp;
  shl.b32 %r4, %r0, 4;
  add.u32 %r4, %r4, %r2;
  add.u32 %r4, %r4, 16;
  cvt.u64.u32 %rd1, %r4;
  add.u64 %rd2, %rd0, %rd1;
  ld.global.v8.b32 {%r5,%r6,%r7,%r8,%r9,%r11,%r12,%r13}, [%rd2];
  ret;
}
"#;
  assert!(!has_rule(div_loop_uniform, "gmem-256b-legality", Severity::Reject));

  // 8c. .param .u64 integer offsets used in add/sub/neg/cvt.u32/and/xor do not leak assumed 32B alignment -> PASS.
  let u64_int_ops = r#"
.version 8.8
.target sm_100a
.address_size 64
.visible .entry v8_u64_int(.param .u64 p_in, .param .u64 p_off) .maxntid 128, 4, 1 {
  .reg .b32 %r<10>;
  .reg .b64 %rd<9>;
  ld.param.u64 %rd0, [p_in];
  ld.param.u64 %rd1, [p_off];
  add.u64 %rd2, %rd0, %rd1;
  ld.global.v8.b32 {%r0,%r1,%r2,%r3,%r4,%r5,%r6,%r7}, [%rd2+16];
  neg.s64 %rd3, %rd1;
  add.u64 %rd3, %rd0, %rd3;
  ld.global.v8.b32 {%r0,%r1,%r2,%r3,%r4,%r5,%r6,%r7}, [%rd3+16];
  cvt.u32.u64 %r8, %rd1;
  cvt.u64.u32 %rd4, %r8;
  add.u64 %rd4, %rd0, %rd4;
  ld.global.v8.b32 {%r0,%r1,%r2,%r3,%r4,%r5,%r6,%r7}, [%rd4+16];
  and.b64 %rd5, %rd1, 16;
  add.u64 %rd5, %rd0, %rd5;
  ld.global.v8.b32 {%r0,%r1,%r2,%r3,%r4,%r5,%r6,%r7}, [%rd5+16];
  xor.b64 %rd6, %rd1, 16;
  add.u64 %rd6, %rd0, %rd6;
  ld.global.v8.b32 {%r0,%r1,%r2,%r3,%r4,%r5,%r6,%r7}, [%rd6];
  mov.u32 %r9, %tid.y;
  shl.b32 %r9, %r9, 4;
  cvt.u64.u32 %rd7, %r9;
  add.u64 %rd8, %rd0, %rd7;
  ld.global.v8.b32 {%r0,%r1,%r2,%r3,%r4,%r5,%r6,%r7}, [%rd8];
  ret;
}
"#;
  assert!(!has_rule(u64_int_ops, "gmem-256b-legality", Severity::Reject));

  // 9. R5 soundness regressions:
  // 9a. `has_ptr` stays tracked through `add` with `< 32` alignment and through `selp` so a second ptr add degrades -> PASS.
  let has_ptr_survives = r#"
.version 8.8
.target sm_100a
.address_size 64
.visible .entry v8_has_ptr(.param .u64 p_in, .param .u64 p_off) .reqntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<10>;
  .reg .b64 %rd<7>;
  ld.param.u64 %rd0, [p_in];
  ld.param.u64 %rd1, [p_off];
  mov.u32 %r0, %ctaid.x;
  shl.b32 %r1, %r0, 3;
  cvt.u64.u32 %rd2, %r1;
  add.u64 %rd3, %rd1, %rd2;
  add.u64 %rd4, %rd0, %rd3;
  ld.global.v8.b32 {%r2,%r3,%r4,%r5,%r6,%r7,%r8,%r9}, [%rd4+4];
  setp.ne.u64 %p0, %rd1, 0;
  selp.u64 %rd5, %rd1, 0, %p0;
  add.u64 %rd6, %rd0, %rd5;
  ld.global.v8.b32 {%r2,%r3,%r4,%r5,%r6,%r7,%r8,%r9}, [%rd6+16];
  ret;
}
"#;
  assert!(!has_rule(has_ptr_survives, "gmem-256b-legality", Severity::Reject));

  // 9b. `LoopStep` from a pre-loop alignment-peeling warmup loop must NOT reject a post-loop 256-bit load -> PASS.
  let post_loop_aligned = r#"
.version 8.8
.target sm_100a
.address_size 64
.visible .entry v8_post_lp(.param .u64 p_in) .reqntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<10>;
  .reg .b64 %rd<2>;
  ld.param.u64 %rd0, [p_in];
  mov.u32 %r0, 0;
L_warmup:
  ld.global.u32 %r1, [%rd0];
  add.u64 %rd0, %rd0, 16;
  add.u32 %r0, %r0, 1;
  setp.lt.u32 %p0, %r0, 4;
  @%p0 bra L_warmup;
  ld.global.v8.b32 {%r2,%r3,%r4,%r5,%r6,%r7,%r8,%r9}, [%rd0];
  ret;
}
"#;
  assert!(!has_rule(post_loop_aligned, "gmem-256b-legality", Severity::Reject));

  // 9c. `%tid.y` under `.maxntid 1, 32, 1` is NOT falsely tagged Uniform (`%laneid - %tid.y == 0`) -> PASS.
  let tid_y_maxntid = r#"
.version 8.8
.target sm_100a
.address_size 64
.visible .entry v8_tidy_max(.param .u64 p_in) .maxntid 1, 32, 1 {
  .reg .b32 %r<12>;
  .reg .b64 %rd<3>;
  ld.param.u64 %rd0, [p_in];
  mov.u32 %r0, %laneid;
  mov.u32 %r1, %tid.y;
  sub.u32 %r2, %r0, %r1;
  shl.b32 %r3, %r2, 4;
  cvt.u64.u32 %rd1, %r3;
  add.u64 %rd2, %rd0, %rd1;
  ld.global.v8.b32 {%r4,%r5,%r6,%r7,%r8,%r9,%r10,%r11}, [%rd2];
  ret;
}
"#;
  assert!(!has_rule(tid_y_maxntid, "gmem-256b-legality", Severity::Reject));

  // 10. R6 soundness regressions:
  // 10a. Lane-divergent alignment-peeling `while` loop aligns every lane before exit -> PASS.
  let lane_align_loop = r#"
.version 8.8
.target sm_100a
.address_size 64
.visible .entry v8_lane_align_loop(.param .u64 p_in) .reqntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<12>;
  .reg .b64 %rd<3>;
  ld.param.u64 %rd0, [p_in];
  mov.u32 %r0, %tid.x;
  shl.b32 %r1, %r0, 4;
  cvt.u64.u32 %rd1, %r1;
  add.u64 %rd2, %rd0, %rd1;
L_align:
  and.b64 %rd1, %rd2, 31;
  setp.eq.u64 %p0, %rd1, 0;
  @%p0 bra L_done;
  add.u64 %rd2, %rd2, 16;
  bra L_align;
L_done:
  ld.global.v8.b32 {%r4,%r5,%r6,%r7,%r8,%r9,%r10,%r11}, [%rd2];
  ret;
}
"#;
  assert!(!has_rule(lane_align_loop, "gmem-256b-legality", Severity::Reject));

  // 10b. Indexed byte-offset loop (`off += 16`) added to `.param .u64` base pointer -> REJECT.
  let bad_indexed_loop = r#"
.version 8.8
.target sm_100a
.address_size 64
.visible .entry v8_bad_indexed_loop(.param .u64 p_in) .reqntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<10>;
  .reg .b64 %rd<3>;
  ld.param.u64 %rd0, [p_in];
  mov.u32 %r0, 0;
L_lp:
  cvt.u64.u32 %rd1, %r0;
  add.u64 %rd2, %rd0, %rd1;
  ld.global.v8.b32 {%r2,%r3,%r4,%r5,%r6,%r7,%r8,%r9}, [%rd2];
  add.u32 %r0, %r0, 16;
  setp.lt.u32 %p0, %r0, 256;
  @%p0 bra L_lp;
  ret;
}
"#;
  assert!(has_rule(bad_indexed_loop, "gmem-256b-legality", Severity::Reject));

  // 11. R7 soundness regressions:
  // 11a. Mutated `has_ptr` register in a lane-divergent loop degrades Uniform to Plain -> PASS.
  let div_loop_has_ptr = r#"
.version 8.8
.target sm_100a
.address_size 64
.visible .entry v8_div_ptr(.param .u64 p_in, .param .u64 p_off) .reqntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<12>;
  .reg .b64 %rd<5>;
  ld.param.u64 %rd0, [p_in];
  ld.param.u64 %rd1, [p_off];
  mov.u32 %r0, %tid.x;
  and.b32 %r1, %r0, 1;
  mov.u64 %rd2, 0;
  mov.u32 %r2, 0;
L_lp:
  setp.lt.u32 %p0, %r2, %r1;
  @!%p0 bra L_done;
  mov.u64 %rd2, %rd1;
  add.u32 %r2, %r2, 1;
  bra L_lp;
L_done:
  add.u64 %rd3, %rd0, %rd2;
  shl.b32 %r3, %r0, 4;
  cvt.u64.u32 %rd4, %r3;
  add.u64 %rd3, %rd3, %rd4;
  ld.global.v8.b32 {%r4,%r5,%r6,%r7,%r8,%r9,%r10,%r11}, [%rd3];
  ret;
}
"#;
  assert!(!has_rule(div_loop_has_ptr, "gmem-256b-legality", Severity::Reject));

  // 11b. `call` return `ld.param`, register-indexed `ld.param`, and `.func` args under `--check-funcs` -> PASS.
  let call_and_func = r#"
.version 8.8
.target sm_100a
.address_size 64
.func (.reg .u64 %ret_p) helper(.reg .u64 %arg_p) {
  .reg .b32 %r<8>;
  ld.global.v8.b32 {%r0,%r1,%r2,%r3,%r4,%r5,%r6,%r7}, [%arg_p+16];
  add.u64 %ret_p, %arg_p, 16;
  ret;
}
.visible .entry v8_call_ret(.param .u64 p_in, .param .align 8 .b8 p_arr[64]) .reqntid 128, 1, 1 {
  .reg .b32 %r<12>;
  .reg .b64 %rd<5>;
  ld.param.u64 %rd0, [p_in];
  mov.u32 %r0, %tid.x;
  shl.b32 %r1, %r0, 4;
  {
    .param .u64 param0;
    .param .u64 retval0;
    st.param.u64 [param0], %rd0;
    call.uni (retval0), helper, (param0);
    ld.param.u64 %rd1, [retval0];
  }
  ld.global.v8.b32 {%r4,%r5,%r6,%r7,%r8,%r9,%r10,%r11}, [%rd1+16];
  mov.u64 %rd2, p_arr;
  cvt.u64.u32 %rd3, %r0;
  add.u64 %rd2, %rd2, %rd3;
  ld.param.u32 %r2, [%rd2];
  add.u32 %r3, %r1, %r2;
  cvt.u64.u32 %rd4, %r3;
  add.u64 %rd4, %rd0, %rd4;
  ld.global.v8.b32 {%r4,%r5,%r6,%r7,%r8,%r9,%r10,%r11}, [%rd4];
  ret;
}
"#;
  let func_opts = VetOptions { check_device_funcs: true, ..Default::default() };
  let rep_cf = vet_ptx(call_and_func, &func_opts).unwrap();
  assert!(
    !rep_cf.findings.iter().any(|f| f.rule_id == "gmem-256b-legality"),
    "call retval / indexed ld.param / .func must not false-positive: {:?}",
    rep_cf.findings
  );

  // 12. R8 soundness regression: irreducible outer SCC entering inner natural loop `L_B` from non-body `L_u`
  //     must merge `L_u -> L_B` as a forward (divergent) edge, not a loop-invariant backedge -> PASS.
  let irred_loop = r#"
.version 8.8
.target sm_100a
.address_size 64
.visible .entry v8_irred(.param .u64 p_in, .param .u32 p_step, .param .u32 p_flag) .reqntid 128, 1, 1 {
  .reg .pred %p<3>;
  .reg .b32 %r<14>;
  .reg .b64 %rd<3>;
  ld.param.u64 %rd0, [p_in];
  ld.param.u32 %r1, [p_step];
  ld.param.u32 %r12, [p_flag];
  mov.u32 %r0, %tid.x;
  and.b32 %r2, %r0, 1;
  setp.eq.u32 %p0, %r2, 0;
  setp.ne.u32 %p1, %r12, 0;
  @%p0 bra L_A;
L_u:
  mov.u32 %r3, %r1;
  @%p1 bra L_A;
  bra L_B;
L_A:
  mov.u32 %r3, 0;
L_B:
  shl.b32 %r13, %r0, 4;
  add.u32 %r13, %r13, %r3;
  cvt.u64.u32 %rd1, %r13;
  add.u64 %rd2, %rd0, %rd1;
  ld.global.v8.b32 {%r4,%r5,%r6,%r7,%r8,%r9,%r10,%r11}, [%rd2];
  @%p1 bra L_D;
  setp.eq.u32 %p2, %r12, 2;
  @%p2 bra L_u;
  ret;
L_D:
  bra L_B;
}
"#;
  assert!(!has_rule(irred_loop, "gmem-256b-legality", Severity::Reject));

  // 13. R9 regression: unit loop counter multiplied by 16 via `mad.wide` rejects, while `* 32` passes.
  let bad_counter_mad16 = r#"
.version 8.8
.target sm_100a
.address_size 64
.visible .entry v8_mad16(.param .u64 p_in) .reqntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<10>;
  .reg .b64 %rd<3>;
  ld.param.u64 %rd0, [p_in];
  mov.u32 %r0, 0;
L_lp:
  mad.wide.u32 %rd2, %r0, 16, %rd0;
  ld.global.v8.b32 {%r2,%r3,%r4,%r5,%r6,%r7,%r8,%r9}, [%rd2];
  add.u32 %r0, %r0, 1;
  setp.lt.u32 %p0, %r0, 16;
  @%p0 bra L_lp;
  ret;
}
"#;
  assert!(has_rule(bad_counter_mad16, "gmem-256b-legality", Severity::Reject));
  let ok_counter_mad32 = bad_counter_mad16.replace(", 16, ", ", 32, ");
  assert!(!has_rule(&ok_counter_mad32, "gmem-256b-legality", Severity::Reject));
}
