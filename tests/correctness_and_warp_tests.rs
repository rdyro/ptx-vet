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
