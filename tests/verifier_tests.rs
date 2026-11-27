use ptx_vet::ir::{Arch, GpuGen};
use ptx_vet::parser::parse_ptx;
use ptx_vet::rules::custom::parse_rule_file;
use ptx_vet::rules::{Profile, Severity};
use ptx_vet::{vet_ptx, VetOptions};

fn rule_ids(src: &str, opts: &VetOptions) -> Vec<(String, Severity)> {
  let report = vet_ptx(src, opts).expect("PTX should parse cleanly");
  report.findings.into_iter().map(|f| (f.rule_id, f.severity)).collect()
}

fn has_rule(src: &str, id: &str) -> bool {
  rule_ids(src, &VetOptions::default()).iter().any(|(r, _)| r == id)
}

#[test]
fn parses_modern_nvptx_syntax_and_nested_loops() {
  let ptx = r#"
// Header comment
/* Block
   comment */
.version 9.3
.target sm_120a
.address_size 64

.visible .entry modern_kernel(
  .param .u64 .ptr .align 256 p0,
  .param .u64 .ptr .align 256 p1
)
.maxntid 128, 1, 1
.minnctapersm 1
{
  .reg .pred %p<6>;
  .reg .b32 %r<32>;
  .reg .b64 %rd<16>;
$L__entry:
  .loc 1 10 0
  ld.param::entry.b64 %rd1, [p0];
  elect.sync %r2|%p1, -1;
  {
    .reg .b32 %tmp;
    mov.u32 %tmp, 0;
  }
  mov.u32 %r3, 0;
$L__outer:
  mov.u32 %r4, 0;
$L__inner:
  ld.global.v4.b32 { %r10, %r11, %r12, %r13 }, [%rd1+64];
  add.s32 %r4, %r4, 1;
  setp.lt.s32 %p2, %r4, 16;
  @%p2 bra $L__inner;
  add.s32 %r3, %r3, 1;
  setp.lt.s32 %p3, %r3, 8;
  @!%p3 bra $L__done;
  bra $L__outer;
$L__done:
  ret;
}
"#;
  let m = parse_ptx(ptx).expect("should parse");
  assert_eq!(m.version, Some((9, 3)));
  assert_eq!(m.target, Some("sm_120a"));
  assert_eq!(m.arch.sm, 120);
  assert!(m.arch.is_accelerated());
  assert_eq!(m.kernels.len(), 1);
  let k = &m.kernels[0];
  assert_eq!(k.directives.maxntid, Some([128, 1, 1]));
  assert_eq!(k.directives.minnctapersm, Some(1));
  assert_eq!(k.loops.len(), 2);
  assert_eq!(k.caps.max_loop_depth, 2);

  let v4_ld = k.instructions.iter().find(|i| i.opcode == "ld" && i.vec_width == 4).unwrap();
  assert_eq!(v4_ld.loop_depth, 2);
  assert_eq!(v4_ld.transfer_bits(), 128);
  assert_eq!(v4_ld.dst_regs(), vec!["%r10", "%r11", "%r12", "%r13"]);

  let report = vet_ptx(ptx, &VetOptions::default()).unwrap();
  assert!(!report.is_rejected(true), "unexpected findings: {:?}", report.findings);
}

#[test]
fn clean_hopper_wgmma_tma_kernel_passes_with_zero_findings() {
  let ptx = r#"
.version 8.5
.target sm_90a
.address_size 64

.visible .entry hopper_gemm(
  .param .u64 a_desc,
  .param .u64 b_desc,
  .param .u64 c_ptr
)
.maxntid 128, 1, 1
.minnctapersm 1
{
  .reg .pred %p<4>;
  .reg .b32 %r<48>;
  .reg .b64 %rd<16>;
  .shared .align 128 .b8 smem_buf[32768];
  mov.u32 %r1, %tid.x;
  shfl.sync.idx.b32 %r2, %r1, 0, 31, -1;
  mov.u32 %r3, 0;
$L__kloop:
  cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%r4], [%rd1, {%r5, %r6}], [%r7];
  wgmma.fence.sync.aligned;
  wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%r10, %r11, %r12, %r13}, %rd2, %rd3, 1, 1, 1, 0, 0;
  wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%r10, %r11, %r12, %r13}, %rd4, %rd5, 1, 1, 1, 0, 0;
  wgmma.commit_group.sync.aligned;
  wgmma.wait_group.sync.aligned 1;
  add.s32 %r3, %r3, 1;
  setp.lt.s32 %p1, %r3, 64;
  @%p1 bra $L__kloop;
  wgmma.wait_group.sync.aligned 0;
  st.global.v4.b32 [%rd6], {%r10, %r11, %r12, %r13};
  ret;
}
"#;
  let report = vet_ptx(ptx, &VetOptions::default()).unwrap();
  assert!(report.findings.is_empty(), "expected clean pass, got: {:?}", report.findings);
  assert!(report.kernels[0].has_tensor_core);
  assert!(report.kernels[0].has_tma);
  assert_eq!(report.kernels[0].shared_bytes, 32768);
}

#[test]
fn clean_ampere_cp_async_ldmatrix_mma_passes() {
  let ptx = r#"
.version 8.0
.target sm_80
.address_size 64

.visible .entry ampere_gemm(.param .u64 a, .param .u64 b, .param .u64 c)
.reqntid 128, 1, 1
{
  .reg .pred %p<2>;
  .reg .b32 %r<40>;
  .reg .b64 %rd<8>;
  mov.u32 %r0, 0;
$L__k:
  cp.async.cg.shared.global [%r1], [%rd1], 16;
  cp.async.commit_group;
  cp.async.wait_group 1;
  bar.sync 0;
  ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r2, %r3, %r4, %r5}, [%r6];
  mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%r10, %r11, %r12, %r13}, {%r2, %r3, %r4, %r5}, {%r7, %r8}, {%r10, %r11, %r12, %r13};
  add.s32 %r0, %r0, 1;
  setp.lt.s32 %p0, %r0, 32;
  @%p0 bra $L__k;
  cp.async.wait_all;
  ret;
}
"#;
  let report = vet_ptx(ptx, &VetOptions::default()).unwrap();
  assert!(report.findings.is_empty(), "expected clean pass, got: {:?}", report.findings);
}

#[test]
fn rejects_local_mem_spill() {
  let ptx = r#"
.version 8.4
.target sm_90a
.address_size 64
.visible .entry spill_k(.param .u64 p) .maxntid 128, 1, 1 {
  .local .align 16 .b8 __local_depot0[256];
  .reg .b32 %r<8>;
  .reg .b64 %rd<4>;
  st.local.u32 [%rd1], %r1;
  ld.local.u32 %r2, [%rd1];
  ret;
}
"#;
  assert!(has_rule(ptx, "local-mem-spill"));
  let report = vet_ptx(ptx, &VetOptions::default()).unwrap();
  assert_eq!(report.kernels[0].local_bytes, 256);
}

#[test]
fn rejects_scalar_smem_for_mma() {
  let ptx = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry bad_mma(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<24>;
  mov.u32 %r0, 0;
$L__loop:
  ld.shared.b16 %r2, [%r1];
  ld.shared.b16 %r3, [%r1+2];
  mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%r10, %r11, %r12, %r13}, {%r2, %r3, %r4, %r5}, {%r6, %r7}, {%r10, %r11, %r12, %r13};
  add.s32 %r0, %r0, 1;
  setp.lt.s32 %p0, %r0, 16;
  @%p0 bra $L__loop;
  ret;
}
"#;
  assert!(has_rule(ptx, "scalar-smem-for-mma"));
}

#[test]
fn rejects_narrow_smem_store_and_narrow_gmem_in_loop() {
  let ptx = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry narrow_io(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<16>;
  .reg .b64 %rd<4>;
  mov.u32 %r0, 0;
$L__loop:
  ld.global.f32 %r1, [%rd1];
  ld.global.f32 %r2, [%rd1+4];
  add.f32 %r3, %r1, %r2;
  st.shared.f32 [%r4], %r3;
  st.shared.f32 [%r4+4], %r3;
  add.s32 %r0, %r0, 1;
  setp.lt.s32 %p0, %r0, 64;
  @%p0 bra $L__loop;
  ret;
}
"#;
  assert!(has_rule(ptx, "narrow-gmem-in-loop"));
  assert!(has_rule(ptx, "narrow-smem-store"));
}

#[test]
fn rejects_manual_gmem_to_smem_staging() {
  let ptx = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry manual_stage(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<16>;
  .reg .b64 %rd<4>;
  mov.u32 %r0, 0;
$L__loop:
  ld.global.v4.b32 {%r1, %r2, %r3, %r4}, [%rd1];
  st.shared.v4.b32 [%r5], {%r1, %r2, %r3, %r4};
  add.s32 %r0, %r0, 1;
  setp.lt.s32 %p0, %r0, 32;
  @%p0 bra $L__loop;
  ret;
}
"#;
  assert!(has_rule(ptx, "manual-gmem-to-smem-staging"));
}

#[test]
fn rejects_cp_async_l1_pollution_and_unpipelined_wait() {
  let ptx = r#"
.version 8.0
.target sm_80
.address_size 64
.visible .entry bad_pipe(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<8>;
  .reg .b64 %rd<4>;
  mov.u32 %r0, 0;
$L__loop:
  cp.async.ca.shared.global [%r1], [%rd1], 16;
  cp.async.commit_group;
  cp.async.wait_group 0;
  add.s32 %r0, %r0, 1;
  setp.lt.s32 %p0, %r0, 16;
  @%p0 bra $L__loop;
  ret;
}
"#;
  assert!(has_rule(ptx, "cp-async-l1-pollution"));
  assert!(has_rule(ptx, "unpipelined-async-wait"));
}

#[test]
fn rejects_hot_loop_layout_relayout_but_allows_prologue_shfl() {
  let ptx_bad = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry relayout_k(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<16>;
  mov.u32 %r0, 0;
$L__loop:
  shfl.sync.idx.b32 %r2, %r1, %r3, 31, -1;
  shfl.sync.idx.b32 %r4, %r2, %r5, 31, -1;
  add.s32 %r0, %r0, 1;
  setp.lt.s32 %p0, %r0, 16;
  @%p0 bra $L__loop;
  ret;
}
"#;
  assert!(has_rule(ptx_bad, "hot-loop-layout-relayout"));

  let ptx_prmt = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry prmt_k(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<16>;
  mov.u32 %r0, 0;
$L__loop:
  prmt.b32 %r1, %r2, %r3, 0x5410;
  prmt.b32 %r4, %r2, %r3, 0x7632;
  prmt.b32 %r5, %r2, %r3, 0x5410;
  prmt.b32 %r6, %r2, %r3, 0x7632;
  add.s32 %r0, %r0, 1;
  setp.lt.s32 %p0, %r0, 16;
  @%p0 bra $L__loop;
  ret;
}
"#;
  assert!(has_rule(ptx_prmt, "hot-loop-layout-relayout"));
}

#[test]
fn rejects_fp64_int_divrem_and_unapprox_fp32() {
  let ptx = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry bad_math(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<8>;
  .reg .f32 %f<8>;
  .reg .f64 %fd<4>;
  cvt.f64.f32 %fd1, %f1;
  mul.f64 %fd2, %fd1, %fd1;
  mov.u32 %r0, 0;
$L__loop:
  div.s32 %r1, %r0, %r2;
  rem.u32 %r3, %r0, %r2;
  div.rn.f32 %f2, %f1, %f3;
  add.s32 %r0, %r0, 1;
  setp.lt.s32 %p0, %r0, 32;
  @%p0 bra $L__loop;
  ret;
}
"#;
  assert!(has_rule(ptx, "accidental-fp64"));
  assert!(has_rule(ptx, "int-divrem-in-loop"));
  assert!(has_rule(ptx, "unapprox-fp32-in-loop"));
}

#[test]
fn rejects_f32_fma_loop_missed_tc() {
  let ptx = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry naive_gemm(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<8>;
  .reg .f32 %f<16>;
  mov.u32 %r0, 0;
$L__k:
  fma.rn.f32 %f0, %f8, %f9, %f0;
  fma.rn.f32 %f1, %f8, %f10, %f1;
  fma.rn.f32 %f2, %f8, %f11, %f2;
  fma.rn.f32 %f3, %f8, %f12, %f3;
  fma.rn.f32 %f4, %f8, %f13, %f4;
  fma.rn.f32 %f5, %f8, %f14, %f5;
  fma.rn.f32 %f6, %f8, %f15, %f6;
  fma.rn.f32 %f7, %f8, %f9, %f7;
  add.s32 %r0, %r0, 1;
  setp.lt.s32 %p0, %r0, 64;
  @%p0 bra $L__k;
  ret;
}
"#;
  assert!(has_rule(ptx, "f32-fma-loop-missed-tc"));
}

#[test]
fn rejects_excessive_bars_atomics_generic_addr_and_wgmma_hazard() {
  let ptx = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry hazard_k(.param .u64 p) {
  .reg .pred %p<2>;
  .reg .b32 %r<16>;
  .reg .b64 %rd<8>;
  mov.u32 %r0, 0;
$L__loop:
  bar.sync 0;
  bar.sync 0;
  ld.f32 %r2, [%rd1];
  ld.f32 %r3, [%rd1+4];
  ld.f32 %r4, [%rd1+8];
  ld.f32 %r5, [%rd1+12];
  atom.global.add.f32 %r6, [%rd2], %r2;
  wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%r10, %r11}, %rd3, %rd4, 1, 1, 1, 0, 0;
  add.s32 %r0, %r0, 1;
  setp.lt.s32 %p0, %r0, 16;
  @%p0 bra $L__loop;
  ret;
}
"#;
  assert!(has_rule(ptx, "excessive-bar-sync"));
  assert!(has_rule(ptx, "serializing-atomics-in-loop"));
  assert!(has_rule(ptx, "generic-addr-space-in-loop"));
  assert!(has_rule(ptx, "wgmma-sync-hazard"));
  assert!(has_rule(ptx, "missing-launch-bounds"));
}

#[test]
fn flags_register_pressure_cliff_and_supports_allow_filter() {
  let ptx = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry huge_regs(.param .u64 p)
.maxntid 256, 1, 1
.maxnreg 280
{
  .reg .b64 %rd<220>;
  ret;
}
"#;
  assert!(has_rule(ptx, "register-pressure-cliff"));

  let mut opts = VetOptions::default();
  opts.allow_rules.insert("register-pressure-cliff".into());
  let report = vet_ptx(ptx, &opts).unwrap();
  assert!(report.findings.is_empty());
}

#[test]
fn json_report_escapes_strings_cleanly() {
  let ptx = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry k0(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .f64 %fd<2>;
  add.f64 %fd0, %fd1, %fd1;
  ret;
}
"#;
  let report = vet_ptx(ptx, &VetOptions::default()).unwrap();
  let json = report.to_json(false);
  assert!(json.starts_with("{\"rejected\":true,"));
  assert!(json.contains("\"rule_id\":\"accidental-fp64\""));
  assert!(json.contains("\"target\":\"sm_90a\""));
}

#[test]
fn persistent_kernel_outer_drain_and_warp_sync_pass_cleanly() {
  let ptx = r#"
.version 8.5
.target sm_90a
.address_size 64
.extern .shared .align 128 .b8 dyn_smem[];
.visible .entry persistent_fa3(.param .u64 a, .param .u64 b)
.maxntid 128, 1, 1
{
  .reg .pred %p<4>;
  .reg .b32 %r<48>;
  .reg .b64 %rd<16>;
  .shared .align 16 .b8 s1[128], s2[256];
  mov.u32 %r0, 0;
$L__outer_tile:
  mov.u32 %r1, 0;
$L__inner_k:
  cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%r4], [%rd1, {%r5, %r6}], [%r7];
  wgmma.fence.sync.aligned;
  wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%r10, %r11, %r12, %r13}, %rd2, %rd3, 1, 1, 1, 0, 0;
  wgmma.commit_group.sync.aligned;
  wgmma.wait_group.sync.aligned 1;
  bar.warp.sync 0xffffffff;
  bar.warp.sync 0xffffffff;
  shfl.sync.idx.b32 %r20, %r21, 0, 31, -1;
  add.s32 %r1, %r1, 1;
  setp.lt.s32 %p1, %r1, 32;
  @%p1 bra $L__inner_k;
  // Epilogue drain in outer persistent loop: must NOT be rejected.
  wgmma.wait_group.sync.aligned 0;
  add.s32 %r0, %r0, 1;
  setp.lt.s32 %p2, %r0, 16;
  @%p2 bra $L__outer_tile;
  ret;
}
"#;
  let report = vet_ptx(ptx, &VetOptions::default()).unwrap();
  assert!(report.findings.is_empty(), "expected clean pass, got: {:?}", report.findings);
  assert_eq!(report.kernels[0].shared_bytes, 384);
}

#[test]
fn blackwell_tcgen05_and_vectorized_axpy_pass_cleanly() {
  let ptx = r#"
.version 9.1
.target sm_100f
.address_size 64
.visible .entry tcgen05_k(.param .u64 p)
.maxntid 128, 1, 1
{
  .reg .pred %p<2>;
  .reg .b32 %r<16>;
  .reg .b64 %rd<8>;
  mov.u32 %r0, 0;
$L__k:
  ld.shared.b32 %r2, [%r1];
  tcgen05.mma.cta_group::1.kind::f16 [%r2], %rd1, %rd2, %r3, %p1;
  tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%r4];
$L__w:
  mbarrier.try_wait.parity.shared.b64 %p1, [%r4], %r5, %r6;
  @!%p1 bra $L__w;
  add.s32 %r0, %r0, 1;
  setp.lt.s32 %p0, %r0, 16;
  @%p0 bra $L__k;
  ret;
}

.visible .entry vec_axpy(.param .u64 x, .param .u64 y)
.maxntid 128, 1, 1
{
  .reg .pred %p<2>;
  .reg .b32 %r<4>;
  .reg .f32 %f<16>;
  .reg .b64 %rd<8>;
  mov.u32 %r0, 0;
$L__axpy:
  ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd1];
  ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%rd2];
  fma.rn.f32 %f8, %f0, %f12, %f4;
  fma.rn.f32 %f9, %f1, %f12, %f5;
  fma.rn.f32 %f10, %f2, %f12, %f6;
  fma.rn.f32 %f11, %f3, %f12, %f7;
  st.global.v4.f32 [%rd2], {%f8, %f9, %f10, %f11};
  add.s32 %r0, %r0, 1;
  setp.lt.s32 %p0, %r0, 32;
  @%p0 bra $L__axpy;
  ret;
}
"#;
  let report = vet_ptx(ptx, &VetOptions::default()).unwrap();
  assert_eq!(report.target, "sm_100f");
  assert!(report.findings.is_empty(), "expected clean pass, got: {:?}", report.findings);
}

#[test]
fn handles_nested_scoped_labels_brx_targets_cross_block_staging_and_cta_reg_reject() {
  let ptx = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry edge_cases(.param .u64 p)
.maxntid 512, 1, 1
.maxnreg 200
{
  .reg .pred %p<4>;
  .reg .b32 %r<16>;
  .reg .b64 %rd<200>;
  .reg .f32 %f<4>;
  {
$L_spin:
    mbarrier.try_wait.parity.shared.b64 %p1, [%r1], %r2;
    @!%p1 bra $L_spin;
  }
  {
$L_spin:
    mbarrier.try_wait.parity.shared.b64 %p2, [%r3], %r4;
    @!%p2 bra $L_spin;
  }
$L_brx:
  .branchtargets
    $L_case0,
    $L_case1;
  brx.idx %r5, $L_brx;
$L_case0:
  mov.u32 %r6, 0;
$L_sw_loop:
  @!%p3 bra $L_store;
  ld.global.v4.b32 {%r10, %r11, _, _}, [%rd1];
$L_store:
  st.shared.v4.b32 [%r7], {%r10, %r11, %r12, %r13};
  div.approx.f32 %f1, %f2, %f3;
  add.s32 %r6, %r6, 1;
  setp.lt.s32 %p0, %r6, 16;
  @%p0 bra $L_sw_loop;
$L_case1:
  ret;
}
"#;
  let m = parse_ptx(ptx).unwrap();
  let k = &m.kernels[0];
  // 2 scoped spin loops + 1 loop inside $L_case0 reachable via brx.idx
  assert_eq!(k.loops.len(), 3, "expected 3 distinct loops (2 scoped spins + 1 brx target loop)");

  let findings = rule_ids(ptx, &VetOptions::default());
  assert!(
    findings.iter().any(|(id, sev)| id == "register-pressure-cliff" && *sev == Severity::Reject),
    "cta_regs > 65536 must be Reject, got: {:?}",
    findings
  );
  assert!(findings.iter().any(|(id, sev)| id == "manual-gmem-to-smem-staging" && *sev == Severity::Reject));
  assert!(findings.iter().any(|(id, sev)| id == "unapprox-fp32-in-loop" && *sev == Severity::Warn));
}

#[test]
fn rejects_unpipelined_tma_loop_and_ignores_horner_polynomial_fmas() {
  let bad_tma = r#"
.version 8.5
.target sm_120a
.address_size 64
.visible .entry unpiped_tma(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<3>;
  .reg .b32 %r<16>;
  .reg .b64 %rd<8>;
  mov.u32 %r0, 0;
$L__k:
  cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%r4], [%rd1, {%r5, %r6}], [%r7];
$L__wait:
  mbarrier.try_wait.parity.shared.b64 %p1, [%r7], %r8, %r9;
  @!%p1 bra $L__wait;
  add.s32 %r0, %r0, 1;
  setp.lt.s32 %p2, %r0, 16;
  @%p2 bra $L__k;
  ret;
}
"#;
  assert!(has_rule(bad_tma, "unpipelined-tma-loop"));

  let horner_exp = r#"
.version 8.5
.target sm_120a
.address_size 64
.visible .entry horner_loop(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<4>;
  .reg .f32 %f<20>;
  mov.u32 %r0, 0;
$L__k:
  fma.rn.f32 %f1, %f0, 0f3BBB989D, 0f3F000000;
  fma.rn.f32 %f2, %f1, 0f3C888889, 0f3E2AAAAB;
  fma.rn.f32 %f3, %f2, 0f3D2AAAAB, 0f3F000000;
  fma.rn.f32 %f4, %f3, 0f3E2AAAAB, 0f3F800000;
  fma.rn.f32 %f5, %f4, 0f3F000000, 0f3F800000;
  fma.rn.f32 %f6, %f5, 0f3BBB989D, 0f3F000000;
  fma.rn.f32 %f7, %f6, 0f3C888889, 0f3E2AAAAB;
  fma.rn.f32 %f8, %f7, 0f3D2AAAAB, 0f3F000000;
  fma.rn.f32 %f9, %f8, 0f3E2AAAAB, 0f3F800000;
  fma.rn.f32 %f10, %f9, 0f3F000000, 0f3F800000;
  fma.rn.f32 %f11, %f10, 0f3BBB989D, 0f3F000000;
  fma.rn.f32 %f12, %f11, 0f3C888889, 0f3E2AAAAB;
  fma.rn.f32 %f13, %f12, 0f3D2AAAAB, 0f3F000000;
  fma.rn.f32 %f14, %f13, 0f3E2AAAAB, 0f3F800000;
  fma.rn.f32 %f15, %f14, 0f3F000000, 0f3F800000;
  fma.rn.f32 %f16, %f15, 0f3BBB989D, 0f3F000000;
  add.s32 %r0, %r0, 1;
  setp.lt.s32 %p0, %r0, 16;
  @%p0 bra $L__k;
  ret;
}
"#;
  let rep = vet_ptx(horner_exp, &VetOptions::default()).unwrap();
  assert!(rep.findings.is_empty(), "Horner polynomial FMAs must not trigger missed-tc: {:?}", rep.findings);
  assert!(rep.kernels[0].max_live_32bit_regs <= 4, "sequential SSA live pressure should be tiny, got {}", rep.kernels[0].max_live_32bit_regs);
}

#[test]
fn arch_matrix_covers_ampere_through_rubin_and_strict_profile() {
  assert_eq!(Arch::parse("a100").unwrap().gen(), GpuGen::Ampere);
  assert_eq!(Arch::parse("sm_89").unwrap().gen(), GpuGen::Ada);
  assert_eq!(Arch::parse("h100").unwrap().gen(), GpuGen::Hopper);
  assert_eq!(Arch::parse("b200").unwrap().gen(), GpuGen::BlackwellDc);
  assert_eq!(Arch::parse("b300").unwrap().gen(), GpuGen::BlackwellDc);
  assert_eq!(Arch::parse("thor").unwrap().gen(), GpuGen::BlackwellDc);
  assert_eq!(Arch::parse("rtx50").unwrap().gen(), GpuGen::BlackwellConsumer);
  assert_eq!(Arch::parse("gb10").unwrap().gen(), GpuGen::BlackwellConsumer);
  assert_eq!(Arch::parse("rubin").unwrap().gen(), GpuGen::Rubin);
  assert!(!Arch::parse("rtx50").unwrap().has_tcgen05());
  assert!(Arch::parse("b200").unwrap().has_tcgen05());
  assert!(Arch::parse("rubin").unwrap().has_tcgen05());

  let mma_ptx = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry legacy_mma(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<20>;
  .reg .b64 %rd<4>;
  mov.u32 %r0, 0;
$L__k:
  cp.async.cg.shared.global [%r1], [%rd1], 16;
  cp.async.commit_group;
  cp.async.wait_group 1;
  ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r2, %r3, %r4, %r5}, [%r6];
  mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%r10, %r11, %r12, %r13}, {%r2, %r3, %r4, %r5}, {%r7, %r8}, {%r10, %r11, %r12, %r13};
  add.s32 %r0, %r0, 1;
  setp.lt.s32 %p0, %r0, 16;
  @%p0 bra $L__k;
  ret;
}
"#;
  // Default profile passes; strict profile flags legacy mma + missing TMA on H100/B200/Rubin,
  // while RTX 50 (sm_120a) flags only missing TMA (mma.sync IS native on consumer Blackwell!).
  assert!(vet_ptx(mma_ptx, &VetOptions::default()).unwrap().findings.is_empty());

  let strict_h100 = VetOptions { profile: Profile::Strict, arch_override: Arch::parse("h100"), ..Default::default() };
  let h100_ids = rule_ids(mma_ptx, &strict_h100);
  assert!(h100_ids.iter().any(|(id, _)| id == "legacy-mma-on-hopper-plus"));
  assert!(h100_ids.iter().any(|(id, _)| id == "missing-tma-on-hopper-plus"));

  let strict_rtx50 = VetOptions { profile: Profile::Strict, arch_override: Arch::parse("rtx50"), ..Default::default() };
  let rtx50_ids = rule_ids(mma_ptx, &strict_rtx50);
  assert!(!rtx50_ids.iter().any(|(id, _)| id == "legacy-mma-on-hopper-plus"));
  assert!(rtx50_ids.iter().any(|(id, _)| id == "missing-tma-on-hopper-plus"));

  let strict_rubin = VetOptions { profile: Profile::Strict, arch_override: Arch::parse("rubin"), ..Default::default() };
  let rubin_ids = rule_ids(mma_ptx, &strict_rubin);
  assert!(rubin_ids.iter().any(|(id, _)| id == "legacy-mma-on-hopper-plus"));
}

#[test]
fn scientific_profile_allows_fp64_and_exact_ieee_but_still_rejects_int_div() {
  let sci_ptx = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry ode_step(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<4>;
  .reg .f32 %f<4>;
  .reg .f64 %fd<4>;
  mul.f64 %fd2, %fd0, %fd1;
  mov.u32 %r0, 0;
$L__k:
  div.rn.f32 %f2, %f0, %f1;
  add.s32 %r0, %r0, 1;
  setp.lt.s32 %p0, %r0, 16;
  @%p0 bra $L__k;
  ret;
}
"#;
  assert!(vet_ptx(sci_ptx, &VetOptions::default()).unwrap().is_rejected(false));
  let sci_opts = VetOptions { profile: Profile::Scientific, ..Default::default() };
  assert!(vet_ptx(sci_ptx, &sci_opts).unwrap().findings.is_empty());
}

#[test]
fn declarative_custom_rules_support_forbid_require_and_overrides() {
  let schema = r#"
[config]
warn = ["accidental-fp64"]

[[rule]]
id = "no-cvt-f16-in-loop"
severity = "reject"
opcode = "cvt"
mods_all = ["f32", "f16"]
min_loop_depth = 1
min_count = 2
why = "Too many fp16->fp32 casts in loop."
fix = "Keep operands in fp16."

[[rule]]
id = "must-use-tcgen06-on-rubin"
severity = "reject"
mode = "require"
gen = ["rubin"]
opcode = "tcgen06"
mods_any = ["mma"]
why = "Rubin kernels must use tcgen06.mma."
fix = "Emit tcgen06.mma."
"#;
  let loaded = parse_rule_file(schema).expect("schema should parse");
  let mut opts = VetOptions { arch_override: Arch::parse("rubin"), ..Default::default() };
  opts.apply_rule_file(loaded);

  let ptx = r#"
.version 9.3
.target sm_130a
.address_size 64
.visible .entry rubin_test(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<8>;
  .reg .f64 %fd<2>;
  add.f64 %fd0, %fd1, %fd1;
  mov.u32 %r0, 0;
$L__k:
  cvt.f32.f16 %r1, %r2;
  cvt.f32.f16 %r3, %r4;
  add.s32 %r0, %r0, 1;
  setp.lt.s32 %p0, %r0, 16;
  @%p0 bra $L__k;
  ret;
}
"#;
  let findings = rule_ids(ptx, &opts);
  assert!(findings.iter().any(|(id, sev)| id == "accidental-fp64" && *sev == Severity::Warn));
  assert!(findings.iter().any(|(id, sev)| id == "no-cvt-f16-in-loop" && *sev == Severity::Reject));
  assert!(findings.iter().any(|(id, sev)| id == "must-use-tcgen06-on-rubin" && *sev == Severity::Reject));

  // Verify unknown key in schema produces a clear line-numbered error.
  let bad_schema = "[[rule]]\nid = \"x\"\ntypo_key = 1\nwhy = \"w\"\n";
  assert!(parse_rule_file(bad_schema).is_err());
}

#[test]
fn rejects_tcgen05_sync_hazard() {
  let bad = r#"
.version 9.1
.target sm_100a
.address_size 64
.visible .entry bad_tcgen(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<8>;
  .reg .b64 %rd<4>;
  tcgen05.mma.cta_group::1.kind::f16 [%r1], %rd1, %rd2, %r2, %p1;
  ret;
}
"#;
  assert!(has_rule(bad, "tcgen05-sync-hazard"));
  // Rule::min_sm() must skip sm>=100 rules when --arch a100 is requested.
  let a100_opts = VetOptions { arch_override: Arch::parse("a100"), ..Default::default() };
  assert!(vet_ptx(bad, &a100_opts).unwrap().findings.is_empty());
}

#[test]
fn liveness_handles_predicated_writes_tcgen05_ld_and_calls() {
  let ptx = r#"
.version 9.1
.target debug, sm_100f
.address_size 64
.visible .entry liveness_edge(.param .u64 p)
.maxntid 128, 1, 1
.reqnctapercluster 2, 1, 1
{
  .reg .pred %p<2>;
  .reg .b32 %r<16>;
  .reg .b64 %rd<4>;
  .shared .b8 buf[128 * 64];
  mov.u32 %r0, 1;
  mov.u32 %r1, 2;
  @%p0 mov.u32 %r0, %r1;
  tcgen05.ld.sync.aligned.32x32b.x4.b32 {%r4, %r5, %r6, %r7}, [%r2];
  call (%r8), helper_fn, (%r0, %r4);
  st.global.b32 [%rd0], %r8;
  ret;
}
"#;
  let m = parse_ptx(ptx).unwrap();
  assert_eq!(m.arch.sm, 100);
  assert_eq!(m.arch.suffix, Some('f'));
  let k = &m.kernels[0];
  assert_eq!(k.shared_bytes, 8192);
  assert_eq!(k.directives.reqnctapercluster, Some([2, 1, 1]));
  // tcgen05.ld defs must not propagate live back to entry, and %r0 stays live across predicated mov.
  assert!(k.max_live_32bit_regs <= 10, "unexpectedly high live regs: {}", k.max_live_32bit_regs);
  assert!(k.max_live_32bit_regs >= 4, "tcgen05.ld dead lanes must still count at def: {}", k.max_live_32bit_regs);
}

#[test]
fn persistent_tma_loop_and_unrolled_cp_async_pass_cleanly() {
  // Persistent outer loop with depth-1 TMA prefetch + inner depth-2 pipelined K-loop + epilogue drain.
  let persistent = r#"
.version 9.3
.target sm_120a
.address_size 64
.visible .entry persist_tma(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<4>;
  .reg .b32 %r<16>;
  .reg .b64 %rd<8>;
  mov.u32 %r0, 0;
$L__outer:
  cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%r4], [%rd1, {%r5, %r6}], [%r7];
  mov.u32 %r1, 0;
$L__inner:
$L__wait:
  mbarrier.try_wait.parity.shared.b64 %p1, [%r7], %r8, %r9;
  @!%p1 bra $L__wait;
  cp.async.bulk.wait_group.read 1;
  cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%rd2, {%r5, %r6}], [%r4];
  cp.async.bulk.commit_group;
  cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%r4], [%rd1, {%r5, %r6}], [%r7];
  add.s32 %r1, %r1, 1;
  setp.lt.s32 %p2, %r1, 8;
  @%p2 bra $L__inner;
  cp.async.bulk.wait_group 0;
  add.s32 %r0, %r0, 1;
  setp.lt.s32 %p3, %r0, 4;
  @%p3 bra $L__outer;
  ret;
}
"#;
  let rep = vet_ptx(persistent, &VetOptions::default()).unwrap();
  assert!(rep.findings.is_empty(), "persistent TMA pipeline must pass cleanly: {:?}", rep.findings);

  // 4x unrolled cp.async loop (1 bar.sync per wait_group 1 stage) must NOT trip excessive-bar-sync.
  let unrolled = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry unrolled_cp(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<8>;
  .reg .b64 %rd<4>;
  mov.u32 %r0, 0;
$L__k:
  cp.async.cg.shared.global [%r1], [%rd1], 16;
  cp.async.commit_group;
  cp.async.wait_group 1;
  bar.sync 0;
  cp.async.cg.shared.global [%r1+16], [%rd1+16], 16;
  cp.async.commit_group;
  cp.async.wait_group 1;
  bar.sync 0;
  cp.async.cg.shared.global [%r1+32], [%rd1+32], 16;
  cp.async.commit_group;
  cp.async.wait_group 1;
  bar.sync 0;
  cp.async.cg.shared.global [%r1+48], [%rd1+48], 16;
  cp.async.commit_group;
  cp.async.wait_group 1;
  bar.sync 0;
  add.s32 %r0, %r0, 4;
  setp.lt.s32 %p0, %r0, 64;
  @%p0 bra $L__k;
  cp.async.wait_all;
  ret;
}
"#;
  let rep2 = vet_ptx(unrolled, &VetOptions::default()).unwrap();
  assert!(rep2.findings.is_empty(), "4x unrolled 1-bar cp.async loop must pass: {:?}", rep2.findings);
}

#[test]
fn catches_ssa_chained_fma_gemm_and_validates_schema_edge_cases() {
  let ssa_gemm = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry ssa_gemm(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<4>;
  .reg .f32 %f<20>;
  mov.u32 %r0, 0;
$L__k:
  fma.rn.f32 %f1, %f10, %f11, %f0;
  fma.rn.f32 %f2, %f10, %f12, %f1;
  fma.rn.f32 %f3, %f10, %f13, %f2;
  fma.rn.f32 %f4, %f10, %f14, %f3;
  fma.rn.f32 %f5, %f10, %f15, %f4;
  fma.rn.f32 %f6, %f10, %f16, %f5;
  fma.rn.f32 %f7, %f10, %f17, %f6;
  fma.rn.f32 %f8, %f10, %f18, %f7;
  add.s32 %r0, %r0, 1;
  setp.lt.s32 %p0, %r0, 32;
  @%p0 bra $L__k;
  ret;
}
"#;
  assert!(has_rule(ssa_gemm, "f32-fma-loop-missed-tc"));

  // Schema edge cases: unclosed array, empty id, inverted bounds, duplicate key, filterless rule, built-in collision.
  assert!(parse_rule_file("[[rule]]\nid = \"a\"\nopcode = [\"ld\", \"st\"\nwhy = \"w\"\n").is_err());
  assert!(parse_rule_file("[[rule]]\nid = \"\"\nopcode = \"ld\"\nwhy = \"w\"\n").is_err());
  assert!(parse_rule_file("[[rule]]\nid = \"a\"\nopcode = \"ld\"\nmin_sm = 100\nmax_sm = 80\nwhy = \"w\"\n").is_err());
  assert!(parse_rule_file("[[rule]]\nid = \"a\"\nopcode = \"ld\"\nopcode = \"st\"\nwhy = \"w\"\n").is_err());
  assert!(parse_rule_file("[[rule]]\nid = \"a\"\nwhy = \"w\"\n").is_err());

  let collide = parse_rule_file("[[rule]]\nid = \"accidental-fp64\"\nopcode = \"add\"\nwhy = \"w\"\n").unwrap();
  let mut opts = VetOptions::default();
  opts.apply_rule_file(collide);
  assert!(opts.validate_custom_rules().is_err());

  // Custom rule with operand_contains must NOT match opcode text, and MUST run under Profile::Memory.
  let loaded = parse_rule_file(
    "[[rule]]\nid = \"no-zero-imm\"\nopcode = \"ld\"\noperand_contains = \"global\"\nwhy = \"w\"\n\n\
     [[rule]]\nid = \"hit-rd0\"\nopcode = [\n  \"ld\",\n]\noperand_contains = \"%rd0\"\nwhy = \"w\"\n",
  )
  .unwrap();
  let mut mem_opts = VetOptions { profile: Profile::Memory, ..Default::default() };
  mem_opts.apply_rule_file(loaded);
  let ptx = ".version 8.5\n.target sm_90a\n.address_size 64\n.visible .entry k(.param .u64 p) .maxntid 128,1,1 {\n.reg .b32 %r<4>;\n.reg .b64 %rd<2>;\nld.global.v4.b32 {%r0,%r1,%r2,%r3}, [%rd0];\nret;\n}\n";
  let mem_ids = rule_ids(ptx, &mem_opts);
  assert!(!mem_ids.iter().any(|(id, _)| id == "no-zero-imm"));
  assert!(mem_ids.iter().any(|(id, _)| id == "hit-rd0"));

  // Reject empty array elements, min_count without instruction filters, and verify require_accelerated.
  assert!(parse_rule_file("[[rule]]\nid = \"a\"\nopcode = [\"ld\", , \"st\"]\nwhy = \"w\"\n").is_err());
  assert!(parse_rule_file("[[rule]]\nid = \"a\"\nmin_live_regs = 10\nmin_count = 2\nwhy = \"w\"\n").is_err());

  let acc_rule = parse_rule_file(
    "[[rule]]\nid = \"acc-only\"\ngen = [\"blackwell-dc\"]\nrequire_accelerated = true\nopcode = \"mma\"\nwhy = \"w\"\n",
  )
  .unwrap();
  let mma_only = ".version 9.1\n.target sm_100\n.address_size 64\n.visible .entry k(.param .u64 p) .maxntid 128,1,1 {\n.reg .b32 %r<16>;\nmma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%r0,%r1,%r2,%r3}, {%r4,%r5,%r6,%r7}, {%r8,%r9}, {%r0,%r1,%r2,%r3};\nret;\n}\n";
  let mut sm100_opts = VetOptions::default();
  sm100_opts.apply_rule_file(acc_rule.clone());
  assert!(!rule_ids(mma_only, &sm100_opts).iter().any(|(id, _)| id == "acc-only"));
  let mut sm100a_opts = VetOptions { arch_override: Arch::parse("sm_100a"), ..Default::default() };
  sm100a_opts.apply_rule_file(acc_rule);
  assert!(rule_ids(mma_only, &sm100a_opts).iter().any(|(id, _)| id == "acc-only"));

  // Case-insensitive Arch parsing + consumer Blackwell cluster capability check.
  assert_eq!(Arch::parse("SM_100F"), Some(Arch { sm: 100, suffix: Some('f') }));
  assert_eq!(Arch::parse("sm_87").unwrap().max_smem_bytes(), 164 * 1024);
  assert!(!Arch::parse("sm_120a").unwrap().has_cluster());
  assert!(Arch::parse("sm_100a").unwrap().has_cluster());
}

#[test]
fn reaching_defs_liveness_dim_exprs_div_full_ftz_and_tcgen05_bar_match() {
  // Single-def predicated SSA loads must not leak live to entry; [1024 / 4] and [1 << 10] fold cleanly.
  let ptx = r#"
.version 9.1
.target sm_100a
.address_size 64
.visible .entry pred_ssa(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<12>;
  .reg .f32 %f<4>;
  .reg .b64 %rd<4>;
  .shared .b8 a[1024 / 4], b[1 << 10];
  mov.u64 %rd1, generic(a)+16;
  @%p0 ld.global.v4.b32 {%r0, %r1, %r2, %r3}, [%rd1];
  st.global.v4.b32 [%rd2], {%r0, %r1, %r2, %r3};
  mov.u32 %r8, 0;
$L__k:
  div.full.ftz.f32 %f1, %f2, %f3;
  add.s32 %r8, %r8, 1;
  setp.lt.s32 %p1, %r8, 16;
  @%p1 bra $L__k;
  ret;
}
"#;
  let m = parse_ptx(ptx).unwrap();
  let k = &m.kernels[0];
  assert_eq!(k.shared_bytes, 256 + 1024);
  assert!(k.max_live_32bit_regs <= 10, "predicated single-def SSA leaked: {}", k.max_live_32bit_regs);
  let rep = vet_ptx(ptx, &VetOptions::default()).unwrap();
  assert!(rep.findings.is_empty(), "div.full.ftz.f32 should pass cleanly: {:?}", rep.findings);

  // tcgen05.commit on [%r10] with mbarrier.try_wait ONLY on [%r7] must trigger tcgen05-sync-hazard!
  let mismatch = r#"
.version 9.1
.target sm_100a
.address_size 64
.visible .entry bad_bar(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<16>;
  .reg .b64 %rd<4>;
  tcgen05.mma.cta_group::1.kind::f16 [%r2], %rd1, %rd2, %r3, %p1;
  tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r10];
$L__w:
  mbarrier.try_wait.parity.shared.b64 %p1, [%r7], %r8, %r9;
  @!%p1 bra $L__w;
  ret;
}
"#;
  assert!(has_rule(mismatch, "tcgen05-sync-hazard"));
}

#[test]
fn div_full_without_ftz_warns_and_relaxed_red_in_loop_scales_severity() {
  // div.full.f32 without .ftz is fast full-range div (Warn, not Reject).
  let div_full_no_ftz = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry div_full_warn(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<4>;
  .reg .f32 %f<4>;
  mov.u32 %r0, 0;
$L__k:
  div.full.f32 %f1, %f2, %f3;
  add.s32 %r0, %r0, 1;
  setp.lt.s32 %p0, %r0, 16;
  @%p0 bra $L__k;
  ret;
}
"#;
  let rep = vet_ptx(div_full_no_ftz, &VetOptions::default()).unwrap();
  assert_eq!(rep.findings.len(), 1);
  assert_eq!(rep.findings[0].rule_id, "unapprox-fp32-in-loop");
  assert_eq!(rep.findings[0].severity, Severity::Warn);

  // Relaxed red.global: 1 in loop -> Warn; 4 in loop -> Reject; outside loop -> Pass.
  let red_one = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry red_one(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<4>;
  .reg .f32 %f<2>;
  .reg .b64 %rd<2>;
  mov.u32 %r0, 0;
$L__k:
  red.global.relaxed.gpu.add.f32 [%rd0], %f0;
  add.s32 %r0, %r0, 1;
  setp.lt.s32 %p0, %r0, 16;
  @%p0 bra $L__k;
  ret;
}
"#;
  let rep_one = vet_ptx(red_one, &VetOptions::default()).unwrap();
  assert!(rep_one
    .findings
    .iter()
    .any(|f| f.rule_id == "serializing-atomics-in-loop" && f.severity == Severity::Warn));

  let red_tile = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry red_tile(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<4>;
  .reg .f32 %f<4>;
  .reg .b64 %rd<4>;
  mov.u32 %r0, 0;
$L__k:
  red.global.relaxed.gpu.add.f32 [%rd0], %f0;
  red.global.relaxed.gpu.add.f32 [%rd1], %f1;
  red.global.relaxed.gpu.add.f32 [%rd2], %f2;
  red.global.relaxed.gpu.add.f32 [%rd3], %f3;
  add.s32 %r0, %r0, 1;
  setp.lt.s32 %p0, %r0, 16;
  @%p0 bra $L__k;
  ret;
}
"#;
  let rep_tile = vet_ptx(red_tile, &VetOptions::default()).unwrap();
  assert!(rep_tile
    .findings
    .iter()
    .any(|f| f.rule_id == "serializing-atomics-in-loop" && f.severity == Severity::Reject));

  let red_epi = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry red_epi(.param .u64 p) .maxntid 128, 1, 1 {
  .reg .f32 %f<2>;
  .reg .b64 %rd<2>;
  red.global.relaxed.gpu.add.f32 [%rd0], %f0;
  ret;
}
"#;
  let rep_epi = vet_ptx(red_epi, &VetOptions::default()).unwrap();
  assert!(rep_epi.findings.is_empty(), "epilogue red.global.relaxed should pass: {:?}", rep_epi.findings);
}

#[test]
fn frontend_dot_directives_func_params_const_exprs_and_irreducible_loops() {
  // Dot-joined directives (.reg.b32, .local.align 16 .b8, .shared.v4.b32), C/PTX const expr precedence,
  // non-% func reg params, label colliding with register name, bar.red dst, and irreducible loop SCC.
  let ptx = r#"
.version 9.1
.target sm_100a
.address_size 64
.func (.reg.b32 r_out) helper(.reg.b32 r_in, .reg.b64 p_in) {
  .reg.b32 loop;
  .reg.v4.f32 %v;
  .local.align 16 .b8 spill[128];
  .shared.b8 sbuf[(1 << (4 + 2)) + (1024 >> 2)];
  mov.f32 %v.x, 0f00000000;
  mov.f32 %v.y, 0f00000000;
  mov.f32 %v.z, 0f00000000;
  mov.f32 %v.w, 0f00000000;
  mov.u32 loop, 0+1;
  mov.b32 r_out, ~0;
  bar.red.popc.u32 r_out, 0, %p0;
  @%p0 bra $L__mid;
loop:
  div.s32 r_out, r_out, r_in;
$L__mid:
  add.s32 loop, loop, 1;
  setp.lt.s32 %p0, loop, 0100;
  @%p0 bra loop;
  ret;
}
"#;
  let m = parse_ptx(ptx).unwrap();
  let k = &m.kernels[0];
  assert_eq!(k.local_decls.len(), 1);
  assert_eq!(k.local_decls[0].bytes, 128);
  assert_eq!(k.shared_bytes, 64 + 256);
  // Irreducible mid-entry loop (entry -> $L__mid, $L__mid -> loop -> $L__mid) must have loop_depth >= 1!
  assert!(!k.loops.is_empty(), "irreducible loop should be detected by Tarjan SCC");
  let div_inst = k.instructions.iter().find(|i| i.opcode == "div").unwrap();
  assert!(div_inst.loop_depth >= 1, "div inside irreducible loop must have loop_depth >= 1");
  let mov_const = k.instructions.iter().find(|i| i.raw_opcode == "mov.u32").unwrap();
  assert_eq!(mov_const.operands[1].as_i64(), Some(1));
  let setp = k.instructions.iter().find(|i| i.opcode == "setp").unwrap();
  assert_eq!(setp.operands[2].as_i64(), Some(64), "0100 octal must parse as 64");

  let opts = VetOptions { check_device_funcs: true, ..VetOptions::default() };
  let rep = vet_ptx(ptx, &opts).unwrap();
  assert!(rep.findings.iter().any(|f| f.rule_id == "local-mem-spill"));
  assert!(rep.findings.iter().any(|f| f.rule_id == "int-divrem-in-loop"));
}

#[test]
fn audit_rules_1d_rmsnorm_tcgen05_st_wgmma_cfg_and_tma_prologue_loop() {
  // 1. Optimal 1D bf16x2 RMSNorm (intensity = 1 FMA/elem) must NOT trigger f32-fma-loop-missed-tc.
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

  // 2. tcgen05.wait::st must NOT satisfy tcgen05.ld (requires exact wait::ld), and tcgen05.st without wait::st fails.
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

  // 3. FlashAttention pre-loop awaited Q load must NOT hide an unpipelined KV loop,
  //    while a depth-1 prologue prefetch loop MUST satisfy unpipelined-tma-loop.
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

  // 4. .minnctapersm overflow and invalid setmaxnreg.inc > 255 caught by register-pressure-cliff.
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

  // 5. TOML custom rule validation catches empty arrays, dotted opcode, empty operand_contains, quoted ints, unknown escapes.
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

  // 6. Named constant CTA `bar.sync 1, 128` is caught, while dynamic warpgroup `bar.sync %r_wg, 128` is not.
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
  // 1. setmaxnreg.inc 256 is valid in PTX ISA (multiple of 8 in 24..=256), while 264 or 16 is rejected.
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

  // 2. Blackwell tcgen05.mma followed by elect.sync-branched tcgen05.commit on 64-bit [%rd]
  //    and mbarrier.try_wait on 32-bit [%r] must pass cleanly.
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

  // 3. Back-to-back bar.sync 0 at depth 0 (prologue) warns instead of hard-rejecting.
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

  // 4. Final epilogue tcgen05.ld without wait::ld is valid when kernel uses wait::ld before release fences,
  //    whereas an unawaited tcgen05.ld flowing directly into tcgen05.fence::before_thread_sync is rejected.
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
  // 1. Bare tcgen05.ld -> tcgen05.wait::st (no tcgen05.st) -> fence::before_thread_sync must still reject,
  //    whereas read-modify-write tcgen05.ld -> tcgen05.st -> tcgen05.wait::st -> fence::before_thread_sync passes.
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

  // 2. 1D BF16 RMSNorm (ld.global.v4.b32 -> cvt.f32.bf16 -> 8x fma.rn.f32 = 1 FMA/elem) must pass cleanly.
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

  // 3. Unpipelined TMA barrier redef and mov-alias work across the `$L__wait:` spin-loop block boundary.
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

  // 4. Invalid setmaxnreg.dec (16 < 24) is rejected.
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

  // 5. Escalating rules report the Reject-causing instruction line, not an earlier Warn-only prologue/outer op.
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

  // 6. Assertion `trap` branch inside a WGMMA kernel does not cause false undrained-exit wgmma-sync-hazard.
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
  // 1. NarrowSmemStoreRule outer-loop Warn must NOT shadow inner-loop Reject.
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

  // 2. ExcessiveBarSyncRule 2-bar loop Warn must NOT shadow later >=3-bar loop Reject.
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

  // 3. Pure RMW TMEM kernel (`tcgen05.ld -> tcgen05.st -> tcgen05.wait::st -> fence::before_thread_sync`)
  //    with no unrelated `wait::ld` must pass cleanly.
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

  // 4. Scalar fma.rn.f16 1D loop (8x f16 from 1x 128-bit load) must not false-reject as missed TC.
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

  // 5. Parenthesized constant operands `(0)` / `(16)` parse as Int, not ParamList.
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

  // 6. TMA mov-alias kills overwritten alias and catches aliased wait even if original reg was incremented.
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

  // 7. 2-hop elect.sync merge block (`B_tma -> B_merge -> B_wait`) tracks both mov aliases and redefs,
  //    and overwriting `[%r7]` via `mov %r7, %r8` (from non-aliased reg) counts as a redefinition.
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
  // 1. Sub-byte FP4 dequantizing mma.sync loop with ldmatrix for A and vectorized ld.shared.v2.b8 / b32
  //    for packed B weights must pass cleanly.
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

  // 2. Same FP4 dequant loop using scalar 1-byte ld.shared.b8 must still hard-reject.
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

  // 3. High-ratio scalar ld.shared.b16 (>2x mma count and >=16) in a dequant loop emits Warn.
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

  // 4. Non-dequantizing mma.sync loop with >=6 scalar ld.shared.b32 still hard-rejects.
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

  // 5. Int4/q4_0 dequant via ld.shared.v2.b8 + cvt.rn.f16.u16 passes cleanly.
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

  // 6. Post-quant code-rigor R1 regressions:
  //    (a) Swizzled xor.b32 + add.f16x2 in a non-quantized mma loop must NOT mask scalar ld.shared.b32.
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

  //    (b) Output-quantizing cvt.rn.satfinite.e4m3x2.f32 must NOT mask scalar ld.shared.b32.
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

  //    (c) ManualGmemToSmemRule exempted outer-loop scalar broadcast must not leak into prologue count/line.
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
