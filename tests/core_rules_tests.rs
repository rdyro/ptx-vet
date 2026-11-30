use ptx_vet::ir::{Arch, GpuGen};
use ptx_vet::parser::parse_ptx;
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
  assert!(rubin_ids.iter().any(|(id, sev)| id == "legacy-mma-on-blackwell-dc" && *sev == Severity::Warn));
  assert!(!rubin_ids.iter().any(|(id, _)| id == "legacy-mma-on-hopper-plus"));

  // Default profile warns on Blackwell DC / Rubin accelerated targets (sm_100a, b200, rubin),
  // but NOT on Blackwell Consumer (sm_120a/rtx50) or non-accelerated sm_100 or Scientific profile.
  for target in ["sm_100a", "b200", "rubin"] {
    let opts = VetOptions { arch_override: Arch::parse(target), ..Default::default() };
    let ids = rule_ids(mma_ptx, &opts);
    assert!(
      ids.iter().any(|(id, sev)| id == "legacy-mma-on-blackwell-dc" && *sev == Severity::Warn),
      "expected legacy-mma-on-blackwell-dc WARN on {target}: {ids:?}"
    );
  }
  for target in ["sm_120a", "rtx50", "sm_100"] {
    let opts = VetOptions { arch_override: Arch::parse(target), ..Default::default() };
    let ids = rule_ids(mma_ptx, &opts);
    assert!(
      !ids.iter().any(|(id, _)| id == "legacy-mma-on-blackwell-dc"),
      "unexpected legacy-mma-on-blackwell-dc on {target}: {ids:?}"
    );
  }
  let sci_b200 = VetOptions { profile: Profile::Scientific, arch_override: Arch::parse("sm_100a"), ..Default::default() };
  assert!(!rule_ids(mma_ptx, &sci_b200).iter().any(|(id, _)| id == "legacy-mma-on-blackwell-dc"));

  // FP64 DMMA and kernels already using tcgen05/tcgen06 must not trigger legacy-mma-on-blackwell-dc.
  let fp64_mma_b200 = r#"
.version 8.8
.target sm_100a
.address_size 64
.visible .entry dmma_b200(.param .u64 p) .reqntid 128, 1, 1 {
  .reg .f64 %fd<8>;
  mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%fd0, %fd1}, {%fd2}, {%fd3}, {%fd0, %fd1};
  ret;
}
"#;
  let b200_default = VetOptions { arch_override: Arch::parse("sm_100a"), ..Default::default() };
  assert!(!rule_ids(fp64_mma_b200, &b200_default).iter().any(|(id, _)| id == "legacy-mma-on-blackwell-dc"));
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
fn tma_tcgen_single_thread_issue_and_expect_tx() {
  // 1. Clean Hopper TMA with elect.sync + mbarrier.arrive.expect_tx -> PASS.
  let clean_tma = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry ok_tma(.param .u64 p_desc) .reqntid 128, 1, 1 {
  .shared .align 128 .b8 buf[4096];
  .shared .align 8 .b64 mbar;
  .reg .pred %p<2>;
  .reg .b32 %r<6>;
  .reg .b64 %rd<2>;
  ld.param.u64 %rd0, [p_desc];
  mov.u32 %r0, buf;
  mov.u32 %r1, mbar;
  mov.u32 %r2, 0;
  elect.sync _|%p0, 0xffffffff;
  @%p0 mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r1], 4096;
  @%p0 cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%r0], [%rd0, {%r2, %r2}], [%r1];
  ret;
}
"#;
  assert!(!has_rule(clean_tma, "tma-tcgen-single-thread-issue"));

  // 2. Missing mbarrier.arrive.expect_tx on TMA load -> REJECT.
  let missing_expect_tx = clean_tma.replace("  @%p0 mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r1], 4096;\n", "");
  assert!(has_rule(&missing_expect_tx, "tma-tcgen-single-thread-issue"));

  // 3. Warp-uniform producer warpgroup (`tid.x < 128`) without `elect.sync` -> REJECT.
  let wg_only_tma = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry wg_unguarded_tma(.param .u64 p_desc) .reqntid 256, 1, 1 {
  .shared .align 128 .b8 buf[4096];
  .shared .align 8 .b64 mbar;
  .reg .pred %p<2>;
  .reg .b32 %r<6>;
  .reg .b64 %rd<2>;
  ld.param.u64 %rd0, [p_desc];
  mov.u32 %r0, buf;
  mov.u32 %r1, mbar;
  mov.u32 %r2, %tid.x;
  setp.lt.u32 %p0, %r2, 128;
  @!%p0 bra L_consumer;
  mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r1], 4096;
  cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%r0], [%rd0, {%r2, %r2}], [%r1];
L_consumer:
  ret;
}
"#;
  assert!(has_rule(wg_only_tma, "tma-tcgen-single-thread-issue"));

  // 4. Blackwell/Rubin tcgen05/tcgen06 inside `@!%p0 bra L_skip` elect.sync block -> PASS; after L_skip -> REJECT.
  let clean_tcgen = r#"
.version 9.3
.target sm_130a
.address_size 64
.visible .entry ok_tcgen06(.param .u64 p_a, .param .u64 p_b) .reqntid 128, 1, 1 {
  .shared .align 8 .b64 mbar;
  .reg .pred %p<3>;
  .reg .b32 %r<6>;
  .reg .b64 %rd<3>;
  ld.param.u64 %rd0, [p_a];
  ld.param.u64 %rd1, [p_b];
  mov.u32 %r0, 0;
  mov.u32 %r1, mbar;
  mov.u32 %r2, 0;
  setp.eq.u32 %p1, %r0, 0;
  elect.sync _|%p0, 0xffffffff;
  @!%p0 bra L_skip;
  tcgen06.mma.cta_group::1.kind::f16 [%r0], %rd0, %rd1, %r2, %p1;
  tcgen06.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r1];
L_skip:
L_w:
  mbarrier.try_wait.parity.shared.b64 %p2, [%r1], %r0, %r2;
  @!%p2 bra L_w;
  ret;
}
"#;
  assert!(!has_rule(clean_tcgen, "tma-tcgen-single-thread-issue"));

  let unguarded_after_skip = clean_tcgen.replace(
    "L_skip:",
    "L_skip:\n  tcgen06.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r1];",
  );
  assert!(has_rule(&unguarded_after_skip, "tma-tcgen-single-thread-issue"));

  // 5. Single-thread CTA (`.reqntid 1, 1, 1`) is already single-thread -> PASS.
  let single_thread = clean_tcgen
    .replace(".reqntid 128, 1, 1", ".reqntid 1, 1, 1")
    .replace("  elect.sync _|%p0, 0xffffffff;\n  @!%p0 bra L_skip;\n", "");
  assert!(!has_rule(&single_thread, "tma-tcgen-single-thread-issue"));

  // 6. Cooperative `mbarrier.arrive.expect_tx` using `selp` (`leader ? 4096 : 0`) or literal `0` -> PASS.
  let coop_expect_tx = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry ok_coop_tx(.param .u64 p_desc) .reqntid 128, 1, 1 {
  .shared .align 128 .b8 buf[4096];
  .shared .align 8 .b64 mbar;
  .reg .pred %p<2>;
  .reg .b32 %r<6>;
  .reg .b64 %rd<2>;
  ld.param.u64 %rd0, [p_desc];
  mov.u32 %r0, buf;
  mov.u32 %r1, mbar;
  mov.u32 %r2, 0;
  elect.sync _|%p0, 0xffffffff;
  selp.b32 %r3, 4096, 0, %p0;
  mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r1], %r3;
  mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r1], 0;
  @%p0 cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%r0], [%rd0, {%r2, %r2}], [%r1];
  ret;
}
"#;
  assert!(!has_rule(coop_expect_tx, "tma-tcgen-single-thread-issue"));

  // 7. R2 regressions: per-thread DSMEM `st.async` + uniform `mbarrier.arrive.expect_tx` -> PASS;
  //    predicated early-return `elect.sync _|%p0, -1; @!%p0 ret;` guards TMA -> PASS (and catches bar.sync!).
  let st_async_dsmem = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry ok_st_async(.param .u64 p_in) .reqntid 128, 1, 1 {
  .shared .align 16 .b8 buf[2048];
  .shared .align 8 .b64 mbar;
  .reg .b32 %r<8>;
  .reg .b64 %rd<2>;
  ld.param.u64 %rd0, [p_in];
  mov.u32 %r0, buf;
  mov.u32 %r1, mbar;
  ld.global.v4.b32 {%r4,%r5,%r6,%r7}, [%rd0];
  mbarrier.arrive.expect_tx.release.cluster.shared::cluster.b64 _, [%r1], 16;
  st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%r0], {%r4,%r5,%r6,%r7}, [%r1];
  ret;
}
"#;
  assert!(!has_rule(st_async_dsmem, "tma-tcgen-single-thread-issue"));

  let pred_ret_guard = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry ok_pred_ret(.param .u64 p_desc) .reqntid 128, 1, 1 {
  .shared .align 128 .b8 buf[4096];
  .shared .align 8 .b64 mbar;
  .reg .pred %p<2>;
  .reg .b32 %r<6>;
  .reg .b64 %rd<2>;
  ld.param.u64 %rd0, [p_desc];
  mov.u32 %r0, buf;
  mov.u32 %r1, mbar;
  mov.u32 %r2, 0;
  elect.sync _|%p0, 0xffffffff;
  @!%p0 ret;
  mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r1], 4096;
  cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%r0], [%rd0, {%r2, %r2}], [%r1];
  ret;
}
"#;
  assert!(!has_rule(pred_ret_guard, "tma-tcgen-single-thread-issue"));
  let pred_ret_bar = pred_ret_guard.replace(
    "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r1], 4096;",
    "bar.sync 0;",
  );
  assert!(has_rule(&pred_ret_bar, "divergent-sync-hazard"));
}

#[test]
fn wgmma_and_tcgen_async_register_live_range_hazards() {
  // 1. Reading wgmma accumulator before wgmma.wait_group drains it -> REJECT.
  let wgmma_early_read = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry bad_wgmma_read(.param .u64 p_out) .reqntid 128, 1, 1 {
  .reg .f32 %f<8>;
  .reg .b64 %rd<4>;
  ld.param.u64 %rd0, [p_out];
  wgmma.fence.sync.aligned;
  wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%f0, %f1, %f2, %f3}, %rd1, %rd2, 1, 1, 1, 0, 0;
  wgmma.commit_group.sync.aligned;
  wgmma.wait_group.sync.aligned 1;
  add.f32 %f4, %f0, %f1;
  wgmma.wait_group.sync.aligned 0;
  st.global.f32 [%rd0], %f4;
  ret;
}
"#;
  assert!(has_rule(wgmma_early_read, "wgmma-sync-hazard"));

  // 2. Double-buffered 2-group wgmma: `wait_group 1` drains group A while group B stays in-flight -> PASS.
  let wgmma_2buf_ok = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry ok_wgmma_2buf(.param .u64 p_out) .reqntid 128, 1, 1 {
  .reg .f32 %f<12>;
  .reg .b64 %rd<4>;
  ld.param.u64 %rd0, [p_out];
  wgmma.fence.sync.aligned;
  wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%f0, %f1, %f2, %f3}, %rd1, %rd2, 1, 1, 1, 0, 0;
  wgmma.commit_group.sync.aligned;
  wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%f4, %f5, %f6, %f7}, %rd1, %rd2, 1, 1, 1, 0, 0;
  wgmma.commit_group.sync.aligned;
  wgmma.wait_group.sync.aligned 1;
  st.global.v4.f32 [%rd0], {%f0, %f1, %f2, %f3};
  wgmma.wait_group.sync.aligned 0;
  st.global.v4.f32 [%rd0+16], {%f4, %f5, %f6, %f7};
  ret;
}
"#;
  assert!(!has_rule(wgmma_2buf_ok, "wgmma-sync-hazard"));

  // 3. Overwriting RS-mode wgmma operand-A register before wait_group -> REJECT.
  let wgmma_rs_clobber = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry bad_wgmma_rs(.param .u64 p_out) .reqntid 128, 1, 1 {
  .reg .b32 %a<4>;
  .reg .f32 %f<4>;
  .reg .b64 %rd<3>;
  ld.param.u64 %rd0, [p_out];
  wgmma.fence.sync.aligned;
  wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%f0, %f1, %f2, %f3}, {%a0, %a1, %a2, %a3}, %rd1, 1, 1, 1, 0;
  wgmma.commit_group.sync.aligned;
  mov.b32 %a0, 0;
  wgmma.wait_group.sync.aligned 0;
  st.global.v4.f32 [%rd0], {%f0, %f1, %f2, %f3};
  ret;
}
"#;
  assert!(has_rule(wgmma_rs_clobber, "wgmma-sync-hazard"));

  // 4. Reading tcgen05.ld / tcgen06.ld destination BEFORE wait::ld -> REJECT (even with wait::ld later).
  let tcgen_early_ld_read = r#"
.version 9.3
.target sm_130a
.address_size 64
.visible .entry bad_tcgen_ld_use(.param .u64 p_out) .reqntid 128, 1, 1 {
  .reg .b32 %r<8>;
  .reg .b64 %rd<2>;
  ld.param.u64 %rd0, [p_out];
  mov.u32 %r0, 0;
  tcgen06.ld.sync.aligned.32x32b.x4.b32 {%r4, %r5, %r6, %r7}, [%r0];
  st.global.v4.b32 [%rd0], {%r4, %r5, %r6, %r7};
  tcgen06.wait::ld.sync.aligned;
  ret;
}
"#;
  assert!(has_rule(tcgen_early_ld_read, "tcgen05-sync-hazard"));

  // 5. Overwriting tcgen05.st source register BEFORE wait::st -> REJECT; bumping `[taddr]` -> PASS.
  let tcgen_st_clobber = r#"
.version 9.1
.target sm_100a
.address_size 64
.visible .entry bad_tcgen_st_clobber(.param .u64 p) .reqntid 128, 1, 1 {
  .reg .b32 %r<8>;
  mov.u32 %r0, 0;
  tcgen05.st.sync.aligned.32x32b.x4.b32 [%r0], {%r4, %r5, %r6, %r7};
  mov.b32 %r4, 0;
  tcgen05.wait::st.sync.aligned;
  ret;
}
"#;
  assert!(has_rule(tcgen_st_clobber, "tcgen05-sync-hazard"));
  let tcgen_st_bump_addr = tcgen_st_clobber.replace("mov.b32 %r4, 0;", "add.u32 %r0, %r0, 4;");
  assert!(!has_rule(&tcgen_st_bump_addr, "tcgen05-sync-hazard"));

  // 6. R1 regressions: `wait_group 2` does not drain 2-group wgmma; cross-wgmma acc->RS-A race rejects;
  //    `tcgen05.st` followed by clobbering `tcgen05.ld` rejects.
  let wgmma_wg2_early = wgmma_2buf_ok.replace("wgmma.wait_group.sync.aligned 1;", "wgmma.wait_group.sync.aligned 2;");
  assert!(has_rule(&wgmma_wg2_early, "wgmma-sync-hazard"));

  let wgmma_cross_acc_rsa = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry bad_wgmma_cross(.param .u64 p_out) .reqntid 128, 1, 1 {
  .reg .f32 %f<8>;
  .reg .b64 %rd<4>;
  ld.param.u64 %rd0, [p_out];
  wgmma.fence.sync.aligned;
  wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%f0, %f1, %f2, %f3}, %rd1, %rd2, 1, 1, 1, 0, 0;
  wgmma.commit_group.sync.aligned;
  wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%f4, %f5, %f6, %f7}, {%f0, %f1, %f2, %f3}, %rd2, 1, 1, 1, 0;
  wgmma.commit_group.sync.aligned;
  wgmma.wait_group.sync.aligned 0;
  st.global.v4.f32 [%rd0], {%f4, %f5, %f6, %f7};
  ret;
}
"#;
  assert!(has_rule(wgmma_cross_acc_rsa, "wgmma-sync-hazard"));

  let tcgen_st_then_ld = r#"
.version 9.1
.target sm_100a
.address_size 64
.visible .entry bad_st_ld_clobber(.param .u64 p) .reqntid 128, 1, 1 {
  .reg .b32 %r<8>;
  mov.u32 %r0, 0;
  tcgen05.st.sync.aligned.32x32b.x4.b32 [%r0], {%r4, %r5, %r6, %r7};
  tcgen05.ld.sync.aligned.32x32b.x4.b32 {%r4, %r5, %r6, %r7}, [%r1];
  tcgen05.wait::st.sync.aligned;
  ret;
}
"#;
  assert!(has_rule(tcgen_st_then_ld, "tcgen05-sync-hazard"));
}

#[test]
fn tmem_and_reg_pool_lifecycle_checks() {
  // 1. Clean TMEM alloc + dealloc -> PASS.
  let clean_tmem = r#"
.version 9.1
.target sm_100a
.address_size 64
.visible .entry ok_tmem(.param .u64 p) .reqntid 128, 1, 1 {
  .shared .align 4 .b32 tmem_addr;
  .reg .b32 %r<4>;
  ld.param.u64 %rd0, [p];
  .reg .b64 %rd<1>;
  mov.u32 %r0, tmem_addr;
  tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r0], 128;
  ld.shared.u32 %r1, [%r0];
  tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r1, 128;
  ret;
}
"#;
  assert!(!has_rule(clean_tmem, "tmem-and-reg-pool-lifecycle"));

  // 2. Non-power-of-2 column count (96) -> REJECT; mismatched dealloc (64 vs 128) -> REJECT.
  assert!(has_rule(&clean_tmem.replace(", 128;", ", 96;"), "tmem-and-reg-pool-lifecycle"));
  assert!(has_rule(
    &clean_tmem.replace("dealloc.cta_group::1.sync.aligned.b32 %r1, 128;", "dealloc.cta_group::1.sync.aligned.b32 %r1, 64;"),
    "tmem-and-reg-pool-lifecycle"
  ));

  // 3. Missing dealloc on early-return path -> REJECT.
  let leaked_tmem = r#"
.version 9.1
.target sm_100a
.address_size 64
.visible .entry leak_tmem(.param .u32 flag) .reqntid 128, 1, 1 {
  .shared .align 4 .b32 tmem_addr;
  .reg .pred %p<2>;
  .reg .b32 %r<4>;
  ld.param.u32 %r2, [flag];
  mov.u32 %r0, tmem_addr;
  tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r0], 128;
  setp.eq.u32 %p0, %r2, 0;
  @%p0 bra L_early;
  ld.shared.u32 %r1, [%r0];
  tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r1, 128;
L_early:
  ret;
}
"#;
  assert!(has_rule(leaked_tmem, "tmem-and-reg-pool-lifecycle"));

  // 4. setmaxnreg CTA register pool & warpgroup checks.
  let ok_setreg_3wg = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry ok_ws(.param .u64 p) .reqntid 384, 1, 1 {
  .reg .pred %p<2>;
  .reg .b32 %r<2>;
  mov.u32 %r0, %tid.x;
  setp.lt.u32 %p0, %r0, 128;
  @%p0 bra L_prod;
  setmaxnreg.inc.sync.aligned.u32 240;
  bra L_done;
L_prod:
  setmaxnreg.dec.sync.aligned.u32 40;
L_done:
  ret;
}
"#;
  assert!(!has_rule(ok_setreg_3wg, "tmem-and-reg-pool-lifecycle"));

  // 128*240 + 256*160 = 71,680 > 65,536 -> REJECT deadlock.
  assert!(has_rule(&ok_setreg_3wg.replace("dec.sync.aligned.u32 40;", "dec.sync.aligned.u32 160;"), "tmem-and-reg-pool-lifecycle"));
  // No dec donor at all on 384 threads with inc 240 (92,160 > 65,536) -> REJECT.
  assert!(has_rule(&ok_setreg_3wg.replace("  setmaxnreg.dec.sync.aligned.u32 40;\n", ""), "tmem-and-reg-pool-lifecycle"));
  // Non-multiple-of-128 threads (64) with setmaxnreg -> REJECT.
  assert!(has_rule(&ok_setreg_3wg.replace(".reqntid 384, 1, 1", ".reqntid 64, 1, 1"), "tmem-and-reg-pool-lifecycle"));

  // 5. R1 soundness regressions: multi-warp `if (warp == 0)` TMEM alloc/dealloc -> PASS;
  //    `.maxntid 512` (upper bound, not exact) -> PASS; `inc 168 / dec 176` on 384 threads -> PASS.
  let multiwarp_tmem = r#"
.version 9.1
.target sm_100a
.address_size 64
.visible .entry ok_mw_tmem(.param .u64 p) .reqntid 256, 1, 1 {
  .shared .align 4 .b32 tmem_addr;
  .reg .pred %p<2>;
  .reg .b32 %r<4>;
  mov.u32 %r2, %tid.x;
  shr.u32 %r2, %r2, 5;
  setp.eq.u32 %p0, %r2, 0;
  mov.u32 %r0, tmem_addr;
  @!%p0 bra L_after_alloc;
  tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r0], 128;
L_after_alloc:
  bar.sync 0;
  @!%p0 bra L_exit;
  ld.shared.u32 %r1, [%r0];
  tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r1, 128;
L_exit:
  ret;
}
"#;
  assert!(!has_rule(multiwarp_tmem, "tmem-and-reg-pool-lifecycle"));
  assert!(!has_rule(
    &ok_setreg_3wg
      .replace(".reqntid 384, 1, 1", ".maxntid 512, 1, 1")
      .replace("dec.sync.aligned.u32 40;", "dec.sync.aligned.u32 104;"),
    "tmem-and-reg-pool-lifecycle"
  ));
  assert!(!has_rule(
    &ok_setreg_3wg
      .replace("inc.sync.aligned.u32 240;", "inc.sync.aligned.u32 168;")
      .replace("dec.sync.aligned.u32 40;", "dec.sync.aligned.u32 176;"),
    "tmem-and-reg-pool-lifecycle"
  ));
}
