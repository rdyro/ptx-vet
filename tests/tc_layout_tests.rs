use std::process::Command;

use ptx_vet::parser::parse_ptx;
use ptx_vet::rules::Severity;
use ptx_vet::tc_layout::analyze_tc_fragments;
use ptx_vet::{vet_ptx, VetOptions};

fn bin() -> &'static str {
  env!("CARGO_BIN_EXE_ptx-vet")
}

#[test]
fn tc_layout_verifies_clean_ldmatrix_mma_stmatrix_pipeline_and_cli() {
  let clean = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry tc_clean(.param .u64 p_out)
.reqntid 32, 1, 1
{
  .shared .align 128 .b8 smem[4096];
  .reg .u32 %r<16>;
  .reg .u64 %rd<2>;
  .reg .b32 %a<4>, %b<2>, %p<2>;
  .reg .f32 %c<4>;
  ld.param.u64 %rd0, [p_out];
  mov.u32 %r0, %laneid;
  mov.u32 %r1, smem;
  // 16x16 A tile: lanes 0..15 -> rows 0..15 col 0; lanes 16..31 -> rows 0..15 col 8 (+16B)
  and.b32 %r2, %r0, 15;
  shr.u32 %r3, %r0, 4;
  shl.b32 %r4, %r2, 5;
  shl.b32 %r5, %r3, 4;
  add.u32 %r6, %r1, %r4;
  add.u32 %r6, %r6, %r5;
  // 8x16 B tile: lanes 0..7 -> rows 0..7 col 0; lanes 8..15 -> rows 0..7 col 8 (+16B)
  and.b32 %r7, %r0, 7;
  shr.u32 %r8, %r0, 3;
  and.b32 %r8, %r8, 1;
  shl.b32 %r9, %r7, 5;
  shl.b32 %r10, %r8, 4;
  add.u32 %r11, %r1, 1024;
  add.u32 %r11, %r11, %r9;
  add.u32 %r11, %r11, %r10;

  mov.f32 %c0, 0f00000000; mov.f32 %c1, 0f00000000; mov.f32 %c2, 0f00000000; mov.f32 %c3, 0f00000000;
  ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%a0,%a1,%a2,%a3}, [%r6];
  ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%b0,%b1}, [%r11];
  mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%c0,%c1,%c2,%c3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%c0,%c1,%c2,%c3};
  cvt.rn.bf16x2.f32 %p0, %c1, %c0;
  cvt.rn.bf16x2.f32 %p1, %c3, %c2;
  stmatrix.sync.aligned.m8n8.x2.shared.b16 [%r11+1024], {%p0,%p1};
  ret;
}
"#;
  let m = parse_ptx(clean).unwrap();
  let rep = analyze_tc_fragments(&m.kernels[0], 0);
  assert_eq!(rep.ldmatrix_ops.len(), 2);
  assert_eq!(rep.mma_ops.len(), 1);
  assert_eq!(rep.stmatrix_ops.len(), 1);
  assert!(rep.stmatrix_ops[0].from_mma_acc);
  assert!(rep.issues.is_empty(), "clean TC pipeline had unexpected issues: {:?}", rep.issues);
  assert_eq!(rep.mma_ops[0].shape, "m16n8k16");
  assert!(rep.mma_ops[0].a_origin.contains("ldmatrix.x4 (normal"));
  assert!(rep.mma_ops[0].b_origin.contains("ldmatrix.x2 (normal"));

  let vet = vet_ptx(clean, &VetOptions::default()).unwrap();
  assert!(!vet.findings.iter().any(|f| f.rule_id == "tc-fragment-mismatch"));

  let mut child = Command::new(bin())
    .args(["--tc-report", "--json", "-"])
    .stdin(std::process::Stdio::piped())
    .stdout(std::process::Stdio::piped())
    .spawn()
    .unwrap();
  use std::io::Write;
  child.stdin.take().unwrap().write_all(clean.as_bytes()).unwrap();
  let out = child.wait_with_output().unwrap();
  assert!(out.status.success());
  let stdout = String::from_utf8_lossy(&out.stdout);
  assert!(stdout.contains("\"mma_count\":1"));
  assert!(stdout.contains("\"from_mma_acc\":true"));
}

#[test]
fn tc_fragment_mismatch_catches_dup_reg_mixed_trans_misaligned_and_dup_tile() {
  // 1. Duplicate register in MMA B tuple (`{%b0, %b0}`) -> Reject!
  let dup_reg = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry tc_dup(.param .u64 p)
.reqntid 32, 1, 1
{
  .reg .b32 %a<4>, %b<2>;
  .reg .f32 %c<4>;
  mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%c0,%c1,%c2,%c3}, {%a0,%a1,%a2,%a3}, {%b0,%b0}, {%c0,%c1,%c2,%c3};
  ret;
}
"#;
  let rep1 = vet_ptx(dup_reg, &VetOptions::default()).unwrap();
  assert!(rep1.findings.iter().any(|f| f.rule_id == "tc-fragment-mismatch" && f.severity == Severity::Reject));

  // 2. Mixed `.trans` and non-`.trans` registers in MMA B operand -> Reject!
  let mixed_trans = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry tc_mixed(.param .u64 p)
.reqntid 32, 1, 1
{
  .shared .align 128 .b8 smem[1024];
  .reg .u32 %r<4>;
  .reg .b32 %a<4>, %b<2>;
  .reg .f32 %c<4>;
  mov.u32 %r0, %laneid;
  shl.b32 %r1, %r0, 4;
  mov.u32 %r2, smem;
  add.u32 %r2, %r2, %r1;
  ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%b0}, [%r2];
  ldmatrix.sync.aligned.m8n8.x1.trans.shared.b16 {%b1}, [%r2];
  mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%c0,%c1,%c2,%c3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%c0,%c1,%c2,%c3};
  ret;
}
"#;
  let rep2 = vet_ptx(mixed_trans, &VetOptions::default()).unwrap();
  assert!(rep2.findings.iter().any(|f| f.rule_id == "tc-fragment-mismatch" && f.severity == Severity::Reject));

  // 3. Duplicate 8-row SMEM tile in `ldmatrix.x2` (forgot `(lane >> 3)` offset: lanes 0..7 == lanes 8..15!) -> Warn!
  let dup_tile = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry tc_dup_tile(.param .u64 p)
.reqntid 32, 1, 1
{
  .shared .align 128 .b8 smem[1024];
  .reg .u32 %r<4>;
  .reg .b32 %b<2>;
  mov.u32 %r0, %laneid;
  and.b32 %r0, %r0, 7;
  shl.b32 %r1, %r0, 5;
  mov.u32 %r2, smem;
  add.u32 %r2, %r2, %r1;
  ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%b0,%b1}, [%r2];
  ret;
}
"#;
  let rep3 = vet_ptx(dup_tile, &VetOptions::default()).unwrap();
  assert!(rep3.findings.iter().any(|f| f.rule_id == "tc-fragment-mismatch" && f.severity == Severity::Warn));

  // 4. Duplicate 8-row SMEM tile in `stmatrix.x2` (overwrites same SMEM tile!) -> Reject!
  let dup_st = dup_tile.replace(
    "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%b0,%b1}, [%r2];",
    "stmatrix.sync.aligned.m8n8.x2.shared.b16 [%r2], {%b0,%b1};",
  );
  let rep4 = vet_ptx(&dup_st, &VetOptions::default()).unwrap();
  assert!(
    rep4.findings.iter().any(|f| f.rule_id == "tc-fragment-mismatch" && f.severity == Severity::Reject),
    "stmatrix duplicate SMEM tile must reject: {:?}",
    rep4.findings
  );

  // 5. Uniform constant broadcast register (e.g. `mov.b32 %b0, 0x3f803f80`) repeated in MMA B tuple is legal!
  let const_bcast = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry tc_bcast(.param .u64 p)
.reqntid 32, 1, 1
{
  .reg .b32 %a<4>, %b<2>;
  .reg .f32 %c<4>;
  mov.b32 %b0, 0x3f803f80;
  mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%c0,%c1,%c2,%c3}, {%a0,%a1,%a2,%a3}, {%b0,%b0}, {%c0,%c1,%c2,%c3};
  ret;
}
"#;
  let rep5 = vet_ptx(const_bcast, &VetOptions::default()).unwrap();
  assert!(
    !rep5.findings.iter().any(|f| f.rule_id == "tc-fragment-mismatch"),
    "uniform constant broadcast in MMA operand must not false-reject: {:?}",
    rep5.findings
  );

  // 6. Perf rigor R1 regressions: dual-pred `setp %p1|%p2` where `%p1` is outside backward slice,
  //    inactive-warp predicated clobber must not corrupt TC fragment provenance, and `.func` retains live regs.
  let dual_pred_and_tc = r#"
.version 8.8
.target sm_120a
.address_size 64
.func (.reg .u32 %ret0) helper_fn(.reg .u32 %x0)
{
  .reg .u32 %t0, %t1;
  add.u32 %t0, %x0, 1;
  add.u32 %t1, %t0, %x0;
  mov.u32 %ret0, %t1;
  ret;
}
.visible .entry dual_pred_tc(.param .u64 p)
.reqntid 256, 1, 1
{
  .shared .align 16 .b8 smem[4096];
  .reg .pred %p_unused, %p_cons, %p_prod;
  .reg .u32 %r<8>, %a<4>, %b<2>;
  .reg .f32 %c<4>;
  mov.u32 %r0, %tid.x;
  setp.lt.u32 %p_unused|%p_cons, %r0, 128;
  setp.lt.u32 %p_prod, %r0, 128;
  @%p_cons bra L_cons;
  // Producer warp 0 writes SMEM cleanly and exits.
  mul.lo.u32 %r1, %r0, 16;
  mov.u32 %r2, smem;
  add.u32 %r3, %r2, %r1;
  st.shared.v4.b32 [%r3], {%a0,%a1,%a2,%a3};
  ret;
L_cons:
  // Consumer warp 4 loads mixed-trans ldmatrix; inactive producer-predicated add.f32 must NOT clobber frags!
  and.b32 %r4, %r0, 31;
  mul.lo.u32 %r5, %r4, 16;
  mov.u32 %r6, smem;
  add.u32 %r7, %r6, %r5;
  ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%a0,%a1}, [%r7];
  ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%a2,%a3}, [%r7+128];
  @%p_prod add.f32 %a0, %a0, %a1;
  mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%c0,%c1,%c2,%c3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%c0,%c1,%c2,%c3};
  ret;
}
"#;
  let rep6 = vet_ptx(dual_pred_and_tc, &VetOptions::default()).unwrap();
  assert!(
    rep6.findings.iter().any(|f| f.rule_id == "tc-fragment-mismatch" && f.why_slow.contains(".trans")),
    "dual-pred setp %p1|%p2 and inactive-warp predicated op must preserve TC mixed-trans detection: {:?}",
    rep6.findings
  );
  let func_sum = rep6.kernels.iter().find(|k| k.name == "helper_fn").expect("helper_fn summary present");
  assert!(
    func_sum.max_live_32bit_regs >= 2,
    ".func summary must retain real max_live_32bit_regs (got {})",
    func_sum.max_live_32bit_regs
  );
}
