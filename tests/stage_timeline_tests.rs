use std::process::Command;

use ptx_vet::parser::parse_ptx;
use ptx_vet::rules::Severity;
use ptx_vet::stage_timeline::analyze_stage_timeline;
use ptx_vet::{vet_ptx, VetOptions};

fn bin() -> &'static str {
  env!("CARGO_BIN_EXE_ptx-vet")
}

#[test]
fn stage_timeline_verifies_3stage_zero_drain_ring_and_cli() {
  let clean_ring = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry ring3_clean(.param .u64 pg, .param .u32 pn)
.reqntid 256, 1, 1
{
  .shared .align 128 .b8 smem[49152];
  .reg .pred %p<2>;
  .reg .u32 %r<8>;
  .reg .u64 %rd<4>;
  .reg .b32 %a<4>, %b<2>;
  .reg .f32 %c<4>;
  ld.param.u64 %rd0, [pg];
  ld.param.u32 %r0, [pn];
  mov.u32 %r1, smem;
  mov.u32 %r2, 0;
  // Prologue: prefetch stages 0 and 1 (2 in-flight groups entering L_loop!)
  cp.async.cg.shared.global [%r1], [%rd0], 16;
  cp.async.commit_group;
  cp.async.cg.shared.global [%r1+16384], [%rd0+16], 16;
  cp.async.commit_group;
L_loop:
  cp.async.wait_group 1;
  bar.sync 0;
  ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%a0,%a1,%a2,%a3}, [%r1];
  ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%b0,%b1}, [%r1+256];
  cp.async.cg.shared.global [%r1+32768], [%rd0+32], 16;
  cp.async.commit_group;
  mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%c0,%c1,%c2,%c3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%c0,%c1,%c2,%c3};
  add.u64 %rd0, %rd0, 16;
  add.u32 %r2, %r2, 1;
  setp.lt.u32 %p0, %r2, %r0;
  @%p0 bra L_loop;
  cp.async.wait_all;
  ret;
}
"#;
  let m = parse_ptx(clean_ring).unwrap();
  let rep = analyze_stage_timeline(&m.kernels[0]);
  assert_eq!(rep.loops.len(), 1);
  let lp = &rep.loops[0];
  assert_eq!(lp.header_label, "L_loop");
  assert_eq!(lp.prologue_in_flight, 2);
  assert_eq!(lp.min_wait_group, Some(1));
  assert_eq!(lp.cta_bars_per_iter, 1);
  assert!(rep.hazards.is_empty(), "clean 3-stage ring had hazards: {:?}", rep.hazards);

  let vet = vet_ptx(clean_ring, &VetOptions::default()).unwrap();
  assert!(!vet.findings.iter().any(|f| f.rule_id == "smem-stage-race"));

  let mut child = Command::new(bin())
    .args(["--stage-report", "--json", "-"])
    .stdin(std::process::Stdio::piped())
    .stdout(std::process::Stdio::piped())
    .spawn()
    .unwrap();
  use std::io::Write;
  child.stdin.take().unwrap().write_all(clean_ring.as_bytes()).unwrap();
  let out = child.wait_with_output().unwrap();
  assert!(out.status.success());
  let stdout = String::from_utf8_lossy(&out.stdout);
  assert!(stdout.contains("\"prologue_in_flight\":2"));
  assert!(stdout.contains("\"min_wait_group\":1"));
}

#[test]
fn smem_stage_race_catches_noop_wait_uncommitted_cp_and_missing_bar() {
  // 1. No-op `wait_group 1` with only 1 prologue prefetch (`in_flight == 1 <= 1`) -> REJECT!
  let noop_wait = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry ring_noop_wait(.param .u64 pg, .param .u32 pn)
.reqntid 256, 1, 1
{
  .shared .align 128 .b8 smem[32768];
  .reg .pred %p<2>;
  .reg .u32 %r<8>;
  .reg .u64 %rd<4>;
  .reg .b32 %a<4>;
  ld.param.u64 %rd0, [pg];
  ld.param.u32 %r0, [pn];
  mov.u32 %r1, smem;
  mov.u32 %r2, 0;
  // Bug: only 1 prologue prefetch, yet loop starts with wait_group 1!
  cp.async.cg.shared.global [%r1], [%rd0], 16;
  cp.async.commit_group;
L_loop:
  cp.async.wait_group 1;
  bar.sync 0;
  ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%a0,%a1,%a2,%a3}, [%r1];
  cp.async.cg.shared.global [%r1+16384], [%rd0+16], 16;
  cp.async.commit_group;
  add.u32 %r2, %r2, 1;
  setp.lt.u32 %p0, %r2, %r0;
  @%p0 bra L_loop;
  ret;
}
"#;
  let rep1 = vet_ptx(noop_wait, &VetOptions::default()).unwrap();
  assert!(
    rep1
      .findings
      .iter()
      .any(|f| f.rule_id == "smem-stage-race" && f.severity == Severity::Reject),
    "no-op wait_group 1 with only 1 prologue group must reject: {:?}",
    rep1.findings
  );

  // 2. Uncommitted `cp.async` reaching loop backedge -> REJECT with exact `uncommitted-cp-async`!
  let mut uncommitted = noop_wait.replace(
    "cp.async.cg.shared.global [%r1], [%rd0], 16;\n  cp.async.commit_group;",
    "cp.async.cg.shared.global [%r1], [%rd0], 16;\n  cp.async.commit_group;\n  cp.async.cg.shared.global [%r1+8192], [%rd0+8], 16;\n  cp.async.commit_group;",
  );
  uncommitted = uncommitted.replace(
    "cp.async.cg.shared.global [%r1+16384], [%rd0+16], 16;\n  cp.async.commit_group;",
    "cp.async.cg.shared.global [%r1+16384], [%rd0+16], 16;",
  );
  let m_unc = parse_ptx(&uncommitted).unwrap();
  let tl_unc = analyze_stage_timeline(&m_unc.kernels[0]);
  assert!(
    tl_unc.hazards.iter().any(|h| h.kind == "uncommitted-cp-async" && h.severity == Severity::Reject),
    "uncommitted cp.async must produce uncommitted-cp-async Reject: {:?}",
    tl_unc.hazards
  );

  // 3. Missing `bar.sync` between `cp.async.wait_group` and `ldmatrix` on a 256T CTA -> WARN!
  let missing_bar = noop_wait
    .replace(
      "cp.async.cg.shared.global [%r1], [%rd0], 16;\n  cp.async.commit_group;",
      "cp.async.cg.shared.global [%r1], [%rd0], 16;\n  cp.async.commit_group;\n  cp.async.cg.shared.global [%r1+8192], [%rd0+8], 16;\n  cp.async.commit_group;",
    )
    .replace("  bar.sync 0;\n", "");
  let rep3 = vet_ptx(&missing_bar, &VetOptions::default()).unwrap();
  assert!(
    rep3
      .findings
      .iter()
      .any(|f| f.rule_id == "smem-stage-race" && f.severity == Severity::Warn),
    "missing bar.sync after wait_group on 256T CTA must warn: {:?}",
    rep3.findings
  );

  // 4. `cp.async.wait_all` and `cp.async.mbarrier.arrive` clear uncommitted cp.async cleanly!
  let wait_all_ptx = uncommitted.replace("  cp.async.wait_group 1;\n", "  cp.async.wait_all;\n");
  let m_wa = parse_ptx(&wait_all_ptx).unwrap();
  let tl_wa = analyze_stage_timeline(&m_wa.kernels[0]);
  assert!(
    !tl_wa.hazards.iter().any(|h| h.kind == "uncommitted-cp-async"),
    "cp.async.wait_all must not false-trigger uncommitted-cp-async: {:?}",
    tl_wa.hazards
  );

  let mbar_arr_ptx = uncommitted
    .replace(
      "cp.async.cg.shared.global [%r1+16384], [%rd0+16], 16;",
      "cp.async.cg.shared.global [%r1+16384], [%rd0+16], 16;\n  cp.async.mbarrier.arrive.shared [%r1];",
    )
    .replace("  cp.async.wait_group 1;\n", "  mbarrier.try_wait.parity.shared.b64 %p0, [%r1], 0;\n");
  let m_ma = parse_ptx(&mbar_arr_ptx).unwrap();
  let tl_ma = analyze_stage_timeline(&m_ma.kernels[0]);
  assert!(
    !tl_ma.hazards.iter().any(|h| h.kind == "uncommitted-cp-async"),
    "cp.async.mbarrier.arrive must clear uncommitted cp.async: {:?}",
    tl_ma.hazards
  );

  // 5. Steady-state 2nd-iteration underflow: 2 prologue commits + 2 waits in loop (only 1 commit per iter) -> Reject!
  let underflow_2nd = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry ring_steady_underflow(.param .u64 pg, .param .u32 pn)
.reqntid 256, 1, 1
{
  .shared .align 128 .b8 smem[49152];
  .reg .pred %p<2>;
  .reg .u32 %r<8>;
  .reg .u64 %rd<4>;
  .reg .b32 %a<4>;
  ld.param.u64 %rd0, [pg];
  ld.param.u32 %r0, [pn];
  mov.u32 %r1, smem;
  mov.u32 %r2, 0;
  cp.async.cg.shared.global [%r1], [%rd0], 16;
  cp.async.commit_group;
  cp.async.cg.shared.global [%r1+16384], [%rd0+16], 16;
  cp.async.commit_group;
L_loop:
  cp.async.wait_group 1;
  bar.sync 0;
  ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%a0,%a1,%a2,%a3}, [%r1];
  cp.async.wait_group 0;
  bar.sync 0;
  cp.async.cg.shared.global [%r1+32768], [%rd0+32], 16;
  cp.async.commit_group;
  add.u32 %r2, %r2, 1;
  setp.lt.u32 %p0, %r2, %r0;
  @%p0 bra L_loop;
  ret;
}
"#;
  let m_uf = parse_ptx(underflow_2nd).unwrap();
  let tl_uf = analyze_stage_timeline(&m_uf.kernels[0]);
  assert!(
    tl_uf.hazards.iter().any(|h| h.kind == "wait-group-exceeds-ring" && h.severity == Severity::Reject),
    "steady-state 2nd-iteration wait_group 1 after wait_group 0 + 1 commit must reject: {:?}",
    tl_uf.hazards
  );

  // 6. Header-tested prologue prefetch loop (`for s < 2`) entering main loop with wait_group 1 -> PASS!
  let header_tested_pro = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry ring_pro_loop(.param .u64 pg, .param .u32 pn)
.reqntid 256, 1, 1
{
  .shared .align 128 .b8 smem[49152];
  .reg .pred %p<3>;
  .reg .u32 %r<8>;
  .reg .u64 %rd<4>;
  .reg .b32 %a<4>;
  ld.param.u64 %rd0, [pg];
  ld.param.u32 %r0, [pn];
  mov.u32 %r1, smem;
  mov.u32 %r3, 0;
L_pro_hdr:
  setp.ge.u32 %p1, %r3, 2;
  @%p1 bra L_main;
  cp.async.cg.shared.global [%r1], [%rd0], 16;
  cp.async.commit_group;
  add.u32 %r3, %r3, 1;
  bra L_pro_hdr;
L_main:
  mov.u32 %r2, 0;
L_loop:
  cp.async.wait_group 1;
  bar.sync 0;
  ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%a0,%a1,%a2,%a3}, [%r1];
  cp.async.cg.shared.global [%r1+16384], [%rd0+16], 16;
  cp.async.commit_group;
  add.u32 %r2, %r2, 1;
  setp.lt.u32 %p0, %r2, %r0;
  @%p0 bra L_loop;
  ret;
}
"#;
  let m_hp = parse_ptx(header_tested_pro).unwrap();
  let tl_hp = analyze_stage_timeline(&m_hp.kernels[0]);
  assert!(
    tl_hp.hazards.is_empty(),
    "header-tested prologue prefetch loop must not false-reject: {:?}",
    tl_hp.hazards
  );
}
