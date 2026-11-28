use std::process::Command;

use ptx_vet::reg_alloc::allocate_registers;
use ptx_vet::rules::Severity;
use ptx_vet::{vet_ptx, VetOptions};

fn bin() -> &'static str {
  env!("CARGO_BIN_EXE_ptx-vet")
}

#[test]
fn graph_coloring_allocator_compacts_named_and_scoped_regs_and_passes_vet_and_ptxas() {
  let ptx = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry named_regs_k(.param .u64 p_in, .param .u64 p_out)
.reqntid 128, 1, 1
{
  .reg .u64 %ptr_in, %ptr_out, %byte_off;
  .reg .u32 %lane_i, %stage0_tmp, %stage1_tmp, %stage2_tmp, %unused_dead;
  .reg .f32 %val_a, %val_b, %acc0, %acc1;
  .reg .pred %p_valid;

  ld.param.u64 %ptr_in, [p_in];
  ld.param.u64 %ptr_out, [p_out];
  mov.u32 %lane_i, %tid.x;
  setp.lt.u32 %p_valid, %lane_i, 64;
  mul.wide.u32 %byte_off, %lane_i, 4;
  add.u64 %ptr_in, %ptr_in, %byte_off;
  add.u64 %ptr_out, %ptr_out, %byte_off;

  // Non-overlapping temporaries across sequential blocks should coalesce into 1 register!
  {
    .reg .u32 %local_x;
    add.u32 %local_x, %lane_i, 1;
    add.u32 %stage0_tmp, %local_x, 2;
  }
  add.u32 %stage1_tmp, %stage0_tmp, 3;
  add.u32 %stage2_tmp, %stage1_tmp, 4;

  @%p_valid ld.global.f32 %val_a, [%ptr_in];
  cvt.rn.f32.u32 %val_b, %stage2_tmp;
  add.f32 %acc0, %val_a, %val_b;
  mul.f32 %acc1, %acc0, 0f40000000;
  @%p_valid st.global.f32 [%ptr_out], %acc1;
  ret;
}
"#;
  let res = allocate_registers(ptx).expect("allocation should succeed");
  assert_eq!(res.kernels.len(), 1);
  let k = &res.kernels[0];
  assert!(
    k.after_vregs < k.before_vregs,
    "expected vreg reduction: before={} after={}\n{}",
    k.before_vregs,
    k.after_vregs,
    res.output_ptx
  );
  // Original symbolic names should be rewritten cleanly; special reg `%tid.x` must remain untouched!
  assert!(!res.output_ptx.contains("%stage0_tmp"));
  assert!(!res.output_ptx.contains("%local_x"));
  assert!(res.output_ptx.contains("%tid.x"));
  assert!(res.output_ptx.contains(".reg .b32 %_r<"));
  assert!(res.output_ptx.contains(".reg .f32 %_f<"));

  // Rewritten PTX must pass ptx-vet (and ptxas -v if installed!) with 0 rejections.
  let opts = VetOptions {
    run_ptxas: std::path::Path::new("/usr/local/cuda/bin/ptxas").is_file(),
    ..Default::default()
  };
  let vet = vet_ptx(&res.output_ptx, &opts).expect("allocated PTX must parse & assemble cleanly");
  assert_eq!(
    vet.reject_count(),
    0,
    "allocated PTX should have 0 rejections: {:?}\n{}",
    vet.findings,
    res.output_ptx
  );

  // Verify CLI `--alloc-regs --json` over stdin.
  let mut child = Command::new(bin())
    .args(["--alloc-regs", "--json", "-"])
    .stdin(std::process::Stdio::piped())
    .stdout(std::process::Stdio::piped())
    .spawn()
    .unwrap();
  use std::io::Write;
  child.stdin.take().unwrap().write_all(ptx.as_bytes()).unwrap();
  let out = child.wait_with_output().unwrap();
  assert!(out.status.success());
  let stdout = String::from_utf8_lossy(&out.stdout);
  assert!(stdout.contains("\"saved_vregs\":"));
  assert!(stdout.contains("\"orig_name\":\"%stage0_tmp\""));
}

#[test]
fn scoped_reg_collision_catches_helper_clobber_and_allows_declared_outs_and_local_shadows() {
  // 1. Helper clobbers outer `%r54` which is read after `@endhelper` -> REJECT!
  let bad_helper = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry helper_clobber(.param .u64 p_out)
.reqntid 128, 1, 1
{
  .shared .align 128 .b8 smem[256];
  .reg .u32 %r<64>;
  .reg .u64 %rd<2>;
  ld.param.u64 %rd0, [p_out];
  mov.u32 %r54, smem;
  mov.u32 %r10, 42;
  // @helper rope_rotate out:%r20
  and.b32 %r54, %r10, 0xffff0000;
  add.u32 %r20, %r54, 1;
  // @endhelper
  ld.shared.u32 %r30, [%r54];
  add.u32 %r30, %r30, %r20;
  st.global.u32 [%rd0], %r30;
  ret;
}
"#;
  let rep_bad = vet_ptx(bad_helper, &VetOptions::default()).unwrap();
  assert!(
    rep_bad
      .findings
      .iter()
      .any(|f| f.rule_id == "scoped-reg-collision" && f.severity == Severity::Reject),
    "expected scoped-reg-collision reject: {:?}",
    rep_bad.findings
  );

  // 2. Same helper using a dead scratch `%r60` (or locally shadowed `{ .reg .u32 %r54; }`) -> PASS!
  let good_helper = bad_helper
    .replace("and.b32 %r54, %r10, 0xffff0000;", "and.b32 %r60, %r10, 0xffff0000;")
    .replace("add.u32 %r20, %r54, 1;", "add.u32 %r20, %r60, 1;");
  let rep_good = vet_ptx(&good_helper, &VetOptions::default()).unwrap();
  assert!(
    !rep_good.findings.iter().any(|f| f.rule_id == "scoped-reg-collision"),
    "clean helper must not trigger scoped-reg-collision: {:?}",
    rep_good.findings
  );

  let shadowed_helper = bad_helper.replace(
    "  and.b32 %r54, %r10, 0xffff0000;\n  add.u32 %r20, %r54, 1;",
    "  {\n    .reg .u32 %r54;\n    and.b32 %r54, %r10, 0xffff0000;\n    add.u32 %r20, %r54, 1;\n  }",
  );
  let rep_shadow = vet_ptx(&shadowed_helper, &VetOptions::default()).unwrap();
  assert!(
    !rep_shadow.findings.iter().any(|f| f.rule_id == "scoped-reg-collision"),
    "locally shadowed helper reg must pass cleanly: {:?}",
    rep_shadow.findings
  );

  // 3. Space-separated `out: %r20, %r21` and internal-loop `@helper` (loop-live `%r54` not live after `@endhelper`).
  let internal_loop_helper = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry helper_loop(.param .u64 p_out)
.reqntid 128, 1, 1
{
  .reg .pred %p<2>;
  .reg .u32 %r<16>;
  .reg .u64 %rd<2>;
  ld.param.u64 %rd0, [p_out];
  mov.u32 %r2, 0;
  // @helper acc_loop out: %r2, %r3
  mov.u32 %r5, 0;
L_h:
  add.u32 %r2, %r2, %r5;
  add.u32 %r5, %r5, 1;
  setp.lt.u32 %p0, %r5, 8;
  @%p0 bra L_h;
  mov.u32 %r3, %r2;
  // @endhelper
  add.u32 %r6, %r2, %r3;
  st.global.u32 [%rd0], %r6;
  ret;
}
"#;
  let rep_loop = vet_ptx(internal_loop_helper, &VetOptions::default()).unwrap();
  assert!(
    !rep_loop.findings.iter().any(|f| f.rule_id == "scoped-reg-collision"),
    "internal-loop scratch %r5 not live after @endhelper must not false-positive: {:?}",
    rep_loop.findings
  );

  // 4. Allocator preserves `.reg .v4` vector decls and handles `.loc` + `.callprototype` cleanly.
  let vec_and_loc = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry vec_loc_k(.param .u64 p_out)
.reqntid 128, 1, 1
{
  .reg .v4 .u32 %qv;
  .reg .u32 %a, %b;
  .reg .u64 %rd0;
  .loc 1 10 0 // comment with { brace
  ld.param.u64 %rd0, [p_out];
  mov.u32 %a, %tid.x;
  add.u32 %b, %a, 1;
  st.global.u32 [%rd0], %b;
  ret;
}
"#;
  let alloc_v = allocate_registers(vec_and_loc).expect("vec + .loc allocation should succeed");
  assert!(alloc_v.output_ptx.contains(".reg .v4 .u32 %qv;"), "vector reg decl must be preserved:\n{}", alloc_v.output_ptx);
  assert!(!alloc_v.output_ptx.contains("%a"), "scalar %a should still be allocated:\n{}", alloc_v.output_ptx);

  // 5. `.func` return `.reg` param collision avoidance, `#line` preprocessor skipping, and inner `.reg .v2` shadowing.
  let func_and_shadow = r#"
.version 8.8
.target sm_120a
.address_size 64
.func (.reg .b32 %_r0) add1(.reg .b32 %a)
{
  .reg .b32 %t;
#line 42 "foo.cu"
  {
    .reg .v2 .b32 %t;
    mov.b32 %t.x, 1;
  }
  add.s32 %t, %a, 1;
  mov.b32 %_r0, %t;
  ret;
}
"#;
  let alloc_f = allocate_registers(func_and_shadow).expect("func + shadow alloc should succeed");
  assert!(alloc_f.output_ptx.contains(".reg .b32 %__r<"), "must avoid colliding with return param %_r0:\n{}", alloc_f.output_ptx);
  assert!(alloc_f.output_ptx.contains("mov.b32 %t.x, 1;"), "kept inner .v2 decl must shadow outer %t:\n{}", alloc_f.output_ptx);

  // 6. Vector operand `{...}` followed by another reg, label named `local:`, and `%`-prefixed `.shared %_r0`!
  let vec_op_and_lbl = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry vec_op_k(.param .u64 p_in)
.reqntid 32, 1, 1
{
  .shared .b32 %_r0;
  .reg .u32 %a, %b;
  .reg .u64 %wide;
  ld.param.u64 %wide, [p_in];
  mov.b64 {%a, %b}, %wide;
  bra local;
local:
  add.u32 %a, %a, %b;
  st.shared.u32 [%_r0], %a;
  ret;
}
"#;
  let alloc_vec = allocate_registers(vec_op_and_lbl).expect("vec operand + local: label alloc should succeed");
  assert!(!alloc_vec.output_ptx.contains("%wide"), "operand after vector brace must be rewritten:\n{}", alloc_vec.output_ptx);
  assert!(!alloc_vec.output_ptx.contains("%a"), "instruction after `local:` label must be rewritten:\n{}", alloc_vec.output_ptx);
  assert!(alloc_vec.output_ptx.contains(".reg .b32 %__r<"), "must avoid colliding with `.shared .b32 %_r0`:\n{}", alloc_vec.output_ptx);
  if std::path::Path::new("/usr/local/cuda/bin/ptxas").is_file() {
    let arch = ptx_vet::ir::Arch::parse("sm_120a").unwrap();
    ptx_vet::ptxas::run_ptxas_check(&alloc_vec.output_ptx, arch, &[("vec_op_k".into(), 32)])
      .expect("rewritten vec_op_k with `%`-prefixed .shared symbol must assemble cleanly in ptxas");
  }
  let clean_sym = vec_op_and_lbl.replace("%_r0", "sm_out");
  let alloc_clean = allocate_registers(&clean_sym).expect("alloc should succeed");
  let vet_clean = vet_ptx(&alloc_clean.output_ptx, &VetOptions::default()).unwrap();
  assert_eq!(vet_clean.reject_count(), 0, "vet findings: {:?}\n{}", vet_clean.findings, alloc_clean.output_ptx);

  // Perf rigor R1 regression: diamond reach-masked liveness must still interfere `%a` and `%b` at `add %c, %a, %b`.
  let diamond = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry diamond_k(.param .u64 p_in)
.reqntid 32, 1, 1
{
  .reg .pred %p;
  .reg .u32 %a, %b, %c, %t;
  .reg .u64 %ptr;
  ld.param.u64 %ptr, [p_in];
  mov.u32 %t, %tid.x;
  setp.eq.u32 %p, %t, 0;
  @%p bra L_then;
  mov.u32 %b, 2;
  bra L_join;
L_then:
  mov.u32 %a, 1;
L_join:
  add.u32 %c, %a, %b;
  st.global.u32 [%ptr], %c;
  ret;
}
"#;
  let alloc_dia = allocate_registers(diamond).expect("diamond alloc should succeed");
  let add_line = alloc_dia
    .output_ptx
    .lines()
    .find(|l| l.trim_start().starts_with("add.u32"))
    .expect("rewritten add.u32 must exist");
  let ops: Vec<&str> = add_line.split(',').map(|s| s.trim().trim_end_matches(';')).collect();
  assert_ne!(ops[1], ops[2], "diamond operands `%a` and `%b` must not share one physical register: {add_line}");

  // Perf rigor R3 regression: unused `.reg` decls or `.shared`-only instructions (`liv.num_regs == 0`) must not panic.
  let unused_regs = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry unused_k()
.reqntid 32, 1, 1
{
  .shared .b8 buf[64];
  .reg .b32 %unused<4>;
  bar.sync 0;
  st.shared.u32 [buf], 0;
  ret;
}
"#;
  let alloc_unused = allocate_registers(unused_regs).expect("zero-live-reg kernel must not panic");
  assert_eq!(alloc_unused.kernels[0].after_vregs, 0);
  assert_eq!(alloc_unused.kernels[0].saved_vregs, 4);
  assert!(alloc_unused.output_ptx.contains(".shared .b8 buf[64];"));
}
