use ptx_vet::ir::Arch;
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
  assert!(k.max_live_32bit_regs <= 10, "unexpectedly high live regs: {}", k.max_live_32bit_regs);
  assert!(k.max_live_32bit_regs >= 4, "tcgen05.ld dead lanes must still count at def: {}", k.max_live_32bit_regs);
}

#[test]
fn persistent_tma_loop_and_unrolled_cp_async_pass_cleanly() {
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

  assert!(parse_rule_file("[[rule]]\nid = \"a\"\nopcode = [\"ld\", \"st\"\nwhy = \"w\"\n").is_err());
  assert!(parse_rule_file("[[rule]]\nid = \"\"\nopcode = \"ld\"\nwhy = \"w\"\n").is_err());
  assert!(parse_rule_file("[[rule]]\nid = \"a\"\nopcode = \"ld\"\nmin_sm = 100\nmax_sm = 80\nwhy = \"w\"\n").is_err());
  assert!(parse_rule_file("[[rule]]\nid = \"a\"\nopcode = \"ld\"\nopcode = \"st\"\nwhy = \"w\"\n").is_err());
  assert!(parse_rule_file("[[rule]]\nid = \"a\"\nwhy = \"w\"\n").is_err());

  let collide = parse_rule_file("[[rule]]\nid = \"accidental-fp64\"\nopcode = \"add\"\nwhy = \"w\"\n").unwrap();
  let mut opts = VetOptions::default();
  opts.apply_rule_file(collide);
  assert!(opts.validate_custom_rules().is_err());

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

  assert_eq!(Arch::parse("SM_100F"), Some(Arch { sm: 100, suffix: Some('f') }));
  assert_eq!(Arch::parse("sm_87").unwrap().max_smem_bytes(), 164 * 1024);
  assert!(!Arch::parse("sm_120a").unwrap().has_cluster());
  assert!(Arch::parse("sm_100a").unwrap().has_cluster());
}

#[test]
fn reaching_defs_liveness_dim_exprs_div_full_ftz_and_tcgen05_bar_match() {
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
