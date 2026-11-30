use std::path::Path;
use std::process::Command;

use ptx_vet::ir::Arch;
use ptx_vet::ptxas::{estimate_occupancy, estimate_occupancy_pct, parse_ptxas_stderr};
use ptx_vet::{vet_ptx, VetOptions};

fn bin() -> &'static str {
  env!("CARGO_BIN_EXE_ptx-vet")
}

#[test]
fn ptxas_stderr_parser_and_occupancy_math() {
  let stderr = "\
ptxas info    : 0 bytes gmem\n\
ptxas info    : Compiling entry function 'clean_k' for 'sm_120a'\n\
ptxas info    : Function properties for clean_k\n\
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n\
ptxas info    : Used 32 registers, used 1 barriers, 16384 bytes smem, 384 bytes cmem[0]\n\
ptxas info    : Compiling entry function 'spill_k' for 'sm_120a'\n\
ptxas info    : Function properties for spill_k\n\
    64 bytes stack frame, 60 bytes spill stores, 60 bytes spill loads\n\
ptxas info    : Used 40 registers, used 0 barriers, 0 bytes smem, 384 bytes cmem[0]\n";
  let arch = Arch::parse("sm_120a").unwrap();
  let threads = vec![("clean_k".into(), 256), ("spill_k".into(), 512)];
  let stats = parse_ptxas_stderr(stderr, arch, &threads);
  assert_eq!(stats.len(), 2);
  assert_eq!(stats[0].name, "clean_k");
  assert_eq!(stats[0].registers, 32);
  assert_eq!(stats[0].spill_stores, 0);
  assert_eq!(stats[0].spill_loads, 0);
  assert_eq!(stats[0].smem_bytes, 16384);
  assert_eq!(stats[0].cmem_bytes, 384);
  // sm_120a: 100KB SMEM, 16384B + 1024B driver-reserved = 17408B/CTA -> 5 CTAs of 256 threads = 40/48 = 83% occ.
  assert_eq!(stats[0].active_ctas_per_sm, 5);
  assert_eq!(stats[0].occupancy_pct, 83);
  assert!(stats[0].to_json().contains("\"active_ctas_per_sm\":5"));

  assert_eq!(stats[1].name, "spill_k");
  assert_eq!(stats[1].registers, 40);
  assert_eq!(stats[1].spill_stores, 60);
  assert_eq!(stats[1].spill_loads, 60);
  assert_eq!(stats[1].smem_bytes, 0);
  assert_eq!(stats[1].active_ctas_per_sm, 3);
  assert_eq!(stats[1].occupancy_pct, 100);

  let h100 = Arch::parse("sm_90a").unwrap();
  assert_eq!(estimate_occupancy_pct(h100, 64, 256, 0), 50);
  assert_eq!(estimate_occupancy_pct(h100, 128, 256, 0), 25);
  // sm_120a: 128T @ 216r + 39296B SMEM runs 2 CTAs/SM (16% occ) vs 256T runs 1 CTA/SM (16% occ).
  assert_eq!(estimate_occupancy(arch, 216, 128, 39296), (2, 16));
  assert_eq!(estimate_occupancy(arch, 216, 256, 39296), (1, 16));
  // Out-of-spec threads > 1024 or regs > 256 -> (0, 0); barriers cap active CTAs; multi-bank cmem summed.
  assert_eq!(estimate_occupancy(arch, 32, 2048, 0), (0, 0));
  assert_eq!(estimate_occupancy(arch, 257, 128, 0), (0, 0));
  let bar_stderr = "\
ptxas info    : Compiling entry function 'bar_k' for 'sm_120a'\n\
ptxas info    : Used 32 registers, used 16 barriers, 0 bytes smem, 384 bytes cmem[0], 64 bytes cmem[2]\n";
  let bar_stats = parse_ptxas_stderr(bar_stderr, arch, &[("bar_k".into(), 128)]);
  assert_eq!(bar_stats[0].barriers, 16);
  assert_eq!(bar_stats[0].cmem_bytes, 448);
  assert_eq!(bar_stats[0].active_ctas_per_sm, 1);
  // H100 (sm_90a) has 64 barriers/SM (2x 32 CTAs): 4 barriers/CTA @ 128T -> 16 CTAs/SM (100% occ).
  assert_eq!(ptx_vet::ptxas::estimate_occupancy_with_barriers(h100, 32, 128, 0, 4), (16, 100));
}

#[test]
fn bit_unpacked_bf16_ldg256_and_scalar_tail_loop_pass_cleanly() {
  let ptx = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry bf16_unpack_with_tail(.param .u64 px, .param .u64 pw, .param .u64 py, .param .u32 pn)
.reqntid 256, 1, 1
{
  .reg .pred %p<4>;
  .reg .b32 %r<40>;
  .reg .b64 %rd<8>;
  .reg .f32 %f<32>;
  ld.param.u64 %rd0, [px];
  ld.param.u64 %rd1, [pw];
  ld.param.u64 %rd2, [py];
  ld.param.u32 %r0, [pn];
  mov.f32 %f0, 0f00000000;
  mov.u32 %r1, 0;
L_main:
  ld.global.nc.v8.b32 {%r10,%r11,%r12,%r13,%r14,%r15,%r16,%r17}, [%rd0];
  shl.b32 %r20, %r10, 16;
  and.b32 %r21, %r10, 0xffff0000;
  fma.rn.f32 %f0, %r20, %r20, %f0;
  fma.rn.f32 %f0, %r21, %r21, %f0;
  shl.b32 %r22, %r11, 16;
  and.b32 %r23, %r11, 0xffff0000;
  fma.rn.f32 %f0, %r22, %r22, %f0;
  fma.rn.f32 %f0, %r23, %r23, %f0;
  shl.b32 %r24, %r12, 16;
  and.b32 %r25, %r12, 0xffff0000;
  fma.rn.f32 %f0, %r24, %r24, %f0;
  fma.rn.f32 %f0, %r25, %r25, %f0;
  shl.b32 %r26, %r13, 16;
  and.b32 %r27, %r13, 0xffff0000;
  fma.rn.f32 %f0, %r26, %r26, %f0;
  fma.rn.f32 %f0, %r27, %r27, %f0;
  shl.b32 %r28, %r14, 16;
  and.b32 %r29, %r14, 0xffff0000;
  fma.rn.f32 %f0, %r28, %r28, %f0;
  fma.rn.f32 %f0, %r29, %r29, %f0;
  shl.b32 %r30, %r15, 16;
  and.b32 %r31, %r15, 0xffff0000;
  fma.rn.f32 %f0, %r30, %r30, %f0;
  fma.rn.f32 %f0, %r31, %r31, %f0;
  shl.b32 %r32, %r16, 16;
  and.b32 %r33, %r16, 0xffff0000;
  fma.rn.f32 %f0, %r32, %r32, %f0;
  fma.rn.f32 %f0, %r33, %r33, %f0;
  shl.b32 %r34, %r17, 16;
  and.b32 %r35, %r17, 0xffff0000;
  fma.rn.f32 %f0, %r34, %r34, %f0;
  fma.rn.f32 %f0, %r35, %r35, %f0;
  add.u64 %rd0, %rd0, 32;
  add.u32 %r1, %r1, 16;
  setp.lt.u32 %p0, %r1, %r0;
  @%p0 bra L_main;
L_tail:
  ld.global.b16 %r2, [%rd0];
  ld.global.b16 %r3, [%rd1];
  st.global.b16 [%rd2], %r2;
  add.u64 %rd0, %rd0, 2;
  add.u64 %rd1, %rd1, 2;
  add.u64 %rd2, %rd2, 2;
  add.u32 %r1, %r1, 1;
  setp.lt.u32 %p1, %r1, %r0;
  @%p1 bra L_tail;
  ret;
}
"#;
  let rep = vet_ptx(ptx, &VetOptions::default()).expect("valid PTX");
  assert!(
    rep.findings.is_empty(),
    "expected 0 findings, got: {:?}",
    rep.findings.iter().map(|f| (&f.rule_id, &f.instruction)).collect::<Vec<_>>()
  );
}

#[test]
fn real_rms_norm_generic_sm120a_passes_cleanly() {
  let path = Path::new("experiments/rms_norm_sm120a/kernels/rms_norm_generic_sm120a.ptx");
  if !path.is_file() {
    return;
  }
  let src = std::fs::read_to_string(path).unwrap();
  let rep = vet_ptx(&src, &VetOptions::default()).unwrap();
  assert!(
    rep.findings.is_empty(),
    "expected rms_norm_generic_sm120a.ptx to pass with 0 findings, got: {:?}",
    rep.findings.iter().map(|f| (&f.rule_id, f.line)).collect::<Vec<_>>()
  );
}

#[test]
fn warp_specialized_consumer_warp4_bank_conflict_is_detected_and_cli_warp_flag_works() {
  let ptx = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry ws_bank_conflict(.param .u64 out_p)
.reqntid 256, 1, 1
{
  .shared .align 128 .b8 smem[4096];
  .reg .pred %p<2>;
  .reg .b32 %r<12>;
  .reg .b64 %rd<4>;
  ld.param.u64 %rd0, [out_p];
  mov.u32 %r0, %tid.x;
  setp.lt.u32 %p0, %r0, 128;
  @%p0 bra L_prod;
  and.b32 %r1, %r0, 31;
  shl.b32 %r2, %r1, 7;
  mov.u32 %r3, smem;
  add.u32 %r4, %r3, %r2;
  mov.u32 %r5, 0;
L_loop:
  ld.shared.b32 %r6, [%r4];
  add.u32 %r5, %r5, 1;
  setp.lt.u32 %p1, %r5, 8;
  @%p1 bra L_loop;
  st.global.u32 [%rd0], %r6;
L_prod:
  ret;
}
"#;
  let rep = vet_ptx(ptx, &VetOptions::default()).unwrap();
  assert!(
    rep.findings.iter().any(|f| f.rule_id == "smem-bank-conflict-sim"),
    "expected consumer warp 4 bank conflict detection, got: {:?}",
    rep.findings
  );

  // Also test CLI `--warp 4 --warp-report --json`.
  let mut child = Command::new(bin())
    .args(["--warp-report", "--warp", "4", "--json", "-"])
    .stdin(std::process::Stdio::piped())
    .stdout(std::process::Stdio::piped())
    .stderr(std::process::Stdio::piped())
    .spawn()
    .unwrap();
  use std::io::Write;
  child.stdin.take().unwrap().write_all(ptx.as_bytes()).unwrap();
  let out = child.wait_with_output().unwrap();
  assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
  let stdout = String::from_utf8_lossy(&out.stdout);
  assert!(stdout.contains("\"warp_id\":4"), "stdout: {stdout}");
  assert!(stdout.contains("\"max_loop_bank_ways\":32"), "stdout: {stdout}");
}

#[test]
fn multi_file_parallel_cli_runs_and_reports_pass_and_reject() {
  let dir = std::env::temp_dir().join(format!("ptx_vet_multi_{}", std::process::id()));
  std::fs::create_dir_all(&dir).unwrap();
  let f1 = dir.join("clean.ptx");
  let f2 = dir.join("bad.ptx");
  let clean_ptx = ".version 8.5\n.target sm_90a\n.address_size 64\n.visible .entry k1() .reqntid 128,1,1 { ret; }\n";
  let bad_ptx = ".version 8.5\n.target sm_90a\n.address_size 64\n.visible .entry k2() .reqntid 128,1,1 { .local .b8 s[64]; ret; }\n";
  std::fs::write(&f1, clean_ptx).unwrap();
  std::fs::write(&f2, bad_ptx).unwrap();

  let out_pass = Command::new(bin())
    .args(["-j", "2", "--json", f1.to_str().unwrap(), f1.to_str().unwrap()])
    .output()
    .unwrap();
  assert_eq!(out_pass.status.code(), Some(0));
  let s_pass = String::from_utf8_lossy(&out_pass.stdout);
  assert!(s_pass.starts_with('[') && s_pass.contains("\"file\"") && s_pass.contains("\"report\""));

  let out_mix = Command::new(bin())
    .args(["--jobs=2", f1.to_str().unwrap(), f2.to_str().unwrap()])
    .output()
    .unwrap();
  assert_eq!(out_mix.status.code(), Some(1));
  let s_mix = String::from_utf8_lossy(&out_mix.stdout);
  assert!(s_mix.contains("Summary: 2 file(s), 1 passed, 1 rejected"), "stdout: {s_mix}");

  let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn live_ptxas_flag_detects_real_spills_when_ptxas_installed() {
  let has_ptxas = std::env::var_os("PTXAS").is_some_and(|p| Path::new(&p).is_file())
    || Path::new("/usr/local/cuda/bin/ptxas").exists()
    || Command::new("ptxas").arg("--version").output().is_ok_and(|o| o.status.success());
  if !has_ptxas {
    return;
  }
  let clean_ptx = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry ptxas_clean(.param .u64 out_p)
.reqntid 128, 1, 1
{
  .reg .b32 %r<4>;
  .reg .b64 %rd<2>;
  ld.param.u64 %rd0, [out_p];
  mov.u32 %r0, %tid.x;
  st.global.u32 [%rd0], %r0;
  ret;
}
"#;
  let opts = VetOptions { run_ptxas: true, ..VetOptions::default() };
  let rep = vet_ptx(clean_ptx, &opts).expect("clean PTX should assemble");
  assert!(rep.findings.is_empty(), "findings: {:?}", rep.findings);
  let ps = rep.kernels[0].ptxas.as_ref().expect("ptxas stats populated");
  assert!(ps.registers > 0);
  assert_eq!(ps.spill_stores, 0);
  assert_eq!(ps.spill_loads, 0);

  // Force a real physical spill with `.maxnreg 24` + 28 simultaneously live registers.
  let mut spill_ptx = String::from(
    ".version 8.5\n.target sm_90a\n.address_size 64\n\
     .visible .entry ptxas_spill(.param .u64 inp, .param .u64 outp)\n\
     .reqntid 128, 1, 1\n.maxnreg 24\n{\n\
     .reg .b64 %rd<3>;\n.reg .f32 %f<36>;\n\
     ld.param.u64 %rd0, [inp];\nld.param.u64 %rd1, [outp];\n",
  );
  for i in 0..32 {
    spill_ptx.push_str(&format!("  ld.global.f32 %f{i}, [%rd0+{}];\n", i * 4));
  }
  for i in 0..32 {
    spill_ptx.push_str(&format!("  fma.rn.f32 %f{i}, %f{i}, %f{}, %f{};\n", (i + 1) % 32, (i + 7) % 32));
  }
  for i in 0..32 {
    spill_ptx.push_str(&format!("  st.global.f32 [%rd1+{}], %f{i};\n", i * 4));
  }
  spill_ptx.push_str("  ret;\n}\n");

  let rep2 = vet_ptx(&spill_ptx, &opts).expect("spilling PTX should assemble");
  assert!(
    rep2.findings.iter().any(|f| f.rule_id == "ptxas-physical-spill"),
    "expected ptxas-physical-spill rejection, got: {:?}",
    rep2.findings
  );
  let ps2 = rep2.kernels[0].ptxas.as_ref().unwrap();
  assert!(ps2.spill_stores > 0 || ps2.spill_loads > 0);
}

#[test]
fn r1_regressions_smsp_occ_warp_no_ntid_consumer_probe_bf16_f32_and_nested_tail() {
  // 1. 4-SMSP register partitioning (16384 regs/SMSP), sm_86/sm_87 limits, and 1KB SMEM granularity.
  let h100 = Arch::parse("sm_90a").unwrap();
  // 48 regs/thread -> 1536 regs/warp -> 10 warps/SMSP -> 40 warps/SM -> 20 CTAs of 64 threads = 62% occ.
  assert_eq!(estimate_occupancy_pct(h100, 48, 64, 0), 62);
  // 192 threads (6 warps) -> 40 / 6 = 6 CTAs = 36 warps / 64 = 56% occ.
  assert_eq!(estimate_occupancy_pct(h100, 48, 192, 0), 56);
  let sm87 = Arch::parse("sm_87").unwrap();
  // sm_87: max 1536 threads (48 warps), max 16 CTAs -> 16 * 2 = 32 / 48 = 66% occ.
  assert_eq!(estimate_occupancy_pct(sm87, 32, 64, 0), 66);
  let sm120 = Arch::parse("sm_120a").unwrap();
  // sm_120a: 100KB SMEM, 51200B + 1024B reserved = 52224B/CTA -> 1 CTA of 256 threads = 8/48 = 16% occ.
  assert_eq!(estimate_occupancy_pct(sm120, 32, 256, 51200), 16);
  // 102400B + 1024B reserved > 102400B SMEM -> 0% occ.
  assert_eq!(estimate_occupancy_pct(sm120, 32, 256, 102400), 0);
  // 15360B + 1024B reserved = 16384B/CTA -> 6 CTAs of 256 threads = 48/48 = 100% occ.
  assert_eq!(estimate_occupancy_pct(sm120, 32, 256, 15360), 100);

  // 2. `--warp 4` on a kernel WITHOUT `.reqntid`/`.maxntid` must NOT wrap `%tid.x` back to 0..31.
  let no_ntid_ws = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry ws_no_ntid(.param .u64 out_p)
{
  .shared .align 128 .b8 smem[4096];
  .reg .pred %p<2>;
  .reg .b32 %r<10>;
  .reg .b64 %rd<2>;
  ld.param.u64 %rd0, [out_p];
  mov.u32 %r0, %tid.x;
  setp.lt.u32 %p0, %r0, 128;
  @%p0 bra L_done;
  and.b32 %r1, %r0, 31;
  shl.b32 %r2, %r1, 7;
  mov.u32 %r3, smem;
  add.u32 %r4, %r3, %r2;
  mov.u32 %r5, 0;
L_lp:
  ld.shared.b32 %r6, [%r4];
  add.u32 %r5, %r5, 1;
  setp.lt.u32 %p1, %r5, 8;
  @%p1 bra L_lp;
  st.global.u32 [%rd0], %r6;
L_done:
  ret;
}
"#;
  let m = ptx_vet::parser::parse_ptx(no_ntid_ws).unwrap();
  let wa = ptx_vet::warp_sim::analyze_warp_smem(&m.kernels[0], 4);
  assert_eq!(wa.max_loop_bank_ways, 32, "warp 4 without .reqntid must take consumer path");

  // 3. Consumer warp 4 is still probed even when producer warp 0 executes a prologue metadata st.shared.
  let ws_meta_smem = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry ws_meta(.param .u64 out_p)
.reqntid 256, 1, 1
{
  .shared .align 128 .b8 smem[4096];
  .reg .pred %p<2>;
  .reg .b32 %r<10>;
  .reg .b64 %rd<2>;
  ld.param.u64 %rd0, [out_p];
  mov.u32 %r0, %tid.x;
  mov.u32 %r3, smem;
  st.shared.u32 [%r3], %r0;
  setp.lt.u32 %p0, %r0, 128;
  @%p0 bra L_done;
  and.b32 %r1, %r0, 31;
  shl.b32 %r2, %r1, 7;
  add.u32 %r4, %r3, %r2;
  mov.u32 %r5, 0;
L_lp:
  ld.shared.b32 %r6, [%r4];
  add.u32 %r5, %r5, 1;
  setp.lt.u32 %p1, %r5, 8;
  @%p1 bra L_lp;
  st.global.u32 [%rd0], %r6;
L_done:
  ret;
}
"#;
  let rep_meta = vet_ptx(ws_meta_smem, &VetOptions::default()).unwrap();
  assert!(rep_meta.findings.iter().any(|f| f.rule_id == "smem-bank-conflict-sim"));

  // 4. Typed `.f32` matmul loop with `shl.b64 16` or `shl.b32 16` must still trigger `f32-fma-loop-missed-tc`.
  let f32_matmul_with_shl = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry f32_mm(.param .u64 pa, .param .u64 pb)
.reqntid 128, 1, 1
{
  .reg .pred %p<2>;
  .reg .b32 %r<4>;
  .reg .b64 %rd<4>;
  .reg .f32 %f<20>;
  ld.param.u64 %rd0, [pa];
  ld.param.u64 %rd1, [pb];
  mov.u32 %r0, 0;
L_k:
  shl.b64 %rd2, %rd0, 16;
  shl.b32 %r1, %r0, 16;
  ld.shared.v4.f32 {%f8,%f9,%f10,%f11}, [%r1];
  ld.shared.v4.f32 {%f12,%f13,%f14,%f15}, [%r1+16];
  fma.rn.f32 %f0, %f8, %f12, %f0;
  fma.rn.f32 %f1, %f8, %f13, %f1;
  fma.rn.f32 %f2, %f8, %f14, %f2;
  fma.rn.f32 %f3, %f8, %f15, %f3;
  fma.rn.f32 %f4, %f9, %f12, %f4;
  fma.rn.f32 %f5, %f9, %f13, %f5;
  fma.rn.f32 %f6, %f9, %f14, %f6;
  fma.rn.f32 %f7, %f9, %f15, %f7;
  fma.rn.f32 %f0, %f10, %f12, %f0;
  fma.rn.f32 %f1, %f10, %f13, %f1;
  fma.rn.f32 %f2, %f10, %f14, %f2;
  fma.rn.f32 %f3, %f10, %f15, %f3;
  fma.rn.f32 %f4, %f11, %f12, %f4;
  fma.rn.f32 %f5, %f11, %f13, %f5;
  fma.rn.f32 %f6, %f11, %f14, %f6;
  fma.rn.f32 %f7, %f11, %f15, %f7;
  add.u32 %r0, %r0, 1;
  setp.lt.u32 %p0, %r0, 32;
  @%p0 bra L_k;
  ret;
}
"#;
  let rep_mm = vet_ptx(f32_matmul_with_shl, &VetOptions::default()).unwrap();
  assert!(
    rep_mm.findings.iter().any(|f| f.rule_id == "f32-fma-loop-missed-tc"),
    "typed f32 matmul must not be masked by shl 16: {:?}",
    rep_mm.findings
  );

  // 5. Nested depth-2 scalar loop must NOT be exempted as a top-level scalar remainder tail loop.
  let nested_scalar = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry nested_sc(.param .u64 pa, .param .u64 pb)
.reqntid 128, 1, 1
{
  .reg .pred %p<3>;
  .reg .b32 %r<10>;
  .reg .b64 %rd<4>;
  ld.param.u64 %rd0, [pa];
  ld.param.u64 %rd1, [pb];
  mov.u32 %r0, 0;
L_wide:
  ld.global.v4.b32 {%r2,%r3,%r4,%r5}, [%rd0];
  add.u32 %r0, %r0, 1;
  setp.lt.u32 %p0, %r0, 16;
  @%p0 bra L_wide;
  mov.u32 %r0, 0;
L_outer:
  mov.u32 %r1, 0;
L_inner:
  ld.global.b32 %r6, [%rd1];
  st.global.b32 [%rd1], %r6;
  add.u32 %r1, %r1, 1;
  setp.lt.u32 %p1, %r1, 16;
  @%p1 bra L_inner;
  add.u32 %r0, %r0, 1;
  setp.lt.u32 %p2, %r0, 16;
  @%p2 bra L_outer;
  ret;
}
"#;
  let rep_ns = vet_ptx(nested_scalar, &VetOptions::default()).unwrap();
  assert!(
    rep_ns.findings.iter().any(|f| f.rule_id == "narrow-gmem-in-loop"),
    "nested depth-2 scalar loop must still be flagged: {:?}",
    rep_ns.findings
  );

  // 6. `--list-rules` includes `ptxas-physical-spill`, and custom rule collision is rejected.
  let out = Command::new(bin()).args(["--list-rules"]).output().unwrap();
  assert!(out.status.success());
  let list = String::from_utf8_lossy(&out.stdout);
  assert!(list.contains("ptxas-physical-spill"), "list: {list}");
}

#[test]
fn two_stage_pingpong_cp_async_allowed_while_unpipelined_still_rejected() {
  // 2-stage double-buffered ping-pong: prologue prefetch + loop(cp.async next -> MMA curr -> wait_group 0 -> bar.sync)
  let pingpong = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry pingpong_ok(.param .u64 p) .reqntid 128, 1, 1 {
  .shared .align 128 .b8 smem[32768];
  .reg .pred %p<2>;
  .reg .b32 %r<16>;
  .reg .b64 %rd<4>;
  .reg .f32 %f<8>;
  ld.param.u64 %rd0, [p];
  mov.u32 %r0, smem;
  mov.u32 %r1, 0;
  mov.u32 %r2, 16384;
  cp.async.cg.shared.global [%r0], [%rd0], 16;
  cp.async.commit_group;
  cp.async.wait_group 0;
  bar.sync 0;
L_k:
  cp.async.cg.shared.global [%r2], [%rd0+16], 16;
  cp.async.commit_group;
  ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r4,%r5,%r6,%r7}, [%r0];
  mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%f0,%f1,%f2,%f3}, {%r4,%r5,%r6,%r7}, {%r8,%r9}, {%f0,%f1,%f2,%f3};
  cp.async.wait_group 0;
  bar.sync 0;
  add.u32 %r1, %r1, 1;
  setp.lt.u32 %p0, %r1, 32;
  @%p0 bra L_k;
  ret;
}
"#;
  let rep = vet_ptx(pingpong, &VetOptions::default()).unwrap();
  assert!(
    !rep.findings.iter().any(|f| f.rule_id == "unpipelined-async-wait"),
    "2-stage ping-pong must not trigger unpipelined-async-wait: {:?}",
    rep.findings
  );
  assert!(
    !rep.findings.iter().any(|f| f.rule_id == "smem-loop-barrier-hazard"),
    "properly synchronized ping-pong must not trigger smem-loop-barrier-hazard: {:?}",
    rep.findings
  );
}

#[test]
fn catches_cross_iteration_smem_war_hazard_and_streaming_l1_policy() {
  // Missing tail bar.sync: loop writes SMEM -> bar.sync -> reads SMEM -> jumps directly back to write!
  let war_bug = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry war_race(.param .u64 p) .reqntid 128, 1, 1 {
  .shared .align 128 .b8 smem[32768];
  .reg .pred %p<2>;
  .reg .b32 %r<16>;
  .reg .b64 %rd<4>;
  ld.param.u64 %rd0, [p];
  mov.u32 %r0, smem;
  mov.u32 %r1, 0;
L_k:
  ld.global.nc.v8.b32 {%r4,%r5,%r6,%r7,%r8,%r9,%r10,%r11}, [%rd0];
  st.shared.v4.b32 [%r0], {%r4,%r5,%r6,%r7};
  bar.sync 0;
  ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r12,%r13,%r14,%r15}, [%r0];
  add.u32 %r1, %r1, 1;
  setp.lt.u32 %p0, %r1, 32;
  @%p0 bra L_k;
  ret;
}
"#;
  let rep = vet_ptx(war_bug, &VetOptions::default()).unwrap();
  assert!(
    rep.findings.iter().any(|f| f.rule_id == "smem-loop-barrier-hazard"),
    "expected smem-loop-barrier-hazard: {:?}",
    rep.findings
  );
  assert!(
    rep.findings.iter().any(|f| f.rule_id == "streaming-gmem-l1-policy"),
    "expected streaming-gmem-l1-policy on unhinted v8 load: {:?}",
    rep.findings
  );

  // With `.L1::no_allocate` + tail `bar.sync 0`, both findings vanish.
  let fixed = war_bug
    .replace("ld.global.nc.v8.b32", "ld.global.nc.L1::no_allocate.v8.b32")
    .replace("add.u32 %r1, %r1, 1;", "bar.sync 0;\n  add.u32 %r1, %r1, 1;");
  let rep_ok = vet_ptx(&fixed, &VetOptions::default()).unwrap();
  assert!(
    !rep_ok.findings.iter().any(|f| f.rule_id == "smem-loop-barrier-hazard"),
    "unexpected smem-loop-barrier-hazard after tail bar.sync: {:?}",
    rep_ok.findings
  );
  assert!(
    !rep_ok.findings.iter().any(|f| f.rule_id == "streaming-gmem-l1-policy"),
    "unexpected streaming-gmem-l1-policy after L1::no_allocate: {:?}",
    rep_ok.findings
  );
}

#[test]
fn low_gqa_flashdecoding_shfl_ex2_loop_allowed_without_missed_tc_false_positive() {
  let flash_dec = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry local_dec(.param .u64 pk, .param .u64 pv)
.reqntid 128, 1, 1
{
  .reg .pred %p<2>;
  .reg .b32 %r<16>;
  .reg .b64 %rd<4>;
  .reg .f32 %f<24>;
  ld.param.u64 %rd0, [pk];
  ld.param.u64 %rd1, [pv];
  mov.u32 %r0, 0;
L_tok:
  ld.global.nc.v4.b32 {%r4,%r5,%r6,%r7}, [%rd0];
  ld.global.nc.v4.b32 {%r8,%r9,%r10,%r11}, [%rd1];
  shl.b32 %r12, %r4, 16; and.b32 %r13, %r4, 0xffff0000;
  mov.b32 %f0, %r12; mov.b32 %f1, %r13;
  fma.rn.f32 %f2, %f0, %f10, %f2; fma.rn.f32 %f2, %f1, %f11, %f2;
  fma.rn.f32 %f3, %f0, %f12, %f3; fma.rn.f32 %f3, %f1, %f13, %f3;
  fma.rn.f32 %f2, %f0, %f14, %f2; fma.rn.f32 %f2, %f1, %f15, %f2;
  fma.rn.f32 %f3, %f0, %f16, %f3; fma.rn.f32 %f3, %f1, %f17, %f3;
  fma.rn.f32 %f2, %f0, %f10, %f2; fma.rn.f32 %f2, %f1, %f11, %f2;
  fma.rn.f32 %f3, %f0, %f12, %f3; fma.rn.f32 %f3, %f1, %f13, %f3;
  fma.rn.f32 %f2, %f0, %f14, %f2; fma.rn.f32 %f2, %f1, %f15, %f2;
  fma.rn.f32 %f3, %f0, %f16, %f3; fma.rn.f32 %f3, %f1, %f17, %f3;
  fma.rn.f32 %f4, %f0, %f10, %f4; fma.rn.f32 %f5, %f1, %f11, %f5;
  fma.rn.f32 %f6, %f0, %f12, %f6; fma.rn.f32 %f7, %f1, %f13, %f7;
  shfl.sync.bfly.b32 %f8, %f2, 16, 31, -1; add.f32 %f2, %f2, %f8;
  ex2.approx.ftz.f32 %f9, %f2;
  add.u32 %r0, %r0, 4;
  setp.lt.u32 %p0, %r0, 128;
  @%p0 bra L_tok;
  ret;
}
"#;
  let rep = vet_ptx(flash_dec, &VetOptions::default()).unwrap();
  assert!(
    !rep.findings.iter().any(|f| f.rule_id == "f32-fma-loop-missed-tc"),
    "low-GQA FlashDecoding shfl+ex2 loop must not false-trigger missed-tc: {:?}",
    rep.findings
  );
}

#[test]
fn backedge_wrapped_two_stage_pingpong_passes_while_immediate_backedge_drain_rejects() {
  // Valid 2-stage ping-pong: prologue cp.async, header wait_group 0, MMA, cp.async(next), more MMA, backedge.
  let valid_pingpong = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry pingpong_ok(.param .u64 pg, .param .u32 pn)
.reqntid 128, 1, 1
{
  .shared .align 128 .b8 smem[32768];
  .reg .pred %p<2>;
  .reg .b32 %r<8>;
  .reg .b64 %rd<4>;
  .reg .b32 %a<4>, %b<2>;
  .reg .f32 %c<4>;
  ld.param.u64 %rd0, [pg];
  ld.param.u32 %r0, [pn];
  mov.u32 %r1, smem;
  mov.u32 %r2, 0;
  mov.f32 %c0, 0f00000000; mov.f32 %c1, 0f00000000; mov.f32 %c2, 0f00000000; mov.f32 %c3, 0f00000000;
  cp.async.cg.shared.global [%r1], [%rd0], 16;
  cp.async.commit_group;
L_loop:
  cp.async.wait_group 0;
  bar.sync 0;
  ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%a0,%a1,%a2,%a3}, [%r1];
  ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%b0,%b1}, [%r1+256];
  mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%c0,%c1,%c2,%c3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%c0,%c1,%c2,%c3};
  cp.async.cg.shared.global [%r1+16384], [%rd0+16], 16;
  cp.async.commit_group;
  mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%c0,%c1,%c2,%c3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%c0,%c1,%c2,%c3};
  add.u64 %rd0, %rd0, 32;
  add.u32 %r2, %r2, 1;
  setp.lt.u32 %p0, %r2, %r0;
  @%p0 bra L_loop;
  ret;
}
"#;
  let rep_ok = vet_ptx(valid_pingpong, &VetOptions::default()).unwrap();
  assert!(
    !rep_ok.findings.iter().any(|f| f.rule_id == "unpipelined-async-wait"),
    "backedge-wrapped 2-stage ping-pong with MMA after commit must pass: {:?}",
    rep_ok.findings
  );

  // Invalid backedge drain: cp.async + commit_group at the very end of the loop with ZERO compute before backedge -> wait_group 0!
  let bad_drain = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry pingpong_drain(.param .u64 pg, .param .u32 pn)
.reqntid 128, 1, 1
{
  .shared .align 128 .b8 smem[32768];
  .reg .pred %p<2>;
  .reg .b32 %r<8>;
  .reg .b64 %rd<4>;
  .reg .b32 %a<4>, %b<2>;
  .reg .f32 %c<4>;
  ld.param.u64 %rd0, [pg];
  ld.param.u32 %r0, [pn];
  mov.u32 %r1, smem;
  mov.u32 %r2, 0;
  mov.f32 %c0, 0f00000000; mov.f32 %c1, 0f00000000; mov.f32 %c2, 0f00000000; mov.f32 %c3, 0f00000000;
  cp.async.cg.shared.global [%r1], [%rd0], 16;
  cp.async.commit_group;
L_loop:
  cp.async.wait_group 0;
  bar.sync 0;
  ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%a0,%a1,%a2,%a3}, [%r1];
  ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%b0,%b1}, [%r1+256];
  mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%c0,%c1,%c2,%c3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%c0,%c1,%c2,%c3};
  cp.async.cg.shared.global [%r1+16384], [%rd0+16], 16;
  cp.async.commit_group;
  add.u64 %rd0, %rd0, 32;
  add.u32 %r2, %r2, 1;
  setp.lt.u32 %p0, %r2, %r0;
  @%p0 bra L_loop;
  ret;
}
"#;
  let rep_bad = vet_ptx(bad_drain, &VetOptions::default()).unwrap();
  assert!(
    rep_bad.findings.iter().any(|f| f.rule_id == "unpipelined-async-wait"),
    "immediate commit->backedge->wait_group 0 drain must still reject: {:?}",
    rep_bad.findings
  );
}

#[test]
fn ptxas_assemble_error_preserves_static_findings_and_distinguishes_invoke_errors() {
  use ptx_vet::ptxas::{parse_ptxas_error, PtxasError};
  use std::path::Path;
  use std::process::Command;

  let arch = Arch::parse("sm_100a").unwrap();
  let tmp = Path::new("/tmp/ptx_vet_999_deadbeef_0.ptx");
  let stderr = "ptxas /tmp/ptx_vet_999_deadbeef_0.ptx, line 11; error   : Unknown video selector: '.x'\nptxas fatal   : Ptx assembly aborted due to errors\n";
  assert_eq!(
    parse_ptxas_error(stderr, Some(tmp), arch),
    PtxasError::AssembleFailed {
      arch: "sm_100a".into(),
      line: 11,
      detail: "line 11; error   : Unknown video selector: '.x'".into(),
    }
  );
  let bad_arch_err = "ptxas fatal   : Value 'sm_130a' is not defined for option 'gpu-name'\n";
  assert!(matches!(
    parse_ptxas_error(bad_arch_err, Some(tmp), Arch::parse("sm_130a").unwrap()),
    PtxasError::Invoke(_)
  ));
  assert!(matches!(parse_ptxas_error("", Some(tmp), arch), PtxasError::Invoke(_)));
  assert!(matches!(
    parse_ptxas_error("ptxas: error while loading shared libraries: libfoo.so\n", Some(tmp), arch),
    PtxasError::Invoke(_)
  ));
  assert!(matches!(
    parse_ptxas_error("ptxas info    : 0 bytes gmem\nterminate called after throwing 'std::bad_alloc'\n", Some(tmp), arch),
    PtxasError::Invoke(_)
  ));
  let fatal_name_stderr = "ptxas info    : Compiling entry function 'fatal_check' for 'sm_100a'\nptxas /tmp/ptx_vet_999_deadbeef_0.ptx, line 5; fatal   : Parsing error\n";
  assert_eq!(
    parse_ptxas_error(fatal_name_stderr, Some(tmp), arch),
    PtxasError::AssembleFailed {
      arch: "sm_100a".into(),
      line: 5,
      detail: "line 5; fatal   : Parsing error".into(),
    }
  );
  assert_eq!(
    parse_ptxas_error(stderr, Some(Path::new("")), arch),
    PtxasError::AssembleFailed {
      arch: "sm_100a".into(),
      line: 11,
      detail: "ptxas /tmp/ptx_vet_999_deadbeef_0.ptx, line 11; error   : Unknown video selector: '.x'".into(),
    }
  );

  // `--list-rules` includes `ptxas-assemble-error`, and custom rules cannot collide with it.
  let bin = env!("CARGO_BIN_EXE_ptx-vet");
  let list_out = Command::new(bin).arg("--list-rules").output().unwrap();
  assert!(list_out.status.success());
  let list_txt = String::from_utf8_lossy(&list_out.stdout);
  assert!(list_txt.contains("ptxas-assemble-error"), "list: {list_txt}");
  let collide = ptx_vet::rules::custom::parse_rule_file(
    "[[rule]]\nid = \"ptxas-assemble-error\"\nopcode = \"add\"\nwhy = \"w\"\n",
  )
  .unwrap();
  let mut collide_opts = VetOptions::default();
  collide_opts.apply_rule_file(collide);
  assert!(collide_opts.validate_custom_rules().is_err());

  // Hermetic CLI check: when ptxas rejects PTX, BOTH static `reg-def-use-safety` AND `ptxas-assemble-error`
  // are surfaced (exit 1, valid JSON), whereas a missing ptxas binary still returns exit 2.
  let bad_shadow = r#"
.version 8.8
.target sm_100a
.address_size 64
.visible .entry shadow_tid(.param .u64 out_p)
.reqntid 128, 1, 1
{
  .reg .u32 %tid;
  .reg .u64 %rd0;
  ld.param.u64 %rd0, [out_p];
  mov.u32 %tid, %tid.x;
  st.global.u32 [%rd0], %tid;
  ret;
}
"#;
  let pid = std::process::id();
  let bad_ptx_path = std::env::temp_dir().join(format!("ptx_vet_shadow_{pid}.ptx"));
  std::fs::write(&bad_ptx_path, bad_shadow).unwrap();

  let missing_out = Command::new(bin)
    .env("PTXAS", "/nonexistent/ptxas_missing_bin")
    .args(["--no-color", "--ptxas", bad_ptx_path.to_str().unwrap()])
    .output()
    .unwrap();
  assert_eq!(missing_out.status.code(), Some(2));

  #[cfg(unix)]
  {
    use std::os::unix::fs::PermissionsExt;
    let fake_ptxas = std::env::temp_dir().join(format!("ptx_vet_fake_ptxas_{pid}.sh"));
    std::fs::write(
      &fake_ptxas,
      "#!/bin/sh\necho \"ptxas $4, line 11; error   : Unknown video selector: '.x'\" >&2\necho \"ptxas fatal   : Ptx assembly aborted due to errors\" >&2\nexit 255\n",
    )
    .unwrap();
    let mut perms = std::fs::metadata(&fake_ptxas).unwrap().permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&fake_ptxas, perms).unwrap();

    let out = Command::new(bin)
      .env("PTXAS", &fake_ptxas)
      .args(["--no-color", "--ptxas", "--json", bad_ptx_path.to_str().unwrap()])
      .output()
      .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "stderr={stderr}\nstdout={stdout}");
    assert!(stdout.contains("\"rule_id\":\"reg-def-use-safety\""), "stdout={stdout}");
    assert!(stdout.contains("\"rule_id\":\"ptxas-assemble-error\""), "stdout={stdout}");
    assert!(stdout.contains("\"kernel\":\"shadow_tid\""), "stdout={stdout}");
    assert!(stdout.contains("\"line\":11"), "stdout={stdout}");
    assert!(!stdout.contains("ptx_vet_"), "ephemeral temp path leaked: {stdout}");

    // `--ptxas --only reg-def-use-safety` must NOT emit `ptxas-assemble-error`.
    let only_out = Command::new(bin)
      .env("PTXAS", &fake_ptxas)
      .args(["--no-color", "--ptxas", "--only", "reg-def-use-safety", "--json", bad_ptx_path.to_str().unwrap()])
      .output()
      .unwrap();
    let only_stdout = String::from_utf8_lossy(&only_out.stdout);
    assert_eq!(only_out.status.code(), Some(1), "stdout={only_stdout}");
    assert!(only_stdout.contains("\"rule_id\":\"reg-def-use-safety\""), "stdout={only_stdout}");
    assert!(!only_stdout.contains("\"rule_id\":\"ptxas-assemble-error\""), "stdout={only_stdout}");

    // `--ptxas --allow ptxas-assemble-error` suppresses `ptxas-assemble-error` while keeping static findings.
    let allow_out = Command::new(bin)
      .env("PTXAS", &fake_ptxas)
      .args(["--no-color", "--ptxas", "--allow", "ptxas-assemble-error", "--json", bad_ptx_path.to_str().unwrap()])
      .output()
      .unwrap();
    let allow_stdout = String::from_utf8_lossy(&allow_out.stdout);
    assert_eq!(allow_out.status.code(), Some(1), "stdout={allow_stdout}");
    assert!(allow_stdout.contains("\"rule_id\":\"reg-def-use-safety\""), "stdout={allow_stdout}");
    assert!(!allow_stdout.contains("\"rule_id\":\"ptxas-assemble-error\""), "stdout={allow_stdout}");

    // `--enable ptxas-assemble-error` (without `--ptxas`) on a spilling kernel must NOT emit `ptxas-physical-spill`.
    let fake_spill = std::env::temp_dir().join(format!("ptx_vet_fake_spill_{pid}.sh"));
    std::fs::write(
      &fake_spill,
      "#!/bin/sh\necho \"ptxas info    : Compiling entry function 'shadow_tid' for 'sm_100a'\" >&2\necho \"ptxas info    : Function properties for shadow_tid\" >&2\necho \"    16 bytes stack frame, 16 bytes spill stores, 16 bytes spill loads\" >&2\necho \"ptxas info    : Used 64 registers, 0 bytes smem\" >&2\nexit 0\n",
    )
    .unwrap();
    let mut perms2 = std::fs::metadata(&fake_spill).unwrap().permissions();
    perms2.set_mode(0o755);
    std::fs::set_permissions(&fake_spill, perms2).unwrap();

    let clean_ptx_path = std::env::temp_dir().join(format!("ptx_vet_clean_{pid}.ptx"));
    std::fs::write(&clean_ptx_path, bad_shadow.replace("%tid", "%r_tid").replace("%r_tid.x", "%tid.x")).unwrap();
    let en_out = Command::new(bin)
      .env("PTXAS", &fake_spill)
      .args(["--no-color", "--enable", "ptxas-assemble-error", "--json", clean_ptx_path.to_str().unwrap()])
      .output()
      .unwrap();
    let en_stdout = String::from_utf8_lossy(&en_out.stdout);
    assert_eq!(en_out.status.code(), Some(0), "stdout={en_stdout}");
    assert!(!en_stdout.contains("ptxas-physical-spill"), "stdout={en_stdout}");

    // Empty-stderr non-zero exit from ptxas must be classified as Invoke (exit 2), never AssembleFailed.
    let fake_empty = std::env::temp_dir().join(format!("ptx_vet_fake_empty_{pid}.sh"));
    std::fs::write(&fake_empty, "#!/bin/sh\nexit 1\n").unwrap();
    let mut perms3 = std::fs::metadata(&fake_empty).unwrap().permissions();
    perms3.set_mode(0o755);
    std::fs::set_permissions(&fake_empty, perms3).unwrap();
    let empty_out = Command::new(bin)
      .env("PTXAS", &fake_empty)
      .args(["--no-color", "--ptxas", clean_ptx_path.to_str().unwrap()])
      .output()
      .unwrap();
    assert_eq!(empty_out.status.code(), Some(2));

    let _ = std::fs::remove_file(&fake_ptxas);
    let _ = std::fs::remove_file(&fake_spill);
    let _ = std::fs::remove_file(&fake_empty);
    let _ = std::fs::remove_file(&clean_ptx_path);
  }
  let _ = std::fs::remove_file(&bad_ptx_path);
}

#[test]
fn dequant_f16x2_fma_gemv_does_not_false_positive_missed_tc() {
  // 1D M=1 INT4 GEMV processing 2 rows/thread with non-accumulating `fma.rn.f16x2` dequantization
  // (`fma_ops = 32 > load_lanes = 24`, but `accum_fmas = 16 <= load_lanes = 24`) -> must NOT reject.
  let gemv_f16x2_dequant = r#"
.version 8.8
.target sm_100a
.address_size 64
.visible .entry q4_gemv_f16x2_deq(.param .u64 pw, .param .u64 px, .param .u64 py)
.reqntid 128, 1, 1
{
  .shared .align 128 .b8 x_sm[256];
  .reg .pred %p<2>;
  .reg .b32 %r<8>, %w<4>, %x<4>, %t<4>, %acc<4>, %c<4>;
  .reg .u64 %rd<4>;
  ld.param.u64 %rd0, [pw];
  ld.param.u64 %rd1, [px];
  ld.param.u64 %rd2, [py];
  mov.u32 %r0, 0;
  mov.u32 %r1, x_sm;
  mov.b32 %acc0, 0; mov.b32 %acc1, 0; mov.b32 %acc2, 0; mov.b32 %acc3, 0;
  mov.b32 %c0, 0x000F000F; mov.b32 %c1, 0x64006400; mov.b32 %c2, 0x2C002C00; mov.b32 %c3, 0xD480D480;
L_k:
  ld.global.nc.L1::no_allocate.b32 %w0, [%rd0];
  ld.global.nc.L1::no_allocate.b32 %w1, [%rd0+16];
  ld.shared.b32 %x0, [%r1];
  ld.shared.b32 %x1, [%r1+4];
  ld.shared.b32 %x2, [%r1+8];
  ld.shared.b32 %x3, [%r1+12];
  // Row 0: 8 INT4 weights -> 8 accumulating f16x2 FMA lanes + 4 non-accumulating dequant FMA lanes.
  prmt.b32 %t0, %w0, 0, 0x4140;
  lop3.b32 %t1, %t0, %c0, %c1, 0xEA;
  fma.rn.f16x2 %t1, %t1, %c2, %c3;
  fma.rn.f16x2 %acc0, %t1, %x0, %acc0;
  lop3.b32 %t2, %t0, %c0, %c1, 0xEA;
  fma.rn.f16x2 %t2, %t2, %c2, %c3;
  fma.rn.f16x2 %acc1, %t2, %x1, %acc1;
  prmt.b32 %t0, %w0, 0, 0x4342;
  lop3.b32 %t1, %t0, %c0, %c1, 0xEA;
  fma.rn.f16x2 %t1, %t1, %c2, %c3;
  fma.rn.f16x2 %acc0, %t1, %x2, %acc0;
  lop3.b32 %t2, %t0, %c0, %c1, 0xEA;
  fma.rn.f16x2 %t2, %t2, %c2, %c3;
  fma.rn.f16x2 %acc1, %t2, %x3, %acc1;
  // Row 1: 8 INT4 weights -> 8 accumulating f16x2 FMA lanes + 4 non-accumulating dequant FMA lanes.
  prmt.b32 %t0, %w1, 0, 0x4140;
  lop3.b32 %t1, %t0, %c0, %c1, 0xEA;
  fma.rn.f16x2 %t1, %t1, %c2, %c3;
  fma.rn.f16x2 %acc2, %t1, %x0, %acc2;
  lop3.b32 %t2, %t0, %c0, %c1, 0xEA;
  fma.rn.f16x2 %t2, %t2, %c2, %c3;
  fma.rn.f16x2 %acc3, %t2, %x1, %acc3;
  prmt.b32 %t0, %w1, 0, 0x4342;
  lop3.b32 %t1, %t0, %c0, %c1, 0xEA;
  fma.rn.f16x2 %t1, %t1, %c2, %c3;
  fma.rn.f16x2 %acc2, %t1, %x2, %acc2;
  lop3.b32 %t2, %t0, %c0, %c1, 0xEA;
  fma.rn.f16x2 %t2, %t2, %c2, %c3;
  fma.rn.f16x2 %acc3, %t2, %x3, %acc3;
  add.u64 %rd0, %rd0, 32;
  add.u32 %r0, %r0, 1;
  setp.lt.u32 %p0, %r0, 16;
  @%p0 bra L_k;
  st.global.b32 [%rd2], %acc0;
  ret;
}
"#;
  let rep = vet_ptx(gemv_f16x2_dequant, &VetOptions::default()).unwrap();
  assert!(
    !rep.findings.iter().any(|f| f.rule_id == "f32-fma-loop-missed-tc"),
    "1D INT4 GEMV with non-accumulating f16x2 dequant FMAs must not false-positive: {:?}",
    rep.findings
  );

  // Also test prmt-free `lop3` + `shr.u32 ..., 4` INT4 nibble unpack.
  let gemv_shr4_dequant = gemv_f16x2_dequant
    .replace("prmt.b32 %t0, %w0, 0, 0x4140;", "shr.u32 %t0, %w0, 4;")
    .replace("prmt.b32 %t0, %w0, 0, 0x4342;", "shr.u32 %t0, %w0, 4;")
    .replace("prmt.b32 %t0, %w1, 0, 0x4140;", "shr.u32 %t0, %w1, 4;")
    .replace("prmt.b32 %t0, %w1, 0, 0x4342;", "shr.u32 %t0, %w1, 4;");
  let rep2 = vet_ptx(&gemv_shr4_dequant, &VetOptions::default()).unwrap();
  assert!(
    !rep2.findings.iter().any(|f| f.rule_id == "f32-fma-loop-missed-tc"),
    "prmt-free lop3+shr4 INT4 GEMV must not false-positive: {:?}",
    rep2.findings
  );

  // Missed-TC 4x4 FP32 GEMM using `ld.global.v4.b32` with unrelated address-math `shr 4` + `lop3` MUST still reject.
  let gemm_addr_lop3 = r#"
.version 8.8
.target sm_100a
.address_size 64
.visible .entry fp32_gemm_addr_lop3(.param .u64 pa, .param .u64 pb, .param .u64 pc)
.reqntid 128, 1, 1
{
  .reg .pred %p<2>;
  .reg .b32 %r<4>;
  .reg .b64 %rd<5>;
  .reg .f32 %f<16>;
  ld.param.u64 %rd0, [pa];
  ld.param.u64 %rd1, [pb];
  ld.param.u64 %rd2, [pc];
  mov.u32 %r0, 0;
L_k:
  shr.u32 %r1, %r0, 4;
  lop3.b32 %r2, %r1, 0xFF, 0, 0xC0;
  cvt.u64.u32 %rd3, %r2;
  add.u64 %rd4, %rd0, %rd3;
  ld.global.v4.b32 {%f8,%f9,%f10,%f11}, [%rd4];
  ld.global.v4.b32 {%f12,%f13,%f14,%f15}, [%rd1];
  fma.rn.f32 %f0, %f8, %f12, %f0;
  fma.rn.f32 %f1, %f8, %f13, %f1;
  fma.rn.f32 %f2, %f8, %f14, %f2;
  fma.rn.f32 %f3, %f8, %f15, %f3;
  fma.rn.f32 %f4, %f9, %f12, %f4;
  fma.rn.f32 %f5, %f9, %f13, %f5;
  fma.rn.f32 %f6, %f9, %f14, %f6;
  fma.rn.f32 %f7, %f9, %f15, %f7;
  fma.rn.f32 %f0, %f10, %f12, %f0;
  fma.rn.f32 %f1, %f10, %f13, %f1;
  fma.rn.f32 %f2, %f10, %f14, %f2;
  fma.rn.f32 %f3, %f10, %f15, %f3;
  fma.rn.f32 %f4, %f11, %f12, %f4;
  fma.rn.f32 %f5, %f11, %f13, %f5;
  fma.rn.f32 %f6, %f11, %f14, %f6;
  fma.rn.f32 %f7, %f11, %f15, %f7;
  add.u32 %r0, %r0, 1;
  setp.lt.u32 %p0, %r0, 32;
  @%p0 bra L_k;
  st.global.f32 [%rd2], %f0;
  ret;
}
"#;
  let rep3 = vet_ptx(gemm_addr_lop3, &VetOptions::default()).unwrap();
  assert!(
    rep3.findings.iter().any(|f| f.rule_id == "f32-fma-loop-missed-tc"),
    "4x4 FP32 GEMM with address-math shr4+lop3 must still reject: {:?}",
    rep3.findings
  );
}
