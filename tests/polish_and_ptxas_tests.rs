use std::path::Path;
use std::process::Command;

use ptx_vet::ir::Arch;
use ptx_vet::ptxas::{estimate_occupancy_pct, parse_ptxas_stderr};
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
  // sm_120a: 1536 threads/SM = 6 CTAs of 256, 32 regs * 256 = 8192 regs/CTA (8 CTAs),
  // 99KB SMEM / 16384B = 6 CTAs -> 6 * 8 = 48 warps = 100% occ.
  assert_eq!(stats[0].occupancy_pct, 100);

  assert_eq!(stats[1].name, "spill_k");
  assert_eq!(stats[1].registers, 40);
  assert_eq!(stats[1].spill_stores, 60);
  assert_eq!(stats[1].spill_loads, 60);
  assert_eq!(stats[1].smem_bytes, 0);
  assert_eq!(stats[1].occupancy_pct, 100);

  let h100 = Arch::parse("sm_90a").unwrap();
  assert_eq!(estimate_occupancy_pct(h100, 64, 256, 0), 50);
  assert_eq!(estimate_occupancy_pct(h100, 128, 256, 0), 25);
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
  let has_ptxas = Path::new("/usr/local/cuda/bin/ptxas").exists()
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
