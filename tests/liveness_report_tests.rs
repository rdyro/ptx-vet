use std::process::Command;

use ptx_vet::ir::Arch;
use ptx_vet::liveness_report::analyze_reg_pressure;
use ptx_vet::parser::parse_ptx;

fn bin() -> &'static str {
  env!("CARGO_BIN_EXE_ptx-vet")
}

#[test]
fn reg_pressure_report_pinpoints_peak_line_groups_loops_and_cliffs() {
  let ptx = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry heatmap_k(.param .u64 p_in, .param .u64 p_out, .param .u32 p_n)
.reqntid 256, 1, 1
{
  .reg .pred %p<2>;
  .reg .u32 %r<8>;
  .reg .u64 %rd<4>;
  .reg .f32 %o<40>;
  ld.param.u64 %rd0, [p_in];
  ld.param.u64 %rd1, [p_out];
  ld.param.u32 %r0, [p_n];
  mov.u32 %r1, 0;
  mov.f32 %o0, 0f00000000;
  mov.f32 %o1, 0f00000000;
  mov.f32 %o2, 0f00000000;
  mov.f32 %o3, 0f00000000;
  mov.f32 %o4, 0f00000000;
  mov.f32 %o5, 0f00000000;
  mov.f32 %o6, 0f00000000;
  mov.f32 %o7, 0f00000000;
L_loop:
  ld.global.v4.f32 {%o8,%o9,%o10,%o11}, [%rd0];
  ld.global.v4.f32 {%o12,%o13,%o14,%o15}, [%rd0+16];
  ld.global.v4.f32 {%o16,%o17,%o18,%o19}, [%rd0+32];
  ld.global.v4.f32 {%o20,%o21,%o22,%o23}, [%rd0+48];
  add.f32 %o0, %o0, %o8;
  add.f32 %o1, %o1, %o9;
  add.f32 %o2, %o2, %o10;
  add.f32 %o3, %o3, %o11;
  add.f32 %o4, %o4, %o12;
  add.f32 %o5, %o5, %o13;
  add.f32 %o6, %o6, %o14;
  add.f32 %o7, %o7, %o15;
  add.f32 %o0, %o0, %o16;
  add.f32 %o1, %o1, %o17;
  add.f32 %o2, %o2, %o18;
  add.f32 %o3, %o3, %o19;
  add.f32 %o4, %o4, %o20;
  add.f32 %o5, %o5, %o21;
  add.f32 %o6, %o6, %o22;
  add.f32 %o7, %o7, %o23;
  add.u64 %rd0, %rd0, 64;
  add.u32 %r1, %r1, 1;
  setp.lt.u32 %p0, %r1, %r0;
  @%p0 bra L_loop;
  st.global.v4.f32 [%rd1], {%o0,%o1,%o2,%o3};
  st.global.v4.f32 [%rd1+16], {%o4,%o5,%o6,%o7};
  ret;
}
"#;
  let module = parse_ptx(ptx).expect("valid PTX");
  let arch = Arch::parse("sm_120a").unwrap();
  let rep = analyze_reg_pressure(&module.kernels[0], arch);

  // Peak happens right after the 4th v4 load (8 accumulators + 16 loaded f32 + 2 u64 ptrs (4 slots) + 2 u32 = 30 slots).
  assert_eq!(rep.peak_live_32bit_regs, 30, "unexpected peak: {:#?}", rep);
  assert!(rep.peak_instruction.contains("ld.global.v4.f32") || rep.peak_instruction.contains("add.f32"));
  assert_eq!(rep.peak_live_groups[0].0, "%o");
  assert_eq!(rep.peak_live_groups[0].1, 24);
  assert_eq!(rep.loops.len(), 1);
  assert_eq!(rep.loops[0].header_label, "L_loop");
  assert_eq!(rep.loops[0].peak_live_regs, 30);
  // Across backedge: %o0..7 (8) + %rd0,%rd1 (4) + %r0,%r1 (2) = 14 slots!
  assert_eq!(rep.loops[0].live_across_backedge_regs, 14);
  // At 30 regs on sm_120a 256T: 6 CTAs/SM = 100% occ, so no further cliff needed.
  assert!(rep.next_cliff.is_none());

  let pretty = rep.format_pretty();
  assert!(pretty.contains("reg-report [heatmap_k]"));
  assert!(pretty.contains("peak live groups: %o=24"));
  assert!(pretty.contains("L_loop"));
  let json = rep.to_json();
  assert!(json.contains("\"peak_live_32bit_regs\":30"));
  assert!(json.contains("\"live_across_backedge_regs\":14"));
}

#[test]
fn reg_pressure_cli_and_occupancy_cliff_hint() {
  let mut ptx = String::from(
    ".version 8.8\n.target sm_120a\n.address_size 64\n\
     .visible .entry cliff_k(.param .u64 p_out)\n.reqntid 256, 1, 1\n{\n\
       .reg .u64 %rd<2>;\n  .reg .f32 %f<70>;\n  ld.param.u64 %rd0, [p_out];\n",
  );
  for i in 0..68 {
    ptx.push_str(&format!("  mov.f32 %f{i}, 0f3f800000;\n"));
  }
  for i in 1..68 {
    ptx.push_str(&format!("  add.f32 %f0, %f0, %f{i};\n"));
  }
  ptx.push_str("  st.global.f32 [%rd0], %f0;\n  ret;\n}\n");

  let module = parse_ptx(&ptx).unwrap();
  let rep = analyze_reg_pressure(&module.kernels[0], Arch::parse("sm_120a").unwrap());
  assert!(rep.peak_live_32bit_regs >= 68);
  // At 70 regs (aligned 72) on sm_120a 256T -> 2 CTAs/SM (33%); saving down to 64 regs reaches 4 CTAs/SM (66%)!
  let cliff = rep.next_cliff.as_ref().expect("should report cliff at <=64 regs");
  assert_eq!(cliff.target_regs, 64);
  assert!(cliff.new_active_ctas_per_sm > rep.est_active_ctas_per_sm);

  // Verify CLI `--reg-report --json` over stdin.
  let mut child = Command::new(bin())
    .args(["--reg-report", "--json", "-"])
    .stdin(std::process::Stdio::piped())
    .stdout(std::process::Stdio::piped())
    .spawn()
    .unwrap();
  use std::io::Write;
  child.stdin.take().unwrap().write_all(ptx.as_bytes()).unwrap();
  let out = child.wait_with_output().unwrap();
  assert!(out.status.success());
  let stdout = String::from_utf8_lossy(&out.stdout);
  assert!(stdout.contains("\"kernel\":\"cliff_k\""));
  assert!(stdout.contains("\"target_regs\":64"));
  // Register-killing lines must show negative delta_regs, and dead predicated defs must not leak backward.
  assert!(rep.line_profile.iter().any(|p| p.delta_regs < 0), "expected negative delta_regs on reg-killing lines");

  let dead_pred = r#"
.version 8.8
.target sm_120a
.address_size 64
.visible .entry dead_pred_k(.param .u64 p_out)
.reqntid 128, 1, 1
{
  .reg .pred %p<2>;
  .reg .u32 %r<4>;
  .reg .u64 %rd<2>;
  ld.param.u64 %rd0, [p_out];
  mov.u32 %r0, %tid.x;
  setp.lt.u32 %p0, %r0, 64;
  @%p0 add.u32 %r1, %r0, 1;
  st.global.u32 [%rd0], %r0;
  ret;
}
"#;
  let m_dp = parse_ptx(dead_pred).unwrap();
  let r_dp = analyze_reg_pressure(&m_dp.kernels[0], Arch::parse("sm_120a").unwrap());
  // %r1 is dead everywhere, so live count at `ld.param` must NOT include %r1 (only %rd0 = 2 slots).
  assert_eq!(r_dp.line_profile[0].live_32bit_regs, 2, "dead predicated def leaked backward: {:?}", r_dp.line_profile);
}
