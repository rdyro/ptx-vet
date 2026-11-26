use std::fs;
use std::path::PathBuf;

use ptx_vet::{vet_ptx, VetOptions};

fn example_ptx(name: &str) -> String {
  let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples").join("ptx").join(name);
  fs::read_to_string(&path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
}

#[test]
fn passing_ptx_examples_have_zero_findings() {
  for file in [
    "pass_hopper_wgmma_tma.ptx",
    "pass_blackwell_tcgen05_tma.ptx",
    "pass_rubin_tcgen06.ptx",
  ] {
    let report = vet_ptx(&example_ptx(file), &VetOptions::default()).unwrap();
    assert!(
      report.findings.is_empty(),
      "expected {file} to pass cleanly, got: {:?}",
      report.findings
    );
  }
}

#[test]
fn failing_ptx_examples_reject_with_expected_rules() {
  let cases: &[(&str, &[&str])] = &[
    (
      "fail_scalar_smem_and_spill.ptx",
      &["local-mem-spill", "scalar-smem-for-mma", "narrow-smem-store", "int-divrem-in-loop"],
    ),
    (
      "fail_unpipelined_hopper_wgmma.ptx",
      &["unpipelined-async-wait", "hot-loop-layout-relayout", "accidental-fp64"],
    ),
    (
      "fail_manual_staging_and_atomics.ptx",
      &[
        "manual-gmem-to-smem-staging",
        "narrow-gmem-in-loop",
        "serializing-atomics-in-loop",
        "unapprox-fp32-in-loop",
      ],
    ),
  ];

  for (file, expected) in cases {
    let report = vet_ptx(&example_ptx(file), &VetOptions::default()).unwrap();
    assert!(report.is_rejected(false), "expected {file} to be rejected");
    let found: Vec<&str> = report.findings.iter().map(|f| f.rule_id.as_str()).collect();
    for rule in *expected {
      assert!(found.contains(rule), "{file}: expected rule '{rule}', got {:?}", found);
    }
  }
}
