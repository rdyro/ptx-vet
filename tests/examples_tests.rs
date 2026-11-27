use std::fs;
use std::path::PathBuf;

use ptx_vet::rules::{Profile, Severity};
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

  let mut sci_opts = VetOptions { profile: Profile::Scientific, ..VetOptions::default() };
  sci_opts.enable_rules.insert("legacy-mma-on-hopper-plus".into());
  let sci_rep = vet_ptx(&example_ptx("pass_subtle_fp64_mma_scientific.ptx"), &sci_opts).unwrap();
  assert!(
    sci_rep.findings.is_empty(),
    "expected FP64 DMMA scientific example to pass cleanly even with legacy-mma enabled, got: {:?}",
    sci_rep.findings
  );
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
    let rejected: Vec<&str> = report
      .findings
      .iter()
      .filter(|f| f.severity == Severity::Reject)
      .map(|f| f.rule_id.as_str())
      .collect();
    for rule in *expected {
      assert!(
        rejected.contains(rule),
        "{file}: expected Reject rule '{rule}', got {:?}",
        report.findings
      );
    }
  }
}

#[test]
fn subtle_single_defect_ptx_examples_match_exact_rule_and_severity() {
  let reject_cases: &[(&str, &str)] = &[
    ("fail_subtle_cp_async_ca_16b.ptx", "cp-async-l1-pollution"),
    ("fail_subtle_wgmma_uncommitted_tail.ptx", "wgmma-sync-hazard"),
    ("fail_subtle_tcgen05_missing_wait_ld.ptx", "tcgen05-sync-hazard"),
    ("fail_subtle_masked_manual_staging.ptx", "manual-gmem-to-smem-staging"),
  ];
  for (file, expected_rule) in reject_cases {
    let report = vet_ptx(&example_ptx(file), &VetOptions::default()).unwrap();
    assert_eq!(
      report.findings.len(),
      1,
      "{file}: expected exactly 1 surgical finding, got {:?}",
      report.findings
    );
    assert_eq!(report.findings[0].rule_id, *expected_rule, "{file}: wrong rule");
    assert_eq!(report.findings[0].severity, Severity::Reject, "{file}: expected Reject");
  }

  let warn_cases: &[(&str, &str)] = &[
    ("fail_subtle_wgmma_overfenced.ptx", "wgmma-sync-hazard"),
    ("fail_subtle_div_missing_ftz.ptx", "unapprox-fp32-in-loop"),
  ];
  for (file, expected_rule) in warn_cases {
    let report = vet_ptx(&example_ptx(file), &VetOptions::default()).unwrap();
    assert_eq!(
      report.findings.len(),
      1,
      "{file}: expected exactly 1 surgical warning, got {:?}",
      report.findings
    );
    assert_eq!(report.findings[0].rule_id, *expected_rule, "{file}: wrong rule");
    assert_eq!(report.findings[0].severity, Severity::Warn, "{file}: expected Warn");
    assert!(!report.is_rejected(false), "{file}: should not reject without --deny-warnings");
    assert!(report.is_rejected(true), "{file}: should reject under --deny-warnings");
  }
}
