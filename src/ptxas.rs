//! Optional `ptxas -v` ground-truth physical resource, spill, and SM occupancy analyzer.
//!
//! Invoked only when explicitly requested (`--ptxas` CLI flag or `ptxas=True` in Python).
//! Surfaces exact physical registers, real local spill bytes (including `ptxas` CSE spills
//! invisible to virtual PTX liveness), SMEM bytes, and achieved SM occupancy percentage.

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::ir::{Arch, GpuGen};
use crate::report::json_escape;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone)]
pub struct PtxasKernelStats {
  pub name: String,
  pub registers: u32,
  pub spill_stores: u32,
  pub spill_loads: u32,
  pub smem_bytes: u64,
  pub cmem_bytes: u64,
  pub occupancy_pct: u32,
}

impl PtxasKernelStats {
  pub fn to_json(&self) -> String {
    format!(
      "{{\"name\":{},\"registers\":{},\"spill_stores\":{},\"spill_loads\":{},\"smem_bytes\":{},\"cmem_bytes\":{},\"occupancy_pct\":{}}}",
      json_escape(&self.name),
      self.registers,
      self.spill_stores,
      self.spill_loads,
      self.smem_bytes,
      self.cmem_bytes,
      self.occupancy_pct
    )
  }
}

struct TempFileGuard(PathBuf);
impl Drop for TempFileGuard {
  fn drop(&mut self) {
    let _ = std::fs::remove_file(&self.0);
  }
}

fn find_ptxas() -> PathBuf {
  if let Ok(p) = std::env::var("PTXAS") {
    if !p.trim().is_empty() {
      return PathBuf::from(p);
    }
  }
  for candidate in ["/usr/local/cuda/bin/ptxas", "ptxas"] {
    let path = PathBuf::from(candidate);
    if candidate == "ptxas" || path.exists() {
      return path;
    }
  }
  PathBuf::from("ptxas")
}

/// Exact SM max-threads and register-granularity occupancy estimate for a given target `Arch`.
pub fn estimate_occupancy_pct(arch: Arch, regs_per_thread: u32, threads_per_cta: u32, smem_bytes: u64) -> u32 {
  let max_threads_per_sm: u32 = match arch.gen() {
    GpuGen::Turing => 1024,
    GpuGen::Ada | GpuGen::BlackwellConsumer => 1536,
    GpuGen::Ampere if arch.sm != 80 && arch.sm != 87 => 1536,
    _ => 2048,
  };
  let max_ctas_per_sm: u32 = match arch.gen() {
    GpuGen::Turing => 16,
    GpuGen::Ada | GpuGen::BlackwellConsumer => 24,
    _ => 32,
  };
  let cta_threads = threads_per_cta.clamp(32, 1024);
  let warps_per_cta = cta_threads.div_ceil(32);
  let max_warps_per_sm = max_threads_per_sm / 32;

  // Register limit: 65536 32-bit regs/SM, 256-reg/warp (8-reg/thread) allocation granularity.
  let regs_aligned = regs_per_thread.max(1).div_ceil(8) * 8;
  let regs_per_cta = regs_aligned.saturating_mul(warps_per_cta * 32);
  let by_regs = 65536u32.checked_div(regs_per_cta).unwrap_or(max_ctas_per_sm);
  let by_threads = max_warps_per_sm / warps_per_cta.max(1);
  let by_smem = arch
    .max_smem_bytes()
    .checked_div(smem_bytes)
    .map_or(max_ctas_per_sm, |v| v.min(u64::from(max_ctas_per_sm)) as u32);
  let active_ctas = by_regs.min(by_threads).min(by_smem).min(max_ctas_per_sm);
  let active_warps = active_ctas.saturating_mul(warps_per_cta).min(max_warps_per_sm);
  ((active_warps * 100) / max_warps_per_sm.max(1)).min(100)
}

/// Parse `ptxas -v` stderr lines into per-entry `PtxasKernelStats`.
pub fn parse_ptxas_stderr(stderr: &str, arch: Arch, kernel_threads: &[(String, u32)]) -> Vec<PtxasKernelStats> {
  let mut out: Vec<PtxasKernelStats> = Vec::new();
  let mut cur: Option<PtxasKernelStats> = None;

  let flush = |cur: &mut Option<PtxasKernelStats>, out: &mut Vec<PtxasKernelStats>| {
    if let Some(mut st) = cur.take() {
      let threads = kernel_threads
        .iter()
        .find(|(n, _)| n == &st.name)
        .map_or(256, |&(_, t)| t);
      st.occupancy_pct = estimate_occupancy_pct(arch, st.registers, threads, st.smem_bytes);
      out.push(st);
    }
  };

  for line in stderr.lines() {
    if let Some(rest) = line.split("Compiling entry function '").nth(1) {
      flush(&mut cur, &mut out);
      if let Some(name) = rest.split('\'').next() {
        cur = Some(PtxasKernelStats {
          name: name.to_string(),
          registers: 0,
          spill_stores: 0,
          spill_loads: 0,
          smem_bytes: 0,
          cmem_bytes: 0,
          occupancy_pct: 0,
        });
      }
      continue;
    }
    let Some(st) = cur.as_mut() else {
      continue;
    };
    if let Some(val) = extract_u32_before(line, " bytes spill stores") {
      st.spill_stores = st.spill_stores.saturating_add(val);
    }
    if let Some(val) = extract_u32_before(line, " bytes spill loads") {
      st.spill_loads = st.spill_loads.saturating_add(val);
    }
    if let Some(val) = extract_u32_after(line, "Used ") {
      if line.contains(" registers") {
        st.registers = val;
      }
    }
    if let Some(val) = extract_u64_before(line, " bytes smem") {
      st.smem_bytes = st.smem_bytes.saturating_add(val);
    }
    if let Some(val) = extract_u64_before(line, " bytes cmem[0]") {
      st.cmem_bytes = st.cmem_bytes.saturating_add(val);
    }
  }
  flush(&mut cur, &mut out);
  out
}

fn extract_u32_after(line: &str, prefix: &str) -> Option<u32> {
  let (_, rest) = line.split_once(prefix)?;
  let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
  digits.parse().ok()
}

fn extract_u32_before(line: &str, suffix: &str) -> Option<u32> {
  extract_u64_before(line, suffix).and_then(|v| u32::try_from(v).ok())
}

fn extract_u64_before(line: &str, suffix: &str) -> Option<u64> {
  let (before, _) = line.split_once(suffix)?;
  let digits: String = before
    .trim_end()
    .chars()
    .rev()
    .take_while(|c| c.is_ascii_digit())
    .collect::<String>()
    .chars()
    .rev()
    .collect();
  digits.parse().ok()
}

/// Assemble `src` with `ptxas -v -arch=<arch> -o /dev/null` and return exact physical stats per entry.
pub fn run_ptxas_check(
  src: &str,
  arch: Arch,
  kernel_threads: &[(String, u32)],
) -> Result<Vec<PtxasKernelStats>, String> {
  let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
  let tmp_ptx = std::env::temp_dir().join(format!("ptx_vet_ptxas_{}_{}.ptx", std::process::id(), id));
  let tmp_cubin = std::env::temp_dir().join(format!("ptx_vet_ptxas_{}_{}.cubin", std::process::id(), id));
  std::fs::write(&tmp_ptx, src).map_err(|e| format!("failed to write temp PTX for ptxas: {e}"))?;
  let _guard_ptx = TempFileGuard(tmp_ptx.clone());
  let _guard_cubin = TempFileGuard(tmp_cubin.clone());

  let ptxas_bin = find_ptxas();
  let output = Command::new(&ptxas_bin)
    .args(["-v", "-O3", &format!("-arch={}", arch.label())])
    .arg(&tmp_ptx)
    .arg("-o")
    .arg(&tmp_cubin)
    .output()
    .map_err(|e| format!("failed to invoke '{}': {e}", ptxas_bin.display()))?;

  let stderr = String::from_utf8_lossy(&output.stderr);
  if !output.status.success() {
    let first_err = stderr
      .lines()
      .find(|l| l.contains("error") || l.contains("fatal"))
      .unwrap_or(stderr.trim());
    return Err(format!("ptxas assembly failed ({}): {}", arch.label(), first_err));
  }
  Ok(parse_ptxas_stderr(&stderr, arch, kernel_threads))
}
