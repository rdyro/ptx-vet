//! Optional `ptxas -v` ground-truth physical resource, spill, and SM occupancy analyzer.
//!
//! Invoked when explicitly requested (`--ptxas` CLI flag, `ptxas=True` in Python, or
//! `--enable`/`--only ptxas-physical-spill`). Surfaces exact physical registers, real local spill
//! bytes (including `ptxas` CSE spills invisible to virtual PTX liveness), SMEM bytes, and
//! achieved SM occupancy percentage.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::ir::{Arch, GpuGen};
use crate::report::json_escape;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PtxasError {
  /// Failed to create temp file, invoke `ptxas`, or target an unsupported `--arch` for this CUDA toolkit.
  Invoke(String),
  /// `ptxas` ran and rejected the PTX input.
  AssembleFailed { arch: String, line: usize, detail: String },
}

impl std::fmt::Display for PtxasError {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    match self {
      Self::Invoke(msg) => f.write_str(msg),
      Self::AssembleFailed { arch, detail, .. } => write!(f, "ptxas assembly failed ({arch}): {detail}"),
    }
  }
}

#[derive(Debug, Clone)]
pub struct PtxasKernelStats {
  pub name: String,
  pub registers: u32,
  pub barriers: u32,
  pub spill_stores: u32,
  pub spill_loads: u32,
  pub smem_bytes: u64,
  pub dyn_smem_bytes: u64,
  pub has_dynamic_smem: bool,
  pub cmem_bytes: u64,
  pub active_ctas_per_sm: u32,
  pub occupancy_pct: u32,
}

impl PtxasKernelStats {
  /// Apply dynamic SMEM bytes (from `--dyn-smem` or `// @dyn_smem`) and recompute occupancy.
  pub fn apply_dyn_smem(&mut self, arch: Arch, threads_per_cta: u32, dyn_smem_bytes: u64) {
    self.dyn_smem_bytes = dyn_smem_bytes;
    let total = self.smem_bytes.saturating_add(dyn_smem_bytes);
    let (ctas, occ) =
      estimate_occupancy_with_barriers(arch, self.registers, threads_per_cta, total, self.barriers);
    self.active_ctas_per_sm = ctas;
    self.occupancy_pct = occ;
  }

  pub fn to_json(&self) -> String {
    format!(
      "{{\"name\":{},\"registers\":{},\"barriers\":{},\"spill_stores\":{},\"spill_loads\":{},\"smem_bytes\":{},\"dyn_smem_bytes\":{},\"has_dynamic_smem\":{},\"cmem_bytes\":{},\"active_ctas_per_sm\":{},\"occupancy_pct\":{}}}",
      json_escape(&self.name),
      self.registers,
      self.barriers,
      self.spill_stores,
      self.spill_loads,
      self.smem_bytes,
      self.dyn_smem_bytes,
      self.has_dynamic_smem,
      self.cmem_bytes,
      self.active_ctas_per_sm,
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
  let bin_name = if cfg!(windows) { "ptxas.exe" } else { "ptxas" };
  if let Some(path_var) = std::env::var_os("PATH") {
    for dir in std::env::split_paths(&path_var) {
      let cand = dir.join(bin_name);
      if cand.is_file() {
        return cand;
      }
    }
  }
  if let Ok(cuda_path) = std::env::var("CUDA_PATH") {
    let cand = PathBuf::from(cuda_path).join("bin").join(bin_name);
    if cand.is_file() {
      return cand;
    }
  }
  let cuda_default = PathBuf::from("/usr/local/cuda/bin/ptxas");
  if cuda_default.is_file() {
    return cuda_default;
  }
  PathBuf::from(bin_name)
}

/// Hardware-accurate SM occupancy returning `(active_ctas_per_sm, occupancy_pct)`, modeling
/// 4-SMSP register partitioning (16,384 regs/SMSP, 8-reg/thread warp allocation granularity),
/// per-arch max threads/CTAs, SMEM allocation granularity, and optional hardware barriers.
pub fn estimate_occupancy_with_barriers(
  arch: Arch,
  regs_per_thread: u32,
  threads_per_cta: u32,
  smem_bytes: u64,
  barriers: u32,
) -> (u32, u32) {
  if threads_per_cta > 1024 || regs_per_thread > 256 {
    return (0, 0);
  }
  let max_threads_per_sm: u32 = match arch.gen() {
    GpuGen::Turing => 1024,
    GpuGen::Ampere if arch.sm != 80 => 1536,
    GpuGen::Ada | GpuGen::BlackwellConsumer => 1536,
    _ => 2048,
  };
  let max_ctas_per_sm: u32 = match arch.gen() {
    GpuGen::Turing => 16,
    GpuGen::Ampere if arch.sm != 80 => 16,
    GpuGen::Ada | GpuGen::BlackwellConsumer => 24,
    GpuGen::BlackwellDc if matches!(arch.sm, 101 | 110) => 24,
    _ => 32,
  };
  let cta_threads = threads_per_cta.clamp(32, 1024);
  let warps_per_cta = cta_threads.div_ceil(32);
  let max_warps_per_sm = max_threads_per_sm / 32;

  // 4 warp-scheduler sub-partitions (SMSPs) per SM, each with 16,384 32-bit registers
  // and 256-register/warp (8-reg/thread) allocation granularity.
  let regs_aligned = regs_per_thread.max(1).div_ceil(8) * 8;
  let regs_per_warp = regs_aligned.saturating_mul(32);
  let max_warps_per_smsp = 16384u32.checked_div(regs_per_warp).unwrap_or(max_warps_per_sm / 4);
  let by_regs = max_warps_per_smsp.saturating_mul(4) / warps_per_cta.max(1);

  let by_threads = max_warps_per_sm / warps_per_cta.max(1);
  // Per CUDA `cuda_occupancy.h`: sm_80+ reserves 1024B/CTA and allocates in 128B chunks (256B on sm_75).
  let (smem_gran, smem_reserved): (u64, u64) = if arch.sm >= 80 { (128, 1024) } else { (256, 0) };
  let smem_aligned = if smem_bytes > 0 || smem_reserved > 0 {
    smem_bytes
      .saturating_add(smem_reserved)
      .div_ceil(smem_gran)
      .saturating_mul(smem_gran)
  } else {
    0
  };
  let by_smem = arch
    .max_smem_bytes()
    .checked_div(smem_aligned)
    .map_or(max_ctas_per_sm, |v| v.min(u64::from(max_ctas_per_sm)) as u32);
  let max_barriers_per_sm: u32 = match arch.gen() {
    GpuGen::Turing | GpuGen::Hopper | GpuGen::Rubin => max_ctas_per_sm * 2,
    GpuGen::Ampere if arch.sm == 80 => max_ctas_per_sm * 2,
    GpuGen::BlackwellDc if arch.sm == 100 => max_ctas_per_sm * 2,
    _ => max_ctas_per_sm,
  };
  let by_barriers = max_barriers_per_sm.checked_div(barriers).unwrap_or(max_ctas_per_sm);

  let active_ctas = by_regs.min(by_threads).min(by_smem).min(by_barriers).min(max_ctas_per_sm);
  let active_warps = active_ctas.saturating_mul(warps_per_cta).min(max_warps_per_sm);
  let occ_pct = ((active_warps * 100) / max_warps_per_sm.max(1)).min(100);
  (active_ctas, occ_pct)
}

/// Hardware-accurate SM occupancy returning `(active_ctas_per_sm, occupancy_pct)`.
pub fn estimate_occupancy(arch: Arch, regs_per_thread: u32, threads_per_cta: u32, smem_bytes: u64) -> (u32, u32) {
  estimate_occupancy_with_barriers(arch, regs_per_thread, threads_per_cta, smem_bytes, 0)
}

/// Hardware-accurate SM occupancy percentage.
pub fn estimate_occupancy_pct(arch: Arch, regs_per_thread: u32, threads_per_cta: u32, smem_bytes: u64) -> u32 {
  estimate_occupancy(arch, regs_per_thread, threads_per_cta, smem_bytes).1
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
      let (ctas, occ) =
        estimate_occupancy_with_barriers(arch, st.registers, threads, st.smem_bytes, st.barriers);
      st.active_ctas_per_sm = ctas;
      st.occupancy_pct = occ;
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
          barriers: 0,
          spill_stores: 0,
          spill_loads: 0,
          smem_bytes: 0,
          dyn_smem_bytes: 0,
          has_dynamic_smem: false,
          cmem_bytes: 0,
          active_ctas_per_sm: 0,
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
    if let Some(val) = extract_u32_before(line, " barrier") {
      st.barriers = st.barriers.max(val);
    }
    if let Some(val) = extract_u64_before(line, " bytes smem") {
      st.smem_bytes = st.smem_bytes.saturating_add(val);
    }
    st.cmem_bytes = st.cmem_bytes.saturating_add(sum_u64_before(line, " bytes cmem["));
  }
  flush(&mut cur, &mut out);
  out
}

fn sum_u64_before(mut line: &str, suffix: &str) -> u64 {
  let mut total = 0u64;
  while let Some((before, after)) = line.split_once(suffix) {
    let digits: String = before
      .trim_end()
      .chars()
      .rev()
      .take_while(|c| c.is_ascii_digit())
      .collect::<String>()
      .chars()
      .rev()
      .collect();
    if let Ok(v) = digits.parse::<u64>() {
      total = total.saturating_add(v);
    }
    line = after;
  }
  total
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

fn create_exclusive_temp_ptx(src: &str) -> Result<(PathBuf, TempFileGuard), String> {
  let nanos = SystemTime::now()
    .duration_since(UNIX_EPOCH)
    .map_or(0, |d| d.as_nanos() as u64);
  let pid = std::process::id();
  let tmp_dir = std::env::temp_dir();
  for _ in 0..16 {
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let path = tmp_dir.join(format!("ptx_vet_{pid}_{nanos:x}_{seq}.ptx"));
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
      use std::os::unix::fs::OpenOptionsExt;
      opts.mode(0o600);
    }
    match opts.open(&path) {
      Ok(mut f) => {
        let guard = TempFileGuard(path.clone());
        f.write_all(src.as_bytes())
          .map_err(|e| format!("failed to write temp PTX for ptxas: {e}"))?;
        return Ok((path, guard));
      }
      Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
      Err(e) => return Err(format!("failed to create temp PTX for ptxas: {e}")),
    }
  }
  Err("failed to allocate unique temp PTX file for ptxas".into())
}

/// Parse a failing `ptxas` stderr into a structured `PtxasError`, stripping ephemeral temp paths.
pub fn parse_ptxas_error(stderr: &str, tmp_path: Option<&std::path::Path>, arch: Arch) -> PtxasError {
  let is_ptxas_err = |l: &str| l.starts_with("ptxas ") && (l.contains("; error") || l.starts_with("ptxas error"));
  let is_ptxas_fatal = |l: &str| l.starts_with("ptxas ") && (l.contains("; fatal") || l.starts_with("ptxas fatal"));
  let err_line = stderr
    .lines()
    .map(str::trim)
    .find(|l| is_ptxas_err(l))
    .or_else(|| stderr.lines().map(str::trim).find(|l| is_ptxas_fatal(l) && !l.contains("aborted due to errors")))
    .or_else(|| stderr.lines().map(str::trim).find(|l| is_ptxas_fatal(l)))
    .or_else(|| {
      stderr
        .lines()
        .map(str::trim)
        .find(|l| !l.starts_with("ptxas info") && !l.starts_with("ptxas warning") && (l.contains("error") || l.contains("fatal")))
    })
    .unwrap_or(stderr.trim());
  let arch_lbl = arch.label();
  let is_invoke_err = err_line.is_empty()
    || !(is_ptxas_err(err_line) || is_ptxas_fatal(err_line))
    || err_line.contains("is not defined for option 'gpu-name'")
    || err_line.contains("Unknown option")
    || err_line.contains("could not be opened")
    || err_line.contains("Cannot open output file");
  if is_invoke_err {
    let msg = if err_line.is_empty() {
      format!("ptxas invocation failed ({arch_lbl}) with empty stderr")
    } else {
      format!("ptxas invocation failed ({arch_lbl}): {err_line}")
    };
    return PtxasError::Invoke(msg);
  }
  let line = extract_u32_after(err_line, ", line ").map_or(0, |n| n as usize);
  let detail = if let Some(p) = tmp_path {
    let tmp_s = p.to_string_lossy();
    if tmp_s.is_empty() {
      err_line.to_string()
    } else {
      err_line
        .replace(&format!("ptxas {tmp_s}, "), "")
        .replace(tmp_s.as_ref(), "<input>")
    }
  } else {
    err_line.to_string()
  };
  PtxasError::AssembleFailed { arch: arch_lbl, line, detail }
}

/// Assemble `src` with `ptxas -v -O3 -arch=<arch> -o /dev/null` and return exact physical stats per entry,
/// distinguishing tool/environment failures (`PtxasError::Invoke`) from PTX assembly rejections
/// (`PtxasError::AssembleFailed`).
pub fn run_ptxas_check_detailed(
  src: &str,
  arch: Arch,
  kernel_threads: &[(String, u32)],
) -> Result<Vec<PtxasKernelStats>, PtxasError> {
  let (tmp_ptx, _guard_ptx) = create_exclusive_temp_ptx(src).map_err(PtxasError::Invoke)?;
  let out_target = if cfg!(unix) { PathBuf::from("/dev/null") } else { tmp_ptx.with_extension("cubin") };
  let _guard_out = if cfg!(unix) { None } else { Some(TempFileGuard(out_target.clone())) };

  let ptxas_bin = find_ptxas();
  let output = Command::new(&ptxas_bin)
    .args(["-v", "-O3", &format!("-arch={}", arch.label())])
    .arg(&tmp_ptx)
    .arg("-o")
    .arg(&out_target)
    .output()
    .map_err(|e| PtxasError::Invoke(format!("failed to invoke '{}': {e}", ptxas_bin.display())))?;

  let stderr = String::from_utf8_lossy(&output.stderr);
  if !output.status.success() {
    if output.status.code().is_none() || stderr.trim().is_empty() {
      return Err(PtxasError::Invoke(format!(
        "'{}' terminated abnormally ({}): {}",
        ptxas_bin.display(),
        output.status,
        stderr.trim()
      )));
    }
    return Err(parse_ptxas_error(&stderr, Some(&tmp_ptx), arch));
  }
  Ok(parse_ptxas_stderr(&stderr, arch, kernel_threads))
}

/// Assemble `src` with `ptxas -v -O3 -arch=<arch> -o /dev/null` and return exact physical stats per entry.
pub fn run_ptxas_check(
  src: &str,
  arch: Arch,
  kernel_threads: &[(String, u32)],
) -> Result<Vec<PtxasKernelStats>, String> {
  run_ptxas_check_detailed(src, arch, kernel_threads).map_err(|e| e.to_string())
}
