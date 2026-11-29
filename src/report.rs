use std::fmt::Write as _;

use crate::ir::PtxModule;
use crate::ptxas::PtxasKernelStats;
use crate::rules::{Finding, Severity};

#[derive(Debug, Clone)]
pub struct KernelSummary {
  pub name: String,
  pub is_entry: bool,
  pub instructions: usize,
  pub basic_blocks: usize,
  pub loops: usize,
  pub max_loop_depth: u32,
  pub virtual_32bit_regs: u32,
  pub max_live_32bit_regs: u32,
  pub shared_bytes: u64,
  pub local_bytes: u64,
  pub has_tensor_core: bool,
  pub has_tma: bool,
  pub has_cp_async: bool,
  pub ptxas: Option<PtxasKernelStats>,
}

#[derive(Debug, Clone)]
pub struct VetReport {
  pub target: String,
  pub gpu_gen: String,
  pub ptx_version: Option<(u32, u32)>,
  pub checked_kernels: usize,
  pub kernels: Vec<KernelSummary>,
  pub findings: Vec<Finding>,
}

impl VetReport {
  pub fn from_module(
    module: &PtxModule<'_>,
    target: String,
    gpu_gen: String,
    checked_kernels: usize,
    findings: Vec<Finding>,
  ) -> Self {
    let kernels = module
      .kernels
      .iter()
      .map(|k| KernelSummary {
        name: k.name.to_string(),
        is_entry: k.is_entry,
        instructions: k.instructions.len(),
        basic_blocks: k.blocks.len(),
        loops: k.loops.len(),
        max_loop_depth: k.caps.max_loop_depth,
        virtual_32bit_regs: k.regs.virtual_32bit_slots(),
        max_live_32bit_regs: k.max_live_32bit_regs,
        shared_bytes: k.shared_bytes.saturating_add(module.global_shared_bytes),
        local_bytes: k.local_decls.iter().fold(0u64, |acc, d| acc.saturating_add(d.bytes)),
        has_tensor_core: k.caps.has_any_tensor_core(),
        has_tma: k.caps.has_tma,
        has_cp_async: k.caps.has_cp_async,
        ptxas: None,
      })
      .collect();
    Self { target, gpu_gen, ptx_version: module.version, checked_kernels, kernels, findings }
  }

  pub fn attach_ptxas(&mut self, stats: Vec<PtxasKernelStats>) {
    for st in stats {
      if let Some(k) = self.kernels.iter_mut().find(|k| k.name == st.name) {
        k.ptxas = Some(st);
      }
    }
  }

  pub fn reject_count(&self) -> usize {
    self.findings.iter().filter(|f| f.severity == Severity::Reject).count()
  }

  pub fn warn_count(&self) -> usize {
    self.findings.iter().filter(|f| f.severity == Severity::Warn).count()
  }

  pub fn is_rejected(&self, deny_warnings: bool) -> bool {
    self.reject_count() > 0 || (deny_warnings && self.warn_count() > 0)
  }

  pub fn format_pretty(&self, use_color: bool, deny_warnings: bool) -> String {
    let (red, yellow, green, cyan, dim, bold, reset) = if use_color {
      ("\x1b[31m", "\x1b[33m", "\x1b[32m", "\x1b[36m", "\x1b[2m", "\x1b[1m", "\x1b[0m")
    } else {
      ("", "", "", "", "", "", "")
    };

    let mut out = String::with_capacity(256 + self.kernels.len() * 128 + self.findings.len() * 256);
    let _ = write!(out, "{bold}ptx-vet{reset} target={cyan}{}{reset} ({}) ptx=", self.target, self.gpu_gen);
    match self.ptx_version {
      Some((a, b)) => {
        let _ = write!(out, "{a}.{b}");
      }
      None => out.push('?'),
    }
    let _ = writeln!(out, " kernels={}", self.kernels.len());

    for k in &self.kernels {
      let tag = if k.is_entry { "entry" } else { "func" };
      let _ = write!(
        out,
        "  {dim}[{tag}] {} | {} insts, {} BBs, {} loop(s) (max depth {}), {} live/{} vregs, {}B smem, {}B local | tc={} tma={} cp_async={}",
        k.name,
        k.instructions,
        k.basic_blocks,
        k.loops,
        k.max_loop_depth,
        k.max_live_32bit_regs,
        k.virtual_32bit_regs,
        k.shared_bytes,
        k.local_bytes,
        if k.has_tensor_core { "yes" } else { "no" },
        if k.has_tma { "yes" } else { "no" },
        if k.has_cp_async { "yes" } else { "no" },
      );
      if let Some(p) = &k.ptxas {
        let cta_unit = if p.active_ctas_per_sm == 1 { "CTA" } else { "CTAs" };
        let _ = write!(out, " | ptxas: {}r, {}B/{}B spill, {}B", p.registers, p.spill_stores, p.spill_loads, p.smem_bytes);
        if p.dyn_smem_bytes > 0 {
          let _ = write!(out, "+{}B dyn", p.dyn_smem_bytes);
        } else if p.has_dynamic_smem {
          out.push_str("+dyn");
        }
        let _ = write!(out, " smem, {} {cta_unit}/SM ({}% occ)", p.active_ctas_per_sm, p.occupancy_pct);
      }
      let _ = writeln!(out, "{reset}");
    }

    let skipped_funcs = self.kernels.len().saturating_sub(self.checked_kernels);
    if self.findings.is_empty() {
      if self.checked_kernels == 0 && !self.kernels.is_empty() {
        let _ = writeln!(
          out,
          "\n{dim}note: 0 .entry kernels checked ({} .func body/bodies skipped; pass --check-funcs to inspect){reset}",
          self.kernels.len()
        );
      } else if skipped_funcs > 0 {
        let _ = writeln!(
          out,
          "\n{dim}note: {skipped_funcs} .func body/bodies skipped (pass --check-funcs to inspect){reset}"
        );
      }
      let _ = writeln!(out, "\n{green}{bold}PASS{reset}: 0 rejections, 0 warnings");
      return out;
    }

    if skipped_funcs > 0 {
      let _ = writeln!(
        out,
        "\n{dim}note: {skipped_funcs} .func body/bodies skipped (pass --check-funcs to inspect){reset}"
      );
    }
    out.push('\n');
    for f in &self.findings {
      let (sev_color, sev_label) = match f.severity {
        Severity::Reject => (red, "REJECT"),
        Severity::Warn => (yellow, "WARN"),
      };
      let _ = write!(out, "{sev_color}{bold}{sev_label}{reset}[{bold}{}{reset}] {}:{}", f.rule_id, f.kernel, f.line);
      if f.count > 1 {
        let _ = write!(out, " (x{})", f.count);
      }
      let _ = writeln!(out, " (loop_depth={})", f.loop_depth);
      let _ = writeln!(out, "  {dim}inst:{reset} {}", f.instruction);
      let _ = writeln!(out, "  {dim}why :{reset} {}", f.why_slow);
      let _ = writeln!(out, "  {dim}fix :{reset} {}\n", f.mgpu_fix);
    }

    if self.is_rejected(deny_warnings) {
      let _ = write!(out, "{red}{bold}REJECTED{reset}");
    } else {
      let _ = write!(out, "{green}{bold}PASSED (with warnings){reset}");
    }
    let _ = writeln!(out, ": {} rejection(s), {} warning(s)", self.reject_count(), self.warn_count());
    out
  }

  pub fn to_json(&self, deny_warnings: bool) -> String {
    let mut s = String::with_capacity(256 + self.kernels.len() * 256 + self.findings.len() * 384);
    self.write_json(&mut s, deny_warnings);
    s
  }

  pub fn write_json(&self, s: &mut String, deny_warnings: bool) {
    let _ = write!(s, "{{\"rejected\":{},\"target\":", self.is_rejected(deny_warnings));
    json_escape_into(s, &self.target);
    s.push_str(",\"gpu_gen\":");
    json_escape_into(s, &self.gpu_gen);
    match self.ptx_version {
      Some((a, b)) => {
        let _ = write!(s, ",\"ptx_version\":\"{a}.{b}\"");
      }
      None => s.push_str(",\"ptx_version\":null"),
    }
    let _ = write!(
      s,
      ",\"reject_count\":{},\"warn_count\":{},\"checked_kernels\":{},\"kernels\":[",
      self.reject_count(),
      self.warn_count(),
      self.checked_kernels
    );
    for (i, k) in self.kernels.iter().enumerate() {
      if i > 0 {
        s.push(',');
      }
      s.push_str("{\"name\":");
      json_escape_into(s, &k.name);
      let _ = write!(
        s,
        ",\"is_entry\":{},\"instructions\":{},\"basic_blocks\":{},\"loops\":{},\"max_loop_depth\":{},\"virtual_32bit_regs\":{},\"max_live_32bit_regs\":{},\"shared_bytes\":{},\"local_bytes\":{},\"has_tensor_core\":{},\"has_tma\":{},\"has_cp_async\":{},\"ptxas\":",
        k.is_entry,
        k.instructions,
        k.basic_blocks,
        k.loops,
        k.max_loop_depth,
        k.virtual_32bit_regs,
        k.max_live_32bit_regs,
        k.shared_bytes,
        k.local_bytes,
        k.has_tensor_core,
        k.has_tma,
        k.has_cp_async
      );
      match &k.ptxas {
        Some(p) => s.push_str(&p.to_json()),
        None => s.push_str("null"),
      }
      s.push('}');
    }
    s.push_str("],\"findings\":[");
    for (i, f) in self.findings.iter().enumerate() {
      if i > 0 {
        s.push(',');
      }
      s.push_str("{\"rule_id\":");
      json_escape_into(s, &f.rule_id);
      s.push_str(",\"severity\":");
      json_escape_into(s, f.severity.as_str());
      s.push_str(",\"kernel\":");
      json_escape_into(s, &f.kernel);
      let _ = write!(s, ",\"line\":{},\"loop_depth\":{},\"instruction\":", f.line, f.loop_depth);
      json_escape_into(s, &f.instruction);
      let _ = write!(s, ",\"count\":{},\"why_slow\":", f.count);
      json_escape_into(s, &f.why_slow);
      s.push_str(",\"mgpu_fix\":");
      json_escape_into(s, &f.mgpu_fix);
      s.push('}');
    }
    s.push_str("]}");
  }
}

pub fn json_escape_into(out: &mut String, v: &str) {
  out.push('"');
  let mut last = 0usize;
  for (idx, b) in v.bytes().enumerate() {
    let esc = match b {
      b'"' => Some("\\\""),
      b'\\' => Some("\\\\"),
      b'\n' => Some("\\n"),
      b'\r' => Some("\\r"),
      b'\t' => Some("\\t"),
      0..=0x1F => None,
      _ => continue,
    };
    if idx > last {
      out.push_str(&v[last..idx]);
    }
    if let Some(s) = esc {
      out.push_str(s);
    } else {
      let _ = write!(out, "\\u{:04x}", b);
    }
    last = idx + 1;
  }
  if last < v.len() {
    out.push_str(&v[last..]);
  }
  out.push('"');
}

pub fn json_escape(v: &str) -> String {
  let mut out = String::with_capacity(v.len() + 2);
  json_escape_into(&mut out, v);
  out
}
