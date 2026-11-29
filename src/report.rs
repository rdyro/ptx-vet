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

    let mut out = String::new();
    let ver = self
      .ptx_version
      .map_or_else(|| "?".into(), |(a, b)| format!("{a}.{b}"));
    out.push_str(&format!(
      "{bold}ptx-vet{reset} target={cyan}{}{reset} ({}) ptx={ver} kernels={}\n",
      self.target,
      self.gpu_gen,
      self.kernels.len()
    ));

    for k in &self.kernels {
      let tag = if k.is_entry { "entry" } else { "func" };
      let ptxas_suffix = k.ptxas.as_ref().map_or_else(String::new, |p| {
        let cta_unit = if p.active_ctas_per_sm == 1 { "CTA" } else { "CTAs" };
        let dyn_tag = if p.dyn_smem_bytes > 0 {
          format!("+{}B dyn", p.dyn_smem_bytes)
        } else if p.has_dynamic_smem {
          "+dyn".to_string()
        } else {
          String::new()
        };
        format!(
          " | ptxas: {}r, {}B/{}B spill, {}B{dyn_tag} smem, {} {cta_unit}/SM ({}% occ)",
          p.registers, p.spill_stores, p.spill_loads, p.smem_bytes, p.active_ctas_per_sm, p.occupancy_pct
        )
      });
      out.push_str(&format!(
        "  {dim}[{tag}] {} | {} insts, {} BBs, {} loop(s) (max depth {}), {} live/{} vregs, {}B smem, {}B local | tc={} tma={} cp_async={}{ptxas_suffix}{reset}\n",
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
      ));
    }

    let skipped_funcs = self.kernels.len().saturating_sub(self.checked_kernels);
    if self.findings.is_empty() {
      if self.checked_kernels == 0 && !self.kernels.is_empty() {
        out.push_str(&format!(
          "\n{dim}note: 0 .entry kernels checked ({} .func body/bodies skipped; pass --check-funcs to inspect){reset}\n",
          self.kernels.len()
        ));
      } else if skipped_funcs > 0 {
        out.push_str(&format!(
          "\n{dim}note: {skipped_funcs} .func body/bodies skipped (pass --check-funcs to inspect){reset}\n"
        ));
      }
      out.push_str(&format!("\n{green}{bold}PASS{reset}: 0 rejections, 0 warnings\n"));
      return out;
    }

    if skipped_funcs > 0 {
      out.push_str(&format!(
        "\n{dim}note: {skipped_funcs} .func body/bodies skipped (pass --check-funcs to inspect){reset}\n"
      ));
    }
    out.push('\n');
    for f in &self.findings {
      let (sev_color, sev_label) = match f.severity {
        Severity::Reject => (red, "REJECT"),
        Severity::Warn => (yellow, "WARN"),
      };
      let count_note = if f.count > 1 { format!(" (x{})", f.count) } else { String::new() };
      out.push_str(&format!(
        "{sev_color}{bold}{sev_label}{reset}[{bold}{}{reset}] {}:{}{count_note} (loop_depth={})\n",
        f.rule_id, f.kernel, f.line, f.loop_depth
      ));
      out.push_str(&format!("  {dim}inst:{reset} {}\n", f.instruction));
      out.push_str(&format!("  {dim}why :{reset} {}\n", f.why_slow));
      out.push_str(&format!("  {dim}fix :{reset} {}\n\n", f.mgpu_fix));
    }

    let status = if self.is_rejected(deny_warnings) {
      format!("{red}{bold}REJECTED{reset}")
    } else {
      format!("{green}{bold}PASSED (with warnings){reset}")
    };
    out.push_str(&format!(
      "{status}: {} rejection(s), {} warning(s)\n",
      self.reject_count(),
      self.warn_count()
    ));
    out
  }

  pub fn to_json(&self, deny_warnings: bool) -> String {
    let mut s = String::from("{");
    s.push_str(&format!("\"rejected\":{},", self.is_rejected(deny_warnings)));
    s.push_str(&format!("\"target\":{},", json_escape(&self.target)));
    s.push_str(&format!("\"gpu_gen\":{},", json_escape(&self.gpu_gen)));
    match self.ptx_version {
      Some((a, b)) => s.push_str(&format!("\"ptx_version\":\"{a}.{b}\",")),
      None => s.push_str("\"ptx_version\":null,"),
    }
    s.push_str(&format!("\"reject_count\":{},", self.reject_count()));
    s.push_str(&format!("\"warn_count\":{},", self.warn_count()));
    s.push_str(&format!("\"checked_kernels\":{},", self.checked_kernels));
    s.push_str("\"kernels\":[");
    for (i, k) in self.kernels.iter().enumerate() {
      if i > 0 {
        s.push(',');
      }
      let ptxas_json = k.ptxas.as_ref().map_or_else(|| "null".to_string(), PtxasKernelStats::to_json);
      s.push_str(&format!(
        "{{\"name\":{},\"is_entry\":{},\"instructions\":{},\"basic_blocks\":{},\"loops\":{},\"max_loop_depth\":{},\"virtual_32bit_regs\":{},\"max_live_32bit_regs\":{},\"shared_bytes\":{},\"local_bytes\":{},\"has_tensor_core\":{},\"has_tma\":{},\"has_cp_async\":{},\"ptxas\":{ptxas_json}}}",
        json_escape(&k.name),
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
      ));
    }
    s.push_str("],\"findings\":[");
    for (i, f) in self.findings.iter().enumerate() {
      if i > 0 {
        s.push(',');
      }
      s.push_str(&format!(
        "{{\"rule_id\":{},\"severity\":{},\"kernel\":{},\"line\":{},\"loop_depth\":{},\"instruction\":{},\"count\":{},\"why_slow\":{},\"mgpu_fix\":{}}}",
        json_escape(&f.rule_id),
        json_escape(f.severity.as_str()),
        json_escape(&f.kernel),
        f.line,
        f.loop_depth,
        json_escape(&f.instruction),
        f.count,
        json_escape(&f.why_slow),
        json_escape(&f.mgpu_fix)
      ));
    }
    s.push_str("]}");
    s
  }
}

pub fn json_escape(v: &str) -> String {
  let mut out = String::with_capacity(v.len() + 2);
  out.push('"');
  for ch in v.chars() {
    match ch {
      '"' => out.push_str("\\\""),
      '\\' => out.push_str("\\\\"),
      '\n' => out.push_str("\\n"),
      '\r' => out.push_str("\\r"),
      '\t' => out.push_str("\\t"),
      c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
      c => out.push(c),
    }
  }
  out.push('"');
  out
}
