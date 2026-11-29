//! Per-line live-register heatmap, peak-pressure hotspot attribution, and occupancy-cliff advisor (`--reg-report`).

use std::collections::BTreeMap;

use crate::cfg::compute_cfg_liveness;
use crate::ir::{Arch, KernelIr};
use crate::ptxas::estimate_occupancy;
use crate::report::json_escape;

#[derive(Debug, Clone)]
pub struct LinePressureSample {
  pub line: usize,
  pub loop_depth: u32,
  pub live_32bit_regs: u32,
  pub delta_regs: i32,
  pub instruction: String,
}

#[derive(Debug, Clone)]
pub struct LoopPressureInfo {
  pub header_label: String,
  pub header_line: usize,
  pub depth: u32,
  pub peak_live_regs: u32,
  pub peak_line: usize,
  pub live_across_backedge_regs: u32,
}

#[derive(Debug, Clone)]
pub struct OccupancyCliffHint {
  pub target_regs: u32,
  pub regs_to_save: u32,
  pub new_active_ctas_per_sm: u32,
  pub new_occupancy_pct: u32,
}

#[derive(Debug, Clone)]
pub struct SpillCulprit {
  pub reg: String,
  pub width_slots: u32,
  pub def_line: usize,
  pub last_use_line: usize,
  pub span_lines: usize,
  pub uses_in_peak_loop: usize,
}

#[derive(Debug, Clone)]
pub struct RegPressureReport {
  pub kernel: String,
  pub arch: String,
  pub threads_per_cta: u32,
  pub shared_bytes: u64,
  pub dyn_smem_bytes: u64,
  pub virtual_32bit_regs: u32,
  pub peak_live_32bit_regs: u32,
  pub peak_line: usize,
  pub peak_in_loop: bool,
  pub peak_instruction: String,
  pub est_active_ctas_per_sm: u32,
  pub est_occupancy_pct: u32,
  pub next_cliff: Option<OccupancyCliffHint>,
  pub peak_live_groups: Vec<(String, u32)>,
  pub peak_culprits: Vec<SpillCulprit>,
  pub loops: Vec<LoopPressureInfo>,
  pub hotspots: Vec<LinePressureSample>,
  pub line_profile: Vec<LinePressureSample>,
}

fn reg_prefix(canon: &str) -> String {
  let trimmed = canon.trim_end_matches(|c: char| c.is_ascii_digit());
  if trimmed.is_empty() { canon.to_string() } else { trimmed.to_string() }
}

fn compute_next_cliff(
  arch: Arch,
  peak_regs: u32,
  threads_per_cta: u32,
  smem_bytes: u64,
) -> Option<OccupancyCliffHint> {
  let (cur_ctas, _) = estimate_occupancy(arch, peak_regs, threads_per_cta, smem_bytes);
  let start = peak_regs.saturating_sub(1) / 8 * 8;
  let mut r = start;
  while r >= 16 {
    let (ctas, occ) = estimate_occupancy(arch, r, threads_per_cta, smem_bytes);
    if ctas > cur_ctas {
      return Some(OccupancyCliffHint {
        target_regs: r,
        regs_to_save: peak_regs.saturating_sub(r),
        new_active_ctas_per_sm: ctas,
        new_occupancy_pct: occ,
      });
    }
    if r <= 16 {
      break;
    }
    r = r.saturating_sub(8);
  }
  None
}

fn empty_report(
  kernel: &KernelIr<'_>,
  arch: Arch,
  threads: u32,
  static_smem: u64,
  dyn_smem: u64,
) -> RegPressureReport {
  let total_smem = static_smem.saturating_add(dyn_smem);
  let (ctas, occ) = estimate_occupancy(arch, 1, threads, total_smem);
  RegPressureReport {
    kernel: kernel.name.to_string(),
    arch: arch.label(),
    threads_per_cta: threads,
    shared_bytes: static_smem,
    dyn_smem_bytes: dyn_smem,
    virtual_32bit_regs: kernel.regs.virtual_32bit_slots(),
    peak_live_32bit_regs: 0,
    peak_line: kernel.line,
    peak_in_loop: false,
    peak_instruction: String::new(),
    est_active_ctas_per_sm: ctas,
    est_occupancy_pct: occ,
    next_cliff: None,
    peak_live_groups: Vec::new(),
    peak_culprits: Vec::new(),
    loops: Vec::new(),
    hotspots: Vec::new(),
    line_profile: Vec::new(),
  }
}

/// Analyze exact per-instruction 32-bit register liveness across the kernel CFG.
pub fn analyze_reg_pressure(kernel: &KernelIr<'_>, arch: Arch) -> RegPressureReport {
  analyze_reg_pressure_with_dyn_smem(kernel, arch, None)
}

/// Analyze exact per-instruction 32-bit register liveness with an optional dynamic SMEM override.
pub fn analyze_reg_pressure_with_dyn_smem(
  kernel: &KernelIr<'_>,
  arch: Arch,
  dyn_smem_override: Option<u64>,
) -> RegPressureReport {
  let threads = kernel.directives.threads_per_cta().unwrap_or(256);
  let static_smem = kernel.shared_bytes.saturating_add(kernel.module_shared_bytes);
  let dyn_smem = dyn_smem_override.or(kernel.dyn_smem_bytes).unwrap_or(0);
  let smem = static_smem.saturating_add(dyn_smem);
  let liv = compute_cfg_liveness(
    &kernel.instructions,
    &kernel.inst_scopes,
    &kernel.blocks,
    &kernel.rpo,
    &kernel.scoped_regs,
    &kernel.entry_defined_regs,
    false,
  );
  if liv.num_regs == 0 {
    return empty_report(kernel, arch, threads, static_smem, dyn_smem);
  }

  let count_slots = |bits: &[u64]| -> u32 {
    let mut s = 0u32;
    for (w, &word) in bits.iter().enumerate() {
      let mut x = word;
      while x != 0 {
        let tz = x.trailing_zeros() as usize;
        s = s.saturating_add(liv.id_slots[w * 64 + tz]);
        x &= x - 1;
      }
    }
    s
  };

  let n_inst = kernel.instructions.len();
  let mut inst_live = vec![0u32; n_inst];
  let mut inst_before = vec![0u32; n_inst];
  let mut inst_after = vec![0u32; n_inst];
  let mut peak = 0u32;
  let mut peak_idx = 0usize;
  let mut peak_bitset = vec![0u64; liv.words];
  let mut cur = vec![0u64; liv.words];
  let mut newly_added: Vec<usize> = Vec::new();

  for (bid, b) in kernel.blocks.iter().enumerate() {
    let row = bid * liv.words;
    cur.copy_from_slice(&liv.live_out[row..row + liv.words]);
    let mut cur_slots = count_slots(&cur);
    for idx in b.inst_range.clone().rev() {
      inst_after[idx] = cur_slots;
      let dr = liv.def_offs[idx] as usize..liv.def_offs[idx + 1] as usize;
      newly_added.clear();
      for &packed in &liv.def_data[dr.clone()] {
        let d = (packed >> 1) as usize;
        let (w, bit) = (d / 64, 1u64 << (d % 64));
        if (cur[w] & bit) == 0 {
          cur[w] |= bit;
          cur_slots = cur_slots.saturating_add(liv.id_slots[d]);
          newly_added.push(d);
        }
      }
      let mut best_for_inst = cur_slots;
      if cur_slots > peak {
        peak = cur_slots;
        peak_idx = idx;
        peak_bitset.copy_from_slice(&cur);
      }
      for &packed in &liv.def_data[dr] {
        if (packed & 1) != 0 {
          let d = (packed >> 1) as usize;
          let (w, bit) = (d / 64, 1u64 << (d % 64));
          if (cur[w] & bit) != 0 {
            cur[w] &= !bit;
            cur_slots = cur_slots.saturating_sub(liv.id_slots[d]);
          }
        }
      }
      for &d in &newly_added {
        let (w, bit) = (d / 64, 1u64 << (d % 64));
        if (cur[w] & bit) != 0 {
          cur[w] &= !bit;
          cur_slots = cur_slots.saturating_sub(liv.id_slots[d]);
        }
      }
      for &u in &liv.use_data[liv.use_offs[idx] as usize..liv.use_offs[idx + 1] as usize] {
        let u = u as usize;
        let (w, bit) = (u / 64, 1u64 << (u % 64));
        if (cur[w] & bit) == 0 {
          cur[w] |= bit;
          cur_slots = cur_slots.saturating_add(liv.id_slots[u]);
        }
      }
      inst_before[idx] = cur_slots;
      if cur_slots > best_for_inst {
        best_for_inst = cur_slots;
      }
      if cur_slots > peak {
        peak = cur_slots;
        peak_idx = idx;
        peak_bitset.copy_from_slice(&cur);
      }
      inst_live[idx] = best_for_inst;
    }
  }

  let mut group_counts: BTreeMap<String, u32> = BTreeMap::new();
  let mut peak_ids: Vec<usize> = Vec::new();
  for (w, &word) in peak_bitset.iter().enumerate() {
    let mut x = word;
    while x != 0 {
      let tz = x.trailing_zeros() as usize;
      let id = w * 64 + tz;
      *group_counts.entry(reg_prefix(liv.id_names[id].1)).or_insert(0) += liv.id_slots[id];
      if liv.id_slots[id] > 0 {
        peak_ids.push(id);
      }
      x &= x - 1;
    }
  }
  let mut peak_live_groups: Vec<(String, u32)> = group_counts.into_iter().collect();
  peak_live_groups.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

  // Attribute spill culprits: compute def line, last use line, and uses inside the peak-pressure loop.
  let peak_block = kernel.instructions.get(peak_idx).map(|i| i.block_id);
  let peak_loop = peak_block.and_then(|bid| {
    kernel
      .loops
      .iter()
      .filter(|lp| !lp.is_mbarrier_spin && lp.body.contains(&bid))
      .max_by_key(|lp| lp.depth)
  });
  let mut first_def_line = vec![usize::MAX; liv.num_regs];
  let mut last_use_line = vec![0usize; liv.num_regs];
  let mut peak_loop_uses = vec![0usize; liv.num_regs];
  for (idx, inst) in kernel.instructions.iter().enumerate() {
    let in_peak_loop = peak_loop.is_none_or(|lp| lp.body.contains(&inst.block_id));
    for &packed in &liv.def_data[liv.def_offs[idx] as usize..liv.def_offs[idx + 1] as usize] {
      let d = (packed >> 1) as usize;
      if inst.line < first_def_line[d] {
        first_def_line[d] = inst.line;
      }
    }
    for &u in &liv.use_data[liv.use_offs[idx] as usize..liv.use_offs[idx + 1] as usize] {
      let u = u as usize;
      if inst.line > last_use_line[u] {
        last_use_line[u] = inst.line;
      }
      if in_peak_loop {
        peak_loop_uses[u] += 1;
      }
    }
  }
  let mut peak_culprits: Vec<SpillCulprit> = peak_ids
    .into_iter()
    .map(|id| {
      let def_line = if first_def_line[id] == usize::MAX { kernel.line } else { first_def_line[id] };
      let last_use = last_use_line[id].max(def_line);
      SpillCulprit {
        reg: liv.id_names[id].1.to_string(),
        width_slots: liv.id_slots[id],
        def_line,
        last_use_line: last_use,
        span_lines: last_use.saturating_sub(def_line),
        uses_in_peak_loop: peak_loop_uses[id],
      }
    })
    .collect();
  let has_peak_loop = peak_loop.is_some();
  peak_culprits.sort_by(|a, b| {
    let a_hoisted = has_peak_loop && a.uses_in_peak_loop == 0;
    let b_hoisted = has_peak_loop && b.uses_in_peak_loop == 0;
    b_hoisted
      .cmp(&a_hoisted)
      .then_with(|| b.width_slots.cmp(&a.width_slots))
      .then_with(|| b.span_lines.cmp(&a.span_lines))
      .then_with(|| a.uses_in_peak_loop.cmp(&b.uses_in_peak_loop))
      .then_with(|| a.reg.cmp(&b.reg))
  });
  peak_culprits.truncate(10);

  let mut by_line: BTreeMap<usize, LinePressureSample> = BTreeMap::new();
  for (idx, inst) in kernel.instructions.iter().enumerate() {
    let live = inst_live[idx];
    let delta = inst_after[idx] as i32 - inst_before[idx] as i32;
    let entry = by_line.entry(inst.line).or_insert_with(|| LinePressureSample {
      line: inst.line,
      loop_depth: inst.loop_depth,
      live_32bit_regs: live,
      delta_regs: delta,
      instruction: inst.format_short(),
    });
    if live > entry.live_32bit_regs {
      entry.live_32bit_regs = live;
      entry.delta_regs = delta;
      entry.instruction = inst.format_short();
    }
  }
  let line_profile: Vec<LinePressureSample> = by_line.into_values().collect();

  let mut hotspots = line_profile.clone();
  hotspots.sort_by(|a, b| {
    b.live_32bit_regs
      .cmp(&a.live_32bit_regs)
      .then_with(|| b.delta_regs.cmp(&a.delta_regs))
      .then_with(|| a.line.cmp(&b.line))
  });
  hotspots.truncate(12);

  let mut loops: Vec<LoopPressureInfo> = Vec::with_capacity(kernel.loops.len());
  for lp in &kernel.loops {
    let hdr_blk = &kernel.blocks[lp.header];
    let header_label = hdr_blk.label.unwrap_or("<loop>").to_string();
    let header_line = hdr_blk
      .inst_range
      .clone()
      .next()
      .map(|i| kernel.instructions[i].line)
      .or_else(|| {
        lp.body
          .iter()
          .filter_map(|&b| kernel.blocks[b].inst_range.clone().next())
          .map(|i| kernel.instructions[i].line)
          .min()
      })
      .unwrap_or(kernel.line);
    let mut lp_peak = 0u32;
    let mut lp_peak_line = header_line;
    for &bid in &lp.body {
      for idx in kernel.blocks[bid].inst_range.clone() {
        if inst_live[idx] > lp_peak {
          lp_peak = inst_live[idx];
          lp_peak_line = kernel.instructions[idx].line;
        }
      }
    }
    let backedge_live = count_slots(&liv.live_in[lp.header * liv.words..(lp.header + 1) * liv.words]);
    loops.push(LoopPressureInfo {
      header_label,
      header_line,
      depth: lp.depth,
      peak_live_regs: lp_peak,
      peak_line: lp_peak_line,
      live_across_backedge_regs: backedge_live,
    });
  }

  let (est_active_ctas_per_sm, est_occupancy_pct) = estimate_occupancy(arch, peak.max(1), threads, smem);
  let next_cliff = compute_next_cliff(arch, peak, threads, smem);
  let peak_inst = &kernel.instructions[peak_idx];

  RegPressureReport {
    kernel: kernel.name.to_string(),
    arch: arch.label(),
    threads_per_cta: threads,
    shared_bytes: static_smem,
    dyn_smem_bytes: dyn_smem,
    virtual_32bit_regs: kernel.regs.virtual_32bit_slots(),
    peak_live_32bit_regs: peak,
    peak_line: peak_inst.line,
    peak_in_loop: has_peak_loop,
    peak_instruction: peak_inst.format_short(),
    est_active_ctas_per_sm,
    est_occupancy_pct,
    next_cliff,
    peak_live_groups,
    peak_culprits,
    loops,
    hotspots,
    line_profile,
  }
}

impl RegPressureReport {
  pub fn format_pretty(&self) -> String {
    let mut out = String::new();
    let cta_unit = if self.est_active_ctas_per_sm == 1 { "CTA" } else { "CTAs" };
    let smem_str = if self.dyn_smem_bytes > 0 {
      format!("{}B+{}B dyn", self.shared_bytes, self.dyn_smem_bytes)
    } else {
      format!("{}B", self.shared_bytes)
    };
    out.push_str(&format!(
      "reg-report [{}] arch={} threads={} smem={smem_str} | peak_live={} / {} vregs @ line {} | est: {} {cta_unit}/SM ({}% occ)\n",
      self.kernel,
      self.arch,
      self.threads_per_cta,
      self.peak_live_32bit_regs,
      self.virtual_32bit_regs,
      self.peak_line,
      self.est_active_ctas_per_sm,
      self.est_occupancy_pct
    ));
    if let Some(c) = &self.next_cliff {
      let c_unit = if c.new_active_ctas_per_sm == 1 { "CTA" } else { "CTAs" };
      out.push_str(&format!(
        "  cliff hint: saving {} reg(s) (<= {} regs) reaches {} {c_unit}/SM ({}% occ)\n",
        c.regs_to_save, c.target_regs, c.new_active_ctas_per_sm, c.new_occupancy_pct
      ));
    }
    if !self.peak_live_groups.is_empty() {
      let groups: Vec<String> = self
        .peak_live_groups
        .iter()
        .take(8)
        .map(|(g, n)| format!("{g}={n}"))
        .collect();
      out.push_str(&format!("  peak live groups: {}\n", groups.join(", ")));
    }
    if !self.peak_culprits.is_empty() {
      out.push_str("  spill culprits (top live regs across peak):\n");
      let uses_lbl = if self.peak_in_loop { "uses_in_loop" } else { "uses" };
      for c in &self.peak_culprits {
        let bits = c.width_slots * 32;
        let tag = if self.peak_in_loop && c.uses_in_peak_loop == 0 {
          " [0-use-in-loop: remat/defer]"
        } else {
          ""
        };
        out.push_str(&format!(
          "    {:<10} {:>3}b ({}r)  L{}..L{} (span {}L, {uses_lbl}={}){tag}\n",
          c.reg, bits, c.width_slots, c.def_line, c.last_use_line, c.span_lines, c.uses_in_peak_loop
        ));
      }
    }
    if !self.loops.is_empty() {
      out.push_str("  loops:\n");
      for lp in &self.loops {
        out.push_str(&format!(
          "    {} (line {}, depth {}): peak={} regs @ line {}, live-in/backedge={} regs\n",
          lp.header_label, lp.header_line, lp.depth, lp.peak_live_regs, lp.peak_line, lp.live_across_backedge_regs
        ));
      }
    }
    if !self.hotspots.is_empty() {
      out.push_str("  hotspots (top peak-pressure lines):\n");
      let denom = self.peak_live_32bit_regs.max(1);
      for h in &self.hotspots {
        let bars = ((u64::from(h.live_32bit_regs) * 16) / u64::from(denom)).min(16) as usize;
        let heat = format!("{}{}", "#".repeat(bars), ".".repeat(16 - bars));
        let delta = if h.delta_regs >= 0 {
          format!("+{}", h.delta_regs)
        } else {
          format!("{}", h.delta_regs)
        };
        out.push_str(&format!(
          "    L{:<5} d={} [{heat}] {:>3}r ({:>3})  {}\n",
          h.line, h.loop_depth, h.live_32bit_regs, delta, h.instruction
        ));
      }
    }
    out
  }

  pub fn to_json(&self) -> String {
    let mut s = String::from("{");
    s.push_str(&format!(
      "\"kernel\":{},\"arch\":{},\"threads_per_cta\":{},\"shared_bytes\":{},\"dyn_smem_bytes\":{},\"virtual_32bit_regs\":{},\"peak_live_32bit_regs\":{},\"peak_line\":{},\"peak_instruction\":{},\"peak_in_loop\":{},\"est_active_ctas_per_sm\":{},\"est_occupancy_pct\":{},",
      json_escape(&self.kernel),
      json_escape(&self.arch),
      self.threads_per_cta,
      self.shared_bytes,
      self.dyn_smem_bytes,
      self.virtual_32bit_regs,
      self.peak_live_32bit_regs,
      self.peak_line,
      json_escape(&self.peak_instruction),
      self.peak_in_loop,
      self.est_active_ctas_per_sm,
      self.est_occupancy_pct
    ));
    match &self.next_cliff {
      Some(c) => s.push_str(&format!(
        "\"next_cliff\":{{\"target_regs\":{},\"regs_to_save\":{},\"new_active_ctas_per_sm\":{},\"new_occupancy_pct\":{}}},",
        c.target_regs, c.regs_to_save, c.new_active_ctas_per_sm, c.new_occupancy_pct
      )),
      None => s.push_str("\"next_cliff\":null,"),
    }
    s.push_str("\"peak_live_groups\":[");
    for (i, (g, n)) in self.peak_live_groups.iter().enumerate() {
      if i > 0 {
        s.push(',');
      }
      s.push_str(&format!("{{\"prefix\":{},\"slots\":{n}}}", json_escape(g)));
    }
    s.push_str("],\"peak_culprits\":[");
    for (i, c) in self.peak_culprits.iter().enumerate() {
      if i > 0 {
        s.push(',');
      }
      s.push_str(&format!(
        "{{\"reg\":{},\"width_slots\":{},\"def_line\":{},\"last_use_line\":{},\"span_lines\":{},\"uses_in_peak_loop\":{}}}",
        json_escape(&c.reg),
        c.width_slots,
        c.def_line,
        c.last_use_line,
        c.span_lines,
        c.uses_in_peak_loop
      ));
    }
    s.push_str("],\"loops\":[");
    for (i, lp) in self.loops.iter().enumerate() {
      if i > 0 {
        s.push(',');
      }
      s.push_str(&format!(
        "{{\"header_label\":{},\"header_line\":{},\"depth\":{},\"peak_live_regs\":{},\"peak_line\":{},\"live_across_backedge_regs\":{}}}",
        json_escape(&lp.header_label),
        lp.header_line,
        lp.depth,
        lp.peak_live_regs,
        lp.peak_line,
        lp.live_across_backedge_regs
      ));
    }
    s.push_str("],\"hotspots\":[");
    for (i, h) in self.hotspots.iter().enumerate() {
      if i > 0 {
        s.push(',');
      }
      s.push_str(&format!(
        "{{\"line\":{},\"loop_depth\":{},\"live_32bit_regs\":{},\"delta_regs\":{},\"instruction\":{}}}",
        h.line,
        h.loop_depth,
        h.live_32bit_regs,
        h.delta_regs,
        json_escape(&h.instruction)
      ));
    }
    s.push_str("]}");
    s
  }
}
