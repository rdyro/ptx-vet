//! Per-line live-register heatmap, peak-pressure hotspot attribution, and occupancy-cliff advisor (`--reg-report`).

use std::collections::BTreeMap;

use crate::cfg::{has_vec_lane_suffix, is_ptx_special_reg, strip_vec_lane};
use crate::ir::{Arch, FastHashMap, KernelIr};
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
pub struct RegPressureReport {
  pub kernel: String,
  pub arch: String,
  pub threads_per_cta: u32,
  pub shared_bytes: u64,
  pub virtual_32bit_regs: u32,
  pub peak_live_32bit_regs: u32,
  pub peak_line: usize,
  pub peak_instruction: String,
  pub est_active_ctas_per_sm: u32,
  pub est_occupancy_pct: u32,
  pub next_cliff: Option<OccupancyCliffHint>,
  pub peak_live_groups: Vec<(String, u32)>,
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
  // Search downward in 8-register hardware allocation steps for the nearest cliff gaining >= 1 CTA/SM.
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

/// Analyze exact per-instruction 32-bit register liveness across the kernel CFG.
pub fn analyze_reg_pressure<'a>(kernel: &KernelIr<'a>, arch: Arch) -> RegPressureReport {
  let threads = kernel.directives.threads_per_cta().unwrap_or(256);
  let smem = kernel.shared_bytes;
  let virtual_32bit_regs = kernel.regs.virtual_32bit_slots();

  if kernel.blocks.is_empty() || kernel.instructions.is_empty() {
    let (ctas, occ) = estimate_occupancy(arch, 1, threads, smem);
    return RegPressureReport {
      kernel: kernel.name.to_string(),
      arch: arch.label(),
      threads_per_cta: threads,
      shared_bytes: smem,
      virtual_32bit_regs,
      peak_live_32bit_regs: 0,
      peak_line: kernel.line,
      peak_instruction: String::new(),
      est_active_ctas_per_sm: ctas,
      est_occupancy_pct: occ,
      next_cliff: None,
      peak_live_groups: Vec::new(),
      loops: Vec::new(),
      hotspots: Vec::new(),
      line_profile: Vec::new(),
    };
  }

  let mut reg_to_id: FastHashMap<(usize, &'a str), u32> = FastHashMap::default();
  let mut use_cache: FastHashMap<(usize, &'a str), Option<u32>> = FastHashMap::default();
  let mut id_slots: Vec<u32> = Vec::new();
  let mut id_names: Vec<&'a str> = Vec::new();
  let mut intern = |r: &'a str, scope_id: usize| -> Option<u32> {
    if is_ptx_special_reg(r) || r == "_" {
      return None;
    }
    let canonical = strip_vec_lane(r);
    if let Some(&cached) = use_cache.get(&(scope_id, canonical)) {
      return cached;
    }
    let (decl_scope, slots) = if let Some((sc, s, _)) =
      kernel.reg_decls.resolve(&kernel.scope_parents, scope_id, canonical)
    {
      (sc, s)
    } else if canonical.starts_with('%') {
      let prefix = canonical.trim_end_matches(|c: char| c.is_ascii_digit());
      let s = if prefix == "%p" || prefix == "%pred" {
        0
      } else if matches!(prefix, "%rd" | "%fd" | "%ud" | "%sd") {
        2
      } else {
        1
      };
      (0, s)
    } else {
      use_cache.insert((scope_id, canonical), None);
      return None;
    };
    if slots == 0 {
      use_cache.insert((scope_id, canonical), None);
      return None;
    }
    let id = if let Some(&id) = reg_to_id.get(&(decl_scope, canonical)) {
      id
    } else {
      let id = id_slots.len() as u32;
      reg_to_id.insert((decl_scope, canonical), id);
      id_slots.push(slots);
      id_names.push(canonical);
      id
    };
    use_cache.insert((scope_id, canonical), Some(id));
    Some(id)
  };

  let entry_ids: Vec<u32> = kernel.entry_defined_regs.iter().filter_map(|&r| intern(r, 0)).collect();
  let n_inst = kernel.instructions.len();
  let mut def_offs = Vec::with_capacity(n_inst + 1);
  let mut def_data: Vec<u32> = Vec::with_capacity(n_inst * 2);
  let mut use_offs = Vec::with_capacity(n_inst + 1);
  let mut use_data: Vec<u32> = Vec::with_capacity(n_inst * 3);
  def_offs.push(0u32);
  use_offs.push(0u32);
  for (idx, inst) in kernel.instructions.iter().enumerate() {
    let sc = kernel.inst_scopes[idx];
    inst.for_each_dst_reg(|r| {
      if let Some(id) = intern(r, sc) {
        def_data.push((id << 1) | u32::from(has_vec_lane_suffix(r)));
      }
    });
    def_offs.push(def_data.len() as u32);
    inst.for_each_src_reg(|r| {
      if let Some(id) = intern(r, sc) {
        use_data.push(id);
      }
    });
    use_offs.push(use_data.len() as u32);
  }

  let num_regs = id_slots.len();
  if num_regs == 0 {
    let (ctas, occ) = estimate_occupancy(arch, 1, threads, smem);
    return RegPressureReport {
      kernel: kernel.name.to_string(),
      arch: arch.label(),
      threads_per_cta: threads,
      shared_bytes: smem,
      virtual_32bit_regs,
      peak_live_32bit_regs: 0,
      peak_line: kernel.line,
      peak_instruction: String::new(),
      est_active_ctas_per_sm: ctas,
      est_occupancy_pct: occ,
      next_cliff: None,
      peak_live_groups: Vec::new(),
      loops: Vec::new(),
      hotspots: Vec::new(),
      line_profile: Vec::new(),
    };
  }

  let words = num_regs.div_ceil(64);
  let nb = kernel.blocks.len();
  let total_words = nb * words;
  let max_iters = nb.saturating_mul(2).max(256);

  let mut entry_seed = vec![0u64; words];
  for id in entry_ids {
    entry_seed[(id as usize) / 64] |= 1u64 << ((id as usize) % 64);
  }
  let mut blk_gen_def = vec![0u64; total_words];
  let mut ever_def = entry_seed.clone();
  for (bid, b) in kernel.blocks.iter().enumerate() {
    let row = bid * words;
    for idx in b.inst_range.clone() {
      for &packed in &def_data[def_offs[idx] as usize..def_offs[idx + 1] as usize] {
        let d = (packed >> 1) as usize;
        let (w, bit) = (d / 64, 1u64 << (d % 64));
        blk_gen_def[row + w] |= bit;
        ever_def[w] |= bit;
      }
    }
  }

  let mut rpo_all: Vec<usize> = kernel.rpo.clone();
  if rpo_all.len() < nb {
    let mut in_rpo = vec![false; nb];
    for &b in &kernel.rpo {
      in_rpo[b] = true;
    }
    for (bid, &present) in in_rpo.iter().enumerate() {
      if !present {
        rpo_all.push(bid);
      }
    }
  }

  let mut reach_in = vec![0u64; total_words];
  let mut reach_out = vec![0u64; total_words];
  let mut tmp = vec![0u64; words];
  let mut changed = true;
  let mut iters = 0usize;
  while changed && iters < max_iters {
    changed = false;
    iters += 1;
    for &bid in &rpo_all {
      let row = bid * words;
      if bid == 0 {
        tmp.copy_from_slice(&entry_seed);
      } else {
        tmp.fill(0);
      }
      for &p in &kernel.blocks[bid].preds {
        let prow = p * words;
        for w in 0..words {
          tmp[w] |= reach_out[prow + w];
        }
      }
      for w in 0..words {
        let in_w = tmp[w];
        let out_w = in_w | blk_gen_def[row + w];
        if in_w != reach_in[row + w] || out_w != reach_out[row + w] {
          reach_in[row + w] = in_w;
          reach_out[row + w] = out_w;
          changed = true;
        }
      }
    }
  }

  let mut cur_reach = vec![0u64; words];
  for (bid, b) in kernel.blocks.iter().enumerate() {
    let row = bid * words;
    cur_reach.copy_from_slice(&reach_in[row..row + words]);
    for idx in b.inst_range.clone() {
      let is_pred = kernel.instructions[idx].predicate.is_some();
      let range = def_offs[idx] as usize..def_offs[idx + 1] as usize;
      for packed in &mut def_data[range] {
        let d = (*packed >> 1) as usize;
        let is_partial = (*packed & 1) != 0;
        let (w, bit) = (d / 64, 1u64 << (d % 64));
        let had_prior = (cur_reach[w] & bit) != 0;
        let kills = (!is_partial && !is_pred) || !had_prior;
        *packed = ((d as u32) << 1) | u32::from(kills);
        cur_reach[w] |= bit;
      }
    }
  }

  let mut blk_use = vec![0u64; total_words];
  let mut blk_def = vec![0u64; total_words];
  for (bid, b) in kernel.blocks.iter().enumerate() {
    let row = bid * words;
    for idx in b.inst_range.clone() {
      for &u in &use_data[use_offs[idx] as usize..use_offs[idx + 1] as usize] {
        let (w, bit) = ((u as usize) / 64, 1u64 << ((u as usize) % 64));
        if (blk_def[row + w] & bit) == 0 {
          blk_use[row + w] |= bit;
        }
      }
      for &packed in &def_data[def_offs[idx] as usize..def_offs[idx + 1] as usize] {
        if (packed & 1) != 0 {
          let d = (packed >> 1) as usize;
          blk_def[row + d / 64] |= 1u64 << (d % 64);
        }
      }
    }
  }

  let postorder: Vec<usize> = rpo_all.iter().rev().copied().collect();
  let mut live_in = vec![0u64; total_words];
  let mut live_out = vec![0u64; total_words];
  changed = true;
  iters = 0;
  while changed && iters < max_iters {
    changed = false;
    iters += 1;
    for &bid in &postorder {
      let row = bid * words;
      tmp.fill(0);
      for &s in &kernel.blocks[bid].succs {
        let srow = s * words;
        for w in 0..words {
          tmp[w] |= live_in[srow + w];
        }
      }
      for w in 0..words {
        let undef_mask = !ever_def[w];
        let out_w = tmp[w] & (reach_out[row + w] | undef_mask);
        let in_w = (blk_use[row + w] | (out_w & !blk_def[row + w])) & (reach_in[row + w] | undef_mask);
        if out_w != live_out[row + w] || in_w != live_in[row + w] {
          live_out[row + w] = out_w;
          live_in[row + w] = in_w;
          changed = true;
        }
      }
    }
  }

  let count_slots = |bits: &[u64]| -> u32 {
    let mut s = 0u32;
    for (w, &word) in bits.iter().enumerate() {
      let mut x = word;
      while x != 0 {
        let tz = x.trailing_zeros() as usize;
        s = s.saturating_add(id_slots[w * 64 + tz]);
        x &= x - 1;
      }
    }
    s
  };

  let mut inst_live = vec![0u32; n_inst];
  let mut inst_before = vec![0u32; n_inst];
  let mut peak = 0u32;
  let mut peak_idx = 0usize;
  let mut peak_bitset = vec![0u64; words];
  let mut cur = vec![0u64; words];

  for (bid, b) in kernel.blocks.iter().enumerate() {
    let row = bid * words;
    cur.copy_from_slice(&live_out[row..row + words]);
    let mut cur_slots = count_slots(&cur);
    for idx in b.inst_range.clone().rev() {
      let dr = def_offs[idx] as usize..def_offs[idx + 1] as usize;
      for &packed in &def_data[dr.clone()] {
        let d = (packed >> 1) as usize;
        let (w, bit) = (d / 64, 1u64 << (d % 64));
        if (cur[w] & bit) == 0 {
          cur[w] |= bit;
          cur_slots = cur_slots.saturating_add(id_slots[d]);
        }
      }
      let after_def_slots = cur_slots;
      let mut best_for_inst = after_def_slots;
      if after_def_slots > peak {
        peak = after_def_slots;
        peak_idx = idx;
        peak_bitset.copy_from_slice(&cur);
      }
      for &packed in &def_data[dr] {
        if (packed & 1) != 0 {
          let d = (packed >> 1) as usize;
          let (w, bit) = (d / 64, 1u64 << (d % 64));
          if (cur[w] & bit) != 0 {
            cur[w] &= !bit;
            cur_slots = cur_slots.saturating_sub(id_slots[d]);
          }
        }
      }
      for &u in &use_data[use_offs[idx] as usize..use_offs[idx + 1] as usize] {
        let u = u as usize;
        let (w, bit) = (u / 64, 1u64 << (u % 64));
        if (cur[w] & bit) == 0 {
          cur[w] |= bit;
          cur_slots = cur_slots.saturating_add(id_slots[u]);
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

  // Group registers live at peak by prefix (e.g. `%o`, `%a`, `%b`, `%r`, `%rd`).
  let mut group_counts: BTreeMap<String, u32> = BTreeMap::new();
  for (w, &word) in peak_bitset.iter().enumerate() {
    let mut x = word;
    while x != 0 {
      let tz = x.trailing_zeros() as usize;
      let id = w * 64 + tz;
      *group_counts.entry(reg_prefix(id_names[id])).or_insert(0) += id_slots[id];
      x &= x - 1;
    }
  }
  let mut peak_live_groups: Vec<(String, u32)> = group_counts.into_iter().collect();
  peak_live_groups.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

  // Per-source-line profile (max live pressure if multiple instructions share one line).
  let mut by_line: BTreeMap<usize, LinePressureSample> = BTreeMap::new();
  for (idx, inst) in kernel.instructions.iter().enumerate() {
    let live = inst_live[idx];
    let delta = live as i32 - inst_before[idx] as i32;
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

  // Top hotspots sorted by peak live regs descending, then largest positive spike, then line.
  let mut hotspots = line_profile.clone();
  hotspots.sort_by(|a, b| {
    b.live_32bit_regs
      .cmp(&a.live_32bit_regs)
      .then_with(|| b.delta_regs.cmp(&a.delta_regs))
      .then_with(|| a.line.cmp(&b.line))
  });
  hotspots.truncate(12);

  // Per-loop pressure summary.
  let mut loops: Vec<LoopPressureInfo> = Vec::with_capacity(kernel.loops.len());
  for lp in &kernel.loops {
    let hdr_blk = &kernel.blocks[lp.header];
    let header_label = hdr_blk.label.unwrap_or("<loop>").to_string();
    let header_line = hdr_blk
      .inst_range
      .clone()
      .next()
      .map_or(kernel.line, |i| kernel.instructions[i].line);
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
    let backedge_live = count_slots(&live_in[lp.header * words..(lp.header + 1) * words]);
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
    shared_bytes: smem,
    virtual_32bit_regs,
    peak_live_32bit_regs: peak,
    peak_line: peak_inst.line,
    peak_instruction: peak_inst.format_short(),
    est_active_ctas_per_sm,
    est_occupancy_pct,
    next_cliff,
    peak_live_groups,
    loops,
    hotspots,
    line_profile,
  }
}

impl RegPressureReport {
  pub fn format_pretty(&self) -> String {
    let mut out = String::new();
    let cta_unit = if self.est_active_ctas_per_sm == 1 { "CTA" } else { "CTAs" };
    out.push_str(&format!(
      "reg-report [{}] arch={} threads={} smem={}B | peak_live={} / {} vregs @ line {} | est: {} {cta_unit}/SM ({}% occ)\n",
      self.kernel,
      self.arch,
      self.threads_per_cta,
      self.shared_bytes,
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
      "\"kernel\":{},\"arch\":{},\"threads_per_cta\":{},\"shared_bytes\":{},\"virtual_32bit_regs\":{},\"peak_live_32bit_regs\":{},\"peak_line\":{},\"peak_instruction\":{},\"est_active_ctas_per_sm\":{},\"est_occupancy_pct\":{},",
      json_escape(&self.kernel),
      json_escape(&self.arch),
      self.threads_per_cta,
      self.shared_bytes,
      self.virtual_32bit_regs,
      self.peak_live_32bit_regs,
      self.peak_line,
      json_escape(&self.peak_instruction),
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
