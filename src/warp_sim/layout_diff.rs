//! Tagged-byte original-vs-edited PTX layout-equivalence differ (`--diff-layout`).

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{KernelIr, Operand, StateSpace};
use crate::parser::parse_ptx_no_liveness_jobs;
use crate::report::json_escape;

use super::{
  build_rpo_pos, make_acc_tag, make_smem_tag, propagate_to_succs, RegTags, WarpSim, WarpState,
  TAG_ACC_BIT, TAG_SMEM_BIT,
};

#[derive(Debug, Clone)]
struct LayoutTrace {
  mma_feeds: Vec<(Vec<RegTags>, Vec<RegTags>)>,
  smem_writes: BTreeMap<(u16, u64), u64>,
}

fn trace_kernel_layout<'a>(kernel: &'a KernelIr<'a>, warp_id: u32) -> LayoutTrace {
  let mut mma_feeds = Vec::new();
  let mut smem_writes: BTreeMap<(u16, u64), u64> = BTreeMap::new();
  if kernel.blocks.is_empty() || kernel.instructions.is_empty() {
    return LayoutTrace { mma_feeds, smem_writes };
  }

  let mut sim = WarpSim::new(kernel, warp_id, true);
  let rpo_pos = build_rpo_pos(kernel);
  let mut block_in: Vec<Option<WarpState>> = vec![None; kernel.blocks.len()];
  let entry_bid = kernel.rpo[0];
  block_in[entry_bid] = Some(std::mem::replace(&mut sim.state, WarpState::new(0, false)));
  let mut next_acc_id = 1u32;

  for &bid in &kernel.rpo {
    let Some(st) = block_in[bid].take() else {
      continue;
    };
    sim.state = st;
    for idx in kernel.blocks[bid].inst_range.clone() {
      let inst = &kernel.instructions[idx];
      let sc = kernel.inst_scopes[idx];
      let (may_mask, must_mask) = sim.exec_masks(inst, sc);
      if may_mask == 0 {
        continue;
      }

      if inst.opcode == "ld" && inst.state_space == StateSpace::Shared {
        let mem_op = inst.operands.iter().find(|o| matches!(o, Operand::Mem { .. }));
        let addr_info = mem_op.and_then(|o| sim.eval_mem_addr(o, sc));
        sim.step_inst(inst, sc);
        if let Some((base, addrs)) = addr_info {
          let elem_bytes = inst.dtype.map_or(4, |d| d.bit_width().div_ceil(8)) as usize;
          let dst_list: Vec<&str> = match inst.operands.first() {
            Some(Operand::Vec(v)) => v.clone(),
            Some(Operand::Reg(r)) => vec![*r],
            _ => Vec::new(),
          };
          for (ri, r) in dst_list.into_iter().enumerate() {
            if r == "_" {
              continue;
            }
            if let Some(did) = sim.lookup(r, sc) {
              for (l, dst_l) in sim.state.reg_tags[did].iter_mut().enumerate() {
                if (must_mask & (1u32 << l)) != 0 {
                  *dst_l = [0u64; 8];
                  let base_off = addrs.0[l].wrapping_add((ri * elem_bytes) as u64);
                  for (bi, slot) in dst_l.iter_mut().enumerate().take(elem_bytes.min(8)) {
                    *slot = make_smem_tag(base, base_off.wrapping_add(bi as u64));
                  }
                }
              }
            }
          }
        }
        continue;
      }

      if inst.opcode == "ldmatrix" {
        let mem_op = inst.operands.iter().find(|o| matches!(o, Operand::Mem { .. }));
        let addr_info = mem_op.and_then(|o| sim.eval_mem_addr(o, sc));
        sim.step_inst(inst, sc);
        if let Some((base, addrs)) = addr_info {
          if inst.has_exact_mod("m8n8") {
            let trans = inst.has_exact_mod("trans");
            let dst_list: Vec<&str> = match inst.operands.first() {
              Some(Operand::Vec(v)) => v.clone(),
              Some(Operand::Reg(r)) => vec![*r],
              _ => Vec::new(),
            };
            for (m, r) in dst_list.into_iter().enumerate().take(4) {
              if r == "_" {
                continue;
              }
              if let Some(did) = sim.lookup(r, sc) {
                for (l, dst_l) in sim.state.reg_tags[did].iter_mut().enumerate() {
                  if (must_mask & (1u32 << l)) == 0 {
                    continue;
                  }
                  *dst_l = [0u64; 8];
                  let (row_in_m, col_pair) = (l / 4, l % 4);
                  if !trans {
                    let row_addr = addrs.0[m * 8 + row_in_m];
                    let off = row_addr.wrapping_add((col_pair * 4) as u64);
                    for (bi, slot) in dst_l.iter_mut().enumerate().take(4) {
                      *slot = make_smem_tag(base, off.wrapping_add(bi as u64));
                    }
                  } else {
                    let r0 = addrs.0[m * 8 + col_pair * 2].wrapping_add((row_in_m * 2) as u64);
                    let r1 = addrs.0[m * 8 + col_pair * 2 + 1].wrapping_add((row_in_m * 2) as u64);
                    dst_l[0] = make_smem_tag(base, r0);
                    dst_l[1] = make_smem_tag(base, r0.wrapping_add(1));
                    dst_l[2] = make_smem_tag(base, r1);
                    dst_l[3] = make_smem_tag(base, r1.wrapping_add(1));
                  }
                }
              }
            }
          }
        }
        continue;
      }

      if inst.opcode == "mma" && inst.operands.len() >= 4 {
        let collect_tags = |op: &Operand<'a>| -> Vec<RegTags> {
          let mut out = Vec::new();
          op.for_each_reg(|r| {
            out.push(sim.lookup(r, sc).map_or([[0u64; 8]; 32], |id| sim.state.reg_tags[id]));
          });
          out
        };
        let a_tags = collect_tags(&inst.operands[1]);
        let b_tags = collect_tags(&inst.operands[2]);
        mma_feeds.push((a_tags, b_tags));
        sim.step_inst(inst, sc);
        inst.operands[0].for_each_reg(|r| {
          if let Some(did) = sim.lookup(r, sc) {
            let aid = next_acc_id;
            next_acc_id = next_acc_id.saturating_add(1);
            for (l, dst_l) in sim.state.reg_tags[did].iter_mut().enumerate() {
              if (must_mask & (1u32 << l)) != 0 {
                *dst_l = [0u64; 8];
                for (bi, slot) in dst_l.iter_mut().enumerate().take(4) {
                  *slot = make_acc_tag(l, aid, bi);
                }
              }
            }
          }
        });
        continue;
      }

      if inst.opcode == "st" && inst.state_space == StateSpace::Shared {
        let mem_op = inst.operands.first().filter(|o| matches!(o, Operand::Mem { .. }));
        if let (Some((base, addrs)), Some(val_op)) =
          (mem_op.and_then(|o| sim.eval_mem_addr(o, sc)), inst.operands.get(1))
        {
          let elem_bytes = inst.dtype.map_or(4, |d| d.bit_width().div_ceil(8)) as usize;
          let mut ri = 0usize;
          val_op.for_each_reg(|r| {
            if let Some(sid) = sim.lookup(r, sc) {
              for (l, src_l) in sim.state.reg_tags[sid].iter().enumerate() {
                if (may_mask & (1u32 << l)) != 0 {
                  let base_off = addrs.0[l].wrapping_add((ri * elem_bytes) as u64);
                  for (bi, &tag) in src_l.iter().enumerate().take(elem_bytes.min(8)) {
                    let key = (base, base_off.wrapping_add(bi as u64) & 0xFFFF_FFFF);
                    if tag != 0 && (must_mask & (1u32 << l)) != 0 {
                      smem_writes.insert(key, tag);
                    } else {
                      smem_writes.remove(&key);
                    }
                  }
                }
              }
            }
            ri += 1;
          });
        }
        sim.step_inst(inst, sc);
        continue;
      }

      if inst.opcode == "stmatrix" {
        let mem_op = inst.operands.first().filter(|o| matches!(o, Operand::Mem { .. }));
        if let (Some((base, addrs)), Some(val_op)) =
          (mem_op.and_then(|o| sim.eval_mem_addr(o, sc)), inst.operands.get(1))
        {
          if inst.has_exact_mod("m8n8") {
            let trans = inst.has_exact_mod("trans");
            let mut m = 0usize;
            let write_or_clear = |writes: &mut BTreeMap<(u16, u64), u64>, key: (u16, u64), tag: u64| {
              if tag != 0 {
                writes.insert(key, tag);
              } else {
                writes.remove(&key);
              }
            };
            val_op.for_each_reg(|r| {
              if m < 4 {
                if let Some(sid) = sim.lookup(r, sc) {
                  for (l, src_l) in sim.state.reg_tags[sid].iter().enumerate() {
                    if (may_mask & (1u32 << l)) == 0 {
                      continue;
                    }
                    let sure = (must_mask & (1u32 << l)) != 0;
                    let t = |tag: u64| if sure { tag } else { 0 };
                    let (row_in_m, col_pair) = (l / 4, l % 4);
                    if !trans {
                      let off = addrs.0[m * 8 + row_in_m].wrapping_add((col_pair * 4) as u64);
                      for (bi, &tag) in src_l.iter().enumerate().take(4) {
                        write_or_clear(&mut smem_writes, (base, off.wrapping_add(bi as u64) & 0xFFFF_FFFF), t(tag));
                      }
                    } else {
                      let r0 = addrs.0[m * 8 + col_pair * 2].wrapping_add((row_in_m * 2) as u64);
                      let r1 = addrs.0[m * 8 + col_pair * 2 + 1].wrapping_add((row_in_m * 2) as u64);
                      write_or_clear(&mut smem_writes, (base, r0 & 0xFFFF_FFFF), t(src_l[0]));
                      write_or_clear(&mut smem_writes, (base, r0.wrapping_add(1) & 0xFFFF_FFFF), t(src_l[1]));
                      write_or_clear(&mut smem_writes, (base, r1 & 0xFFFF_FFFF), t(src_l[2]));
                      write_or_clear(&mut smem_writes, (base, r1.wrapping_add(1) & 0xFFFF_FFFF), t(src_l[3]));
                    }
                  }
                }
              }
              m += 1;
            });
          }
        }
        sim.step_inst(inst, sc);
        continue;
      }

      sim.step_inst(inst, sc);
    }
    propagate_to_succs(kernel, &rpo_pos, bid, &mut sim, &mut block_in);
  }

  LayoutTrace { mma_feeds, smem_writes }
}

#[derive(Debug, Clone)]
pub struct LayoutDiffMismatch {
  pub kind: String,
  pub location: String,
  pub lane: usize,
  pub expected: String,
  pub actual: String,
}

#[derive(Debug, Clone)]
pub struct LayoutDiffReport {
  pub matched: bool,
  pub mma_ops_compared: usize,
  pub smem_bytes_compared: usize,
  pub mismatches: Vec<LayoutDiffMismatch>,
}

fn format_tag(tag: u64) -> String {
  if tag == 0 {
    "unknown".into()
  } else if (tag & TAG_SMEM_BIT) != 0 {
    let base = ((tag >> 32) & 0xFFFF) as u16;
    let off = tag & 0xFFFF_FFFF;
    format!("smem(base=0x{base:04x}, +0x{off:x})")
  } else if (tag & TAG_ACC_BIT) != 0 {
    let lane = (tag >> 40) & 0x3F;
    let acc = (tag >> 8) & 0xFFFF_FFFF;
    let b = tag & 0xFF;
    format!("acc(lane={lane}, reg={acc}, byte={b})")
  } else {
    format!("0x{tag:x}")
  }
}

/// Compare two PTX kernels' 32-lane SMEM->MMA input layouts and Acc->SMEM epilogue store footprints.
pub fn diff_warp_layouts(orig_ptx: &str, edited_ptx: &str, warp_id: u32) -> Result<LayoutDiffReport, String> {
  diff_warp_layouts_jobs(orig_ptx, edited_ptx, warp_id, 0)
}

/// Compare two PTX kernels' 32-lane layouts with an explicit worker thread budget (`0` = auto, `1` = sequential).
pub fn diff_warp_layouts_jobs(
  orig_ptx: &str,
  edited_ptx: &str,
  warp_id: u32,
  jobs: usize,
) -> Result<LayoutDiffReport, String> {
  let max_threads = crate::resolve_jobs(jobs);
  let run_parallel = max_threads >= 2 && orig_ptx.len().saturating_add(edited_ptx.len()) >= 16_384;
  let per_side_jobs = if run_parallel { (max_threads / 2).max(1) } else { max_threads };
  let run_one = |src: &str, label: &str| -> Result<LayoutTrace, String> {
    let m = parse_ptx_no_liveness_jobs(src, per_side_jobs).map_err(|e| format!("{label} PTX: {e}"))?;
    let k = m
      .kernels
      .iter()
      .find(|k| k.is_entry)
      .or(m.kernels.first())
      .ok_or_else(|| format!("{label} PTX has no kernel"))?;
    Ok(trace_kernel_layout(k, warp_id))
  };
  let (t1, t2) = if run_parallel {
    let (r1, r2) = std::thread::scope(|s| {
      let h1 = s.spawn(|| run_one(orig_ptx, "orig"));
      let r2 = run_one(edited_ptx, "edited");
      (h1.join().unwrap(), r2)
    });
    (r1?, r2?)
  } else {
    (run_one(orig_ptx, "orig")?, run_one(edited_ptx, "edited")?)
  };
  let mut mismatches = Vec::new();

  if t1.mma_feeds.len() != t2.mma_feeds.len() {
    mismatches.push(LayoutDiffMismatch {
      kind: "mma_count".into(),
      location: "kernel".into(),
      lane: 0,
      expected: format!("{} mma ops", t1.mma_feeds.len()),
      actual: format!("{} mma ops", t2.mma_feeds.len()),
    });
  }

  let mma_pairs = t1.mma_feeds.len().min(t2.mma_feeds.len());
  let mut mma_compared = 0usize;
  for m in 0..mma_pairs {
    let (a1, b1) = &t1.mma_feeds[m];
    let (a2, b2) = &t2.mma_feeds[m];
    let any_tracked = a1
      .iter()
      .chain(b1.iter())
      .chain(a2.iter())
      .chain(b2.iter())
      .any(|rt| rt.iter().any(|l| l.iter().any(|&t| t != 0)));
    if any_tracked {
      mma_compared += 1;
    }
    for (op_name, regs1, regs2) in [("A", a1, a2), ("B", b1, b2)] {
      if regs1.len() != regs2.len() && mismatches.len() < 16 {
        mismatches.push(LayoutDiffMismatch {
          kind: "mma_arity".into(),
          location: format!("mma[{m}].{op_name}"),
          lane: 0,
          expected: format!("{} regs", regs1.len()),
          actual: format!("{} regs", regs2.len()),
        });
      }
      for r in 0..regs1.len().min(regs2.len()) {
        for l in 0..32 {
          if regs1[r][l] != regs2[r][l] && mismatches.len() < 16 {
            mismatches.push(LayoutDiffMismatch {
              kind: "mma_operand".into(),
              location: format!("mma[{m}].{op_name}[{r}]"),
              lane: l,
              expected: format!(
                "[{}, {}, {}, {}]",
                format_tag(regs1[r][l][0]),
                format_tag(regs1[r][l][1]),
                format_tag(regs1[r][l][2]),
                format_tag(regs1[r][l][3])
              ),
              actual: format!(
                "[{}, {}, {}, {}]",
                format_tag(regs2[r][l][0]),
                format_tag(regs2[r][l][1]),
                format_tag(regs2[r][l][2]),
                format_tag(regs2[r][l][3])
              ),
            });
          }
        }
      }
    }
  }

  let bases1: BTreeSet<u16> = t1.smem_writes.keys().map(|&(b, _)| b).collect();
  let bases2: BTreeSet<u16> = t2.smem_writes.keys().map(|&(b, _)| b).collect();
  let single_base = bases1.len() <= 1 && bases2.len() <= 1;
  let norm_writes = |w: &BTreeMap<(u16, u64), u64>| -> BTreeMap<(u16, u64), u64> {
    let mut out = BTreeMap::new();
    for (&(b, off), &tag) in w {
      out.insert((if single_base { 0 } else { b }, off), tag);
    }
    out
  };
  let w1 = norm_writes(&t1.smem_writes);
  let w2 = norm_writes(&t2.smem_writes);
  let tag_lane = |tag: u64| -> usize {
    if (tag & TAG_ACC_BIT) != 0 { ((tag >> 40) & 0x3F) as usize } else { 0 }
  };
  let mut smem_compared = 0usize;
  for (&(base, off), &exp_tag) in &w1 {
    smem_compared += 1;
    let act_tag = w2.get(&(base, off)).copied().unwrap_or(0);
    if exp_tag != act_tag && mismatches.len() < 16 {
      let loc = if single_base { format!("smem[+0x{off:x}]") } else { format!("smem(0x{base:04x})[+0x{off:x}]") };
      mismatches.push(LayoutDiffMismatch {
        kind: "smem_store".into(),
        location: loc,
        lane: tag_lane(exp_tag),
        expected: format_tag(exp_tag),
        actual: format_tag(act_tag),
      });
    }
  }
  for (&(base, off), &act_tag) in &w2 {
    if !w1.contains_key(&(base, off)) && mismatches.len() < 16 {
      smem_compared += 1;
      let loc = if single_base { format!("smem[+0x{off:x}]") } else { format!("smem(0x{base:04x})[+0x{off:x}]") };
      mismatches.push(LayoutDiffMismatch {
        kind: "smem_store".into(),
        location: loc,
        lane: tag_lane(act_tag),
        expected: "unwritten".into(),
        actual: format_tag(act_tag),
      });
    }
  }

  if mma_compared == 0 && smem_compared == 0 && mismatches.is_empty() {
    mismatches.push(LayoutDiffMismatch {
      kind: "no_comparable_ops".into(),
      location: "kernel".into(),
      lane: 0,
      expected: "at least 1 tracked mma op or tagged SMEM store".into(),
      actual: format!("0 comparable ops (warp {warp_id} did not reach tracked mma/SMEM stores)"),
    });
  }

  Ok(LayoutDiffReport {
    matched: mismatches.is_empty(),
    mma_ops_compared: mma_compared,
    smem_bytes_compared: smem_compared,
    mismatches,
  })
}

impl LayoutDiffReport {
  pub fn format_pretty(&self) -> String {
    if self.matched {
      return format!(
        "LAYOUT MATCH (32 lanes): {} mma ops and {} SMEM store bytes identical.\n",
        self.mma_ops_compared, self.smem_bytes_compared
      );
    }
    let mut out = format!(
      "LAYOUT MISMATCH ({} difference(s), compared {} mma ops and {} SMEM bytes):\n",
      self.mismatches.len(),
      self.mma_ops_compared,
      self.smem_bytes_compared
    );
    for m in &self.mismatches {
      out.push_str(&format!(
        "  [{}] {} lane={}: expected {}, got {}\n",
        m.kind, m.location, m.lane, m.expected, m.actual
      ));
    }
    out
  }

  pub fn to_json(&self) -> String {
    let mut s = format!(
      "{{\"matched\":{},\"mma_ops_compared\":{},\"smem_bytes_compared\":{},\"mismatches\":[",
      self.matched, self.mma_ops_compared, self.smem_bytes_compared
    );
    for (idx, m) in self.mismatches.iter().enumerate() {
      if idx > 0 {
        s.push(',');
      }
      s.push_str(&format!(
        "{{\"kind\":{},\"location\":{},\"lane\":{},\"expected\":{},\"actual\":{}}}",
        json_escape(&m.kind),
        json_escape(&m.location),
        m.lane,
        json_escape(&m.expected),
        json_escape(&m.actual)
      ));
    }
    s.push_str("]}");
    s
  }
}
