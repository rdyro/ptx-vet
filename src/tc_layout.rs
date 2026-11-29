//! Symbolic Tensor Core fragment mapping verifier (`--tc-report` and `tc-fragment-mismatch`).
//!
//! Traces 32-lane `ldmatrix` -> `mma.sync` -> `cvt` -> `stmatrix` fragment provenance and SMEM tile
//! geometry using `warp_sim`, reporting lane-to-tile strides and flagging structural fragment bugs
//! (duplicate fragment registers, mixed `.trans` polarity, and duplicate `ldmatrix`/`stmatrix` 8-row subtiles).

use crate::ir::{KernelIr, Operand};
use crate::report::json_escape;
use crate::rules::{ArchContext, Finding, Rule, Severity};
use crate::warp_sim::{
  compute_smem_bank_ways, matrix_smem_geometry, probe_warps, propagate_to_succs, RegVal,
  WarpCompactPlan, WarpSim, WarpState,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FragOrigin {
  Unknown,
  LdMatrix {
    line: u32,
    trans: bool,
    x_count: u8,
    matrix_idx: u8,
    bank_ways: u16,
  },
  MmaAcc,
  PackedFromAcc,
}

#[derive(Debug, Clone)]
pub struct MatrixTileOp {
  pub line: usize,
  pub loop_depth: u32,
  pub opcode: String,
  pub trans: bool,
  pub x_count: u8,
  pub bank_ways: u32,
  pub misaligned_lanes: u32,
  pub row_stride_bytes: Option<i64>,
  pub from_mma_acc: bool,
}

#[derive(Debug, Clone)]
pub struct MmaFragmentOp {
  pub line: usize,
  pub loop_depth: u32,
  pub shape: String,
  pub a_layout: String,
  pub b_layout: String,
  pub a_origin: String,
  pub b_origin: String,
}

#[derive(Debug, Clone)]
pub struct TcIssue {
  pub severity: Severity,
  pub line: usize,
  pub loop_depth: u32,
  pub instruction: String,
  pub kind: String,
  pub detail: String,
  pub fix: String,
}

#[derive(Debug, Clone, Default)]
pub struct TcLayoutReport {
  pub kernel: String,
  pub warp_id: u32,
  pub ldmatrix_ops: Vec<MatrixTileOp>,
  pub stmatrix_ops: Vec<MatrixTileOp>,
  pub mma_ops: Vec<MmaFragmentOp>,
  pub issues: Vec<TcIssue>,
}

fn matrix_x_count(inst: &crate::ir::Instruction<'_>) -> u8 {
  if inst.has_exact_mod("x4") {
    4
  } else if inst.has_exact_mod("x2") {
    2
  } else {
    1
  }
}

fn mma_shape_and_layouts(inst: &crate::ir::Instruction<'_>) -> (String, String, String) {
  let shape = inst
    .modifiers()
    .find(|m| m.starts_with('m') && m.contains('n') && m.contains('k'))
    .unwrap_or("unknown")
    .to_string();
  let mut layouts = ["?"; 2];
  let mut n_lay = 0usize;
  for m in inst.modifiers() {
    if matches!(m, "row" | "col") && n_lay < 2 {
      layouts[n_lay] = m;
      n_lay += 1;
    }
  }
  (shape, layouts[0].to_string(), layouts[1].to_string())
}

fn infer_row_stride(addrs: &[u64; 32], active_mask: u32) -> Option<i64> {
  if (active_mask & 0xFF) != 0xFF {
    return None;
  }
  let d0 = addrs[1].wrapping_sub(addrs[0]) as i64;
  if (1..7).all(|r| (addrs[r + 1].wrapping_sub(addrs[r]) as i64) == d0) {
    return Some(d0);
  }
  // Handle 128B / 64B / 32B XOR-swizzled rows by checking monotonic masked row stride.
  for mask in [!0x7Fu64, !0x3Fu64, !0x1Fu64] {
    let hi0 = (addrs[1] & mask).wrapping_sub(addrs[0] & mask) as i64;
    if hi0 != 0 && (1..7).all(|r| ((addrs[r + 1] & mask).wrapping_sub(addrs[r] & mask) as i64) == hi0) {
      return Some(hi0);
    }
  }
  None
}

fn summarize_operand_origins(origins: &[FragOrigin]) -> String {
  if origins.is_empty() {
    return "empty".into();
  }
  let mut ld_count = 0usize;
  let mut trans_any = false;
  let mut norm_any = false;
  let mut x_cnt = 0u8;
  let mut ways = 1u32;
  let mut acc_count = 0usize;
  for o in origins {
    match o {
      FragOrigin::LdMatrix { trans, x_count, bank_ways, .. } => {
        ld_count += 1;
        if *trans {
          trans_any = true;
        } else {
          norm_any = true;
        }
        x_cnt = *x_count;
        ways = ways.max(u32::from(*bank_ways));
      }
      FragOrigin::MmaAcc | FragOrigin::PackedFromAcc => acc_count += 1,
      FragOrigin::Unknown => {}
    }
  }
  if ld_count == origins.len() {
    let pol = match (norm_any, trans_any) {
      (true, true) => "mixed-trans!",
      (false, true) => "trans",
      _ => "normal",
    };
    format!("ldmatrix.x{x_cnt} ({pol}, {ways}-way)")
  } else if acc_count == origins.len() {
    "mma-acc/packed".into()
  } else if ld_count > 0 {
    format!("partial-ldmatrix ({ld_count}/{})", origins.len())
  } else {
    "regs/packed".into()
  }
}

fn merge_origins(dst: &mut [FragOrigin], other: &[FragOrigin]) {
  for (a, b) in dst.iter_mut().zip(other.iter()) {
    if *a != *b {
      *a = FragOrigin::Unknown;
    }
  }
}

/// Precomputed compaction map of registers that can ever hold `FragOrigin::LdMatrix`
/// (forward `ldmatrix` -> scalar `mov` cone) used when `!collect_report` so fragment tracking
/// touches only a handful of registers instead of the full register file.
struct LdFragCompact {
  reg_map: Vec<u32>,
  num_slots: usize,
}

impl LdFragCompact {
  fn build(kernel: &KernelIr<'_>) -> Self {
    let sr = &kernel.scoped_regs;
    let num_regs = sr.num_regs;
    if !kernel.caps.has_ldmatrix || num_regs == 0 {
      return Self { reg_map: Vec::new(), num_slots: 0 };
    }
    let mut active = vec![false; num_regs];
    for (idx, inst) in kernel.instructions.iter().enumerate() {
      if inst.opcode == "ldmatrix" {
        for &packed in sr.inst_defs(idx) {
          active[(packed >> 1) as usize] = true;
        }
      }
    }
    loop {
      let mut grown = false;
      for &bid in &kernel.rpo {
        for idx in kernel.blocks[bid].inst_range.clone() {
          let inst = &kernel.instructions[idx];
          if inst.opcode == "mov"
            && inst.operands.len() == 2
            && matches!(inst.operands[1], Operand::Reg(_))
            && sr.inst_uses(idx).iter().any(|&sid| active[sid as usize])
          {
            for &packed in sr.inst_defs(idx) {
              let d = (packed >> 1) as usize;
              if !active[d] {
                active[d] = true;
                grown = true;
              }
            }
          }
        }
      }
      if !grown {
        break;
      }
    }
    let mut reg_map = vec![u32::MAX; num_regs];
    let mut num_slots = 0usize;
    for (raw, &a) in active.iter().enumerate() {
      if a {
        reg_map[raw] = num_slots as u32;
        num_slots += 1;
      }
    }
    Self { reg_map, num_slots }
  }
}

/// Analyze Tensor Core `ldmatrix`/`mma.sync`/`stmatrix` fragment mappings and verify consistency.
pub fn analyze_tc_fragments(kernel: &KernelIr<'_>, warp_id: u32) -> TcLayoutReport {
  let has_tc = kernel.caps.has_mma || kernel.caps.has_ldmatrix || kernel.caps.has_stmatrix;
  if !has_tc || kernel.blocks.is_empty() || kernel.instructions.is_empty() {
    return TcLayoutReport {
      kernel: kernel.name.to_string(),
      warp_id,
      ..TcLayoutReport::default()
    };
  }
  let plan = WarpCompactPlan::build(kernel, true);
  analyze_tc_fragments_with_plan(kernel, &plan, None, warp_id, true)
}

fn analyze_tc_fragments_with_plan(
  kernel: &KernelIr<'_>,
  plan: &WarpCompactPlan,
  ld_compact: Option<&LdFragCompact>,
  warp_id: u32,
  collect_report: bool,
) -> TcLayoutReport {
  let mut rep = TcLayoutReport {
    kernel: if collect_report { kernel.name.to_string() } else { String::new() },
    warp_id,
    ..TcLayoutReport::default()
  };

  let sr = &kernel.scoped_regs;
  let frag_slots = match ld_compact {
    Some(lc) if !collect_report => lc.num_slots,
    _ => sr.num_regs,
  };
  let track_frags = frag_slots > 0;
  let mut sim = WarpSim::new_compact(kernel, plan, warp_id);
  let mut block_in: Vec<Option<WarpState>> = vec![None; kernel.blocks.len()];
  let mut frag_in: Vec<Option<Vec<FragOrigin>>> = if track_frags {
    vec![None; kernel.blocks.len()]
  } else {
    Vec::new()
  };
  let entry_bid = kernel.rpo[0];
  block_in[entry_bid] = Some(std::mem::replace(&mut sim.state, WarpState::new(0, false)));
  if track_frags {
    frag_in[entry_bid] = Some(vec![FragOrigin::Unknown; frag_slots]);
  }

  let map_frag = |raw: usize| -> Option<usize> {
    if !track_frags {
      return None;
    }
    match ld_compact {
      Some(lc) if !collect_report => {
        let m = lc.reg_map[raw];
        (m != u32::MAX).then_some(m as usize)
      }
      _ => Some(raw),
    }
  };
  let lookup_frag = |r: &str, sc: usize| -> Option<usize> {
    if !track_frags {
      return None;
    }
    map_frag(sr.lookup(r, sc)?)
  };
  let mut live_succs: Vec<usize> = Vec::with_capacity(4);

  for &bid in &kernel.rpo {
    let Some(st) = block_in[bid].take() else {
      continue;
    };
    let mut frags = if track_frags {
      frag_in[bid].take().unwrap_or_else(|| vec![FragOrigin::Unknown; frag_slots])
    } else {
      Vec::new()
    };
    sim.state = st;

    for idx in kernel.blocks[bid].inst_range.clone() {
      let inst = &kernel.instructions[idx];
      let sc = kernel.inst_scopes[idx];
      let mask = if inst.predicate.is_some() {
        sim.active_mask_for(inst, sc)
      } else {
        sim.state.active_mask
      };
      if mask == 0 {
        continue;
      }

      if matches!(inst.opcode, "ldmatrix" | "stmatrix") {
        let is_store = inst.opcode == "stmatrix";
        let trans = inst.has_exact_mod("trans");
        let x_count = matrix_x_count(inst);
        let (row_bytes, align, mat_mask, groups) = matrix_smem_geometry(inst);
        let eff = mask & mat_mask;

        let need_addr = collect_report
          || (groups >= 2 && (inst.has_exact_mod("m8n8") || inst.has_exact_mod("m16n8")));
        let addr_info = if need_addr {
          inst
            .operands
            .iter()
            .find(|o| matches!(o, Operand::Mem(_)))
            .and_then(|o| sim.eval_mem_addr(o, sc))
        } else {
          None
        };
        let (bank_ways, misaligned_lanes, row_stride_bytes, dup_pair) =
          if let Some((_, addrs)) = addr_info {
            let ways = if collect_report { compute_smem_bank_ways(&addrs.0, eff, row_bytes) } else { 1 };
            let mut mis = 0u32;
            if collect_report {
              for (l, &a) in addrs.0.iter().enumerate() {
                if (eff & (1u32 << l)) != 0 && (a & (align - 1)) != 0 {
                  mis += 1;
                }
              }
            }
            let stride = if collect_report { infer_row_stride(&addrs.0, eff) } else { None };
            let mut dup = None;
            if groups >= 2 && (inst.has_exact_mod("m8n8") || inst.has_exact_mod("m16n8")) {
              'dup_chk: for m1 in 0..groups {
                let m1_mask = 0xFFu32 << (m1 * 8);
                if (eff & m1_mask) != m1_mask {
                  continue;
                }
                for m2 in (m1 + 1)..groups {
                  let m2_mask = 0xFFu32 << (m2 * 8);
                  if (eff & m2_mask) != m2_mask {
                    continue;
                  }
                  if addrs.0[m1 * 8..m1 * 8 + 8] == addrs.0[m2 * 8..m2 * 8 + 8] {
                    dup = Some((m1, m2));
                    break 'dup_chk;
                  }
                }
              }
            }
            (ways, mis, stride, dup)
          } else {
            (1, 0, None, None)
          };

        if let Some((m1, m2)) = dup_pair {
          rep.issues.push(TcIssue {
            severity: if is_store { Severity::Reject } else { Severity::Warn },
            line: inst.line,
            loop_depth: inst.loop_depth,
            instruction: inst.format_short(),
            kind: if is_store { "duplicate-stmatrix-tile".into() } else { "duplicate-ldmatrix-tile".into() },
            detail: format!(
              "{} matrices m{m1} and m{m2} address the exact same 8 SMEM rows (likely missing `(lane >> 3)` / `(lane >> 4)` tile offset).",
              inst.raw_opcode
            ),
            fix: "Verify lanes 0..7, 8..15, 16..23, 24..31 point to distinct 8x8 SMEM subtiles.".into(),
          });
        }

        if is_store {
          let mut from_acc = false;
          let mut seen_regs: [&str; 16] = [""; 16];
          let mut n_seen = 0usize;
          if let Some(src_op) = inst.operands.get(1) {
            src_op.for_each_reg(|r| {
              let is_dup = seen_regs[..n_seen].contains(&r);
              if !is_dup && n_seen < seen_regs.len() {
                seen_regs[n_seen] = r;
                n_seen += 1;
              }
              if is_dup {
                let is_uniform_const = sim
                  .lookup(r, sc)
                  .is_some_and(|id| matches!(sim.state.reg_vals[id], RegVal::Uniform(_)));
                if !is_uniform_const {
                  rep.issues.push(TcIssue {
                    severity: Severity::Reject,
                    line: inst.line,
                    loop_depth: inst.loop_depth,
                    instruction: inst.format_short(),
                    kind: "duplicate-fragment-reg".into(),
                    detail: format!("stmatrix source tuple repeats register '{}' (copy-paste fragment typo).", r),
                    fix: "Pass distinct packed accumulator registers to stmatrix.".into(),
                  });
                }
              }
              if collect_report {
                if let Some(id) = lookup_frag(r, sc) {
                  if matches!(frags[id], FragOrigin::MmaAcc | FragOrigin::PackedFromAcc) {
                    from_acc = true;
                  }
                }
              }
            });
          }
          if collect_report {
            rep.stmatrix_ops.push(MatrixTileOp {
              line: inst.line,
              loop_depth: inst.loop_depth,
              opcode: inst.raw_opcode.to_string(),
              trans,
              x_count,
              bank_ways,
              misaligned_lanes,
              row_stride_bytes,
              from_mma_acc: from_acc,
            });
          }
        } else {
          let mut m_idx = 0usize;
          if let Some(op0) = inst.operands.first() {
            op0.for_each_reg(|r| {
              if r != "_" {
                if let Some(id) = lookup_frag(r, sc) {
                  frags[id] = FragOrigin::LdMatrix {
                    line: inst.line as u32,
                    trans,
                    x_count,
                    matrix_idx: m_idx as u8,
                    bank_ways: bank_ways.min(u32::from(u16::MAX)) as u16,
                  };
                }
              }
              m_idx += 1;
            });
          }
          if collect_report {
            rep.ldmatrix_ops.push(MatrixTileOp {
              line: inst.line,
              loop_depth: inst.loop_depth,
              opcode: inst.raw_opcode.to_string(),
              trans,
              x_count,
              bank_ways,
              misaligned_lanes,
              row_stride_bytes,
              from_mma_acc: false,
            });
          }
        }
        if plan.inst_active[idx] {
          sim.step_inst(inst, sc);
        }
        continue;
      }

      if inst.opcode == "mma" && inst.operands.len() >= 4 {
        let mut check_operand = |op_idx: usize, role: &str| -> Vec<FragOrigin> {
          let mut seen: [&str; 16] = [""; 16];
          let mut n_seen = 0usize;
          let mut origins: Vec<FragOrigin> = if collect_report { Vec::with_capacity(4) } else { Vec::new() };
          let mut ld_tile_seen: [(u32, u8); 16] = [(0, 0); 16];
          let mut n_tiles = 0usize;
          let mut has_trans = false;
          let mut has_norm = false;
          inst.operands[op_idx].for_each_reg(|r| {
            let is_new = !seen[..n_seen].contains(&r);
            if is_new && n_seen < seen.len() {
              seen[n_seen] = r;
              n_seen += 1;
            }
            if !is_new {
              let is_uniform_const = sim
                .lookup(r, sc)
                .is_some_and(|id| matches!(sim.state.reg_vals[id], RegVal::Uniform(_)));
              if !is_uniform_const {
                rep.issues.push(TcIssue {
                  severity: Severity::Reject,
                  line: inst.line,
                  loop_depth: inst.loop_depth,
                  instruction: inst.format_short(),
                  kind: "duplicate-fragment-reg".into(),
                  detail: format!(
                    "mma.sync {role} operand repeats register '{}' within the same fragment tuple.",
                    r
                  ),
                  fix: format!("Pass distinct fragment registers for mma.sync {role}."),
                });
              }
            }
            let orig = lookup_frag(r, sc).map_or(FragOrigin::Unknown, |id| frags[id]);
            if let FragOrigin::LdMatrix { line: ld_line, trans, matrix_idx, .. } = orig {
              if trans {
                has_trans = true;
              } else {
                has_norm = true;
              }
              let key = (ld_line, matrix_idx);
              let tile_new = !ld_tile_seen[..n_tiles].contains(&key);
              if tile_new && n_tiles < ld_tile_seen.len() {
                ld_tile_seen[n_tiles] = key;
                n_tiles += 1;
              }
              if !tile_new && is_new {
                rep.issues.push(TcIssue {
                  severity: Severity::Reject,
                  line: inst.line,
                  loop_depth: inst.loop_depth,
                  instruction: inst.format_short(),
                  kind: "duplicate-matrix-tile-in-mma".into(),
                  detail: format!(
                    "mma.sync {role} operand feeds matrix m{matrix_idx} from ldmatrix (line {ld_line}) multiple times."
                  ),
                  fix: format!("Feed distinct ldmatrix subtile registers into mma.sync {role}."),
                });
              }
            }
            if collect_report {
              origins.push(orig);
            }
          });

          if has_trans && has_norm {
            rep.issues.push(TcIssue {
              severity: Severity::Reject,
              line: inst.line,
              loop_depth: inst.loop_depth,
              instruction: inst.format_short(),
              kind: "mixed-trans-polarity".into(),
              detail: format!(
                "mma.sync {role} operand mixes transposed (.trans) and non-transposed ldmatrix registers in one fragment."
              ),
              fix: format!("Use consistent ldmatrix .trans polarity across all registers of mma.sync {role}."),
            });
          }
          origins
        };

        let a_origins = check_operand(1, "A");
        let b_origins = check_operand(2, "B");
        let mut d_seen: [&str; 16] = [""; 16];
        let mut n_d = 0usize;
        inst.operands[0].for_each_reg(|r| {
          let is_dup = d_seen[..n_d].contains(&r);
          if !is_dup && n_d < d_seen.len() {
            d_seen[n_d] = r;
            n_d += 1;
          }
          if is_dup {
            rep.issues.push(TcIssue {
              severity: Severity::Reject,
              line: inst.line,
              loop_depth: inst.loop_depth,
              instruction: inst.format_short(),
              kind: "duplicate-fragment-reg".into(),
              detail: format!("mma.sync D accumulator repeats destination register '{}'.", r),
              fix: "Use distinct destination registers for mma.sync D.".into(),
            });
          }
        });

        if collect_report {
          let (shape, a_layout, b_layout) = mma_shape_and_layouts(inst);
          rep.mma_ops.push(MmaFragmentOp {
            line: inst.line,
            loop_depth: inst.loop_depth,
            shape,
            a_layout,
            b_layout,
            a_origin: summarize_operand_origins(&a_origins),
            b_origin: summarize_operand_origins(&b_origins),
          });
          for &packed in sr.inst_defs(idx) {
            if let Some(id) = map_frag((packed >> 1) as usize) {
              frags[id] = FragOrigin::MmaAcc;
            }
          }
        } else if track_frags {
          for &packed in sr.inst_defs(idx) {
            if let Some(id) = map_frag((packed >> 1) as usize) {
              frags[id] = FragOrigin::Unknown;
            }
          }
        }
        if plan.inst_active[idx] {
          sim.step_inst(inst, sc);
        }
        continue;
      }

      // Propagate fragment provenance across `mov` (and when collecting full reports, `cvt`/`prmt`/epilogue math).
      if track_frags {
        let defs = sr.inst_defs(idx);
        if !defs.is_empty() {
          if !collect_report {
            // Fast rule mode: only `LdMatrix` origins matter (only scalar `mov` preserves `LdMatrix`).
            let src_orig = if inst.opcode == "mov"
              && inst.operands.len() == 2
              && matches!(inst.operands[1], Operand::Reg(_))
            {
              sr.inst_uses(idx)
                .first()
                .and_then(|&sid| map_frag(sid as usize))
                .map_or(FragOrigin::Unknown, |id| frags[id])
            } else {
              FragOrigin::Unknown
            };
            for &packed in defs {
              if let Some(id) = map_frag((packed >> 1) as usize) {
                frags[id] = src_orig;
              }
            }
          } else if inst.opcode == "mov" && inst.operands.len() == 2 {
            let src_orig = match &inst.operands[1] {
              Operand::Reg(_) => sr
                .inst_uses(idx)
                .first()
                .and_then(|&sid| map_frag(sid as usize))
                .map_or(FragOrigin::Unknown, |id| frags[id]),
              Operand::Vec(_) => {
                let any_acc = sr.inst_uses(idx).iter().any(|&sid| {
                  map_frag(sid as usize)
                    .is_some_and(|id| matches!(frags[id], FragOrigin::MmaAcc | FragOrigin::PackedFromAcc))
                });
                if any_acc { FragOrigin::PackedFromAcc } else { FragOrigin::Unknown }
              }
              _ => FragOrigin::Unknown,
            };
            for &packed in defs {
              if let Some(id) = map_frag((packed >> 1) as usize) {
                frags[id] = src_orig;
              }
            }
          } else if matches!(inst.opcode, "cvt" | "prmt") {
            let any_acc = sr.inst_uses(idx).iter().any(|&sid| {
              map_frag(sid as usize)
                .is_some_and(|id| matches!(frags[id], FragOrigin::MmaAcc | FragOrigin::PackedFromAcc))
            });
            let dst_orig = if any_acc { FragOrigin::PackedFromAcc } else { FragOrigin::Unknown };
            for &packed in defs {
              if let Some(id) = map_frag((packed >> 1) as usize) {
                frags[id] = dst_orig;
              }
            }
          } else {
            let is_acc_arith = matches!(inst.opcode, "mul" | "add" | "sub" | "fma" | "mad" | "max" | "min" | "selp");
            let mut propagated = FragOrigin::Unknown;
            if is_acc_arith {
              for &sid in sr.inst_uses(idx) {
                if let Some(id) = map_frag(sid as usize) {
                  match frags[id] {
                    FragOrigin::MmaAcc => {
                      propagated = FragOrigin::MmaAcc;
                      break;
                    }
                    FragOrigin::PackedFromAcc => propagated = FragOrigin::PackedFromAcc,
                    _ => {}
                  }
                }
              }
            }
            for &packed in defs {
              if let Some(id) = map_frag((packed >> 1) as usize) {
                frags[id] = propagated;
              }
            }
          }
        }
      }
      if plan.inst_active[idx] {
        sim.step_inst(inst, sc);
      }
    }

    // Propagate WarpSim state and fragment provenance ONLY along live forward RPO edges.
    propagate_to_succs(
      kernel,
      &plan.rpo_pos,
      bid,
      &mut sim,
      &mut block_in,
      if track_frags { Some(&mut live_succs) } else { None },
    );
    if track_frags {
      let n_live = live_succs.len();
      for (i, &s) in live_succs.iter().enumerate() {
        if let Some(existing) = &mut frag_in[s] {
          merge_origins(existing, &frags);
        } else if i + 1 == n_live {
          frag_in[s] = Some(std::mem::take(&mut frags));
        } else {
          frag_in[s] = Some(frags.clone());
        }
      }
    }
  }

  rep
}

impl TcLayoutReport {
  pub fn format_pretty(&self) -> String {
    let mut out = format!(
      "tc-report [{}] (warp {}): {} ldmatrix, {} mma.sync, {} stmatrix | {} issue(s)\n",
      self.kernel,
      self.warp_id,
      self.ldmatrix_ops.len(),
      self.mma_ops.len(),
      self.stmatrix_ops.len(),
      self.issues.len()
    );
    for op in self.ldmatrix_ops.iter().take(12) {
      let stride = op
        .row_stride_bytes
        .map_or_else(|| "dyn".into(), |s| format!("{s}B"));
      let pol = if op.trans { "trans" } else { "normal" };
      out.push_str(&format!(
        "  [ldmatrix] L{:<5} d={} x{} {:<6} stride={:<6} banks={}-way misalign={}\n",
        op.line, op.loop_depth, op.x_count, pol, stride, op.bank_ways, op.misaligned_lanes
      ));
    }
    for m in self.mma_ops.iter().take(12) {
      out.push_str(&format!(
        "  [mma     ] L{:<5} d={} {} ({}.{}) A={} | B={}\n",
        m.line, m.loop_depth, m.shape, m.a_layout, m.b_layout, m.a_origin, m.b_origin
      ));
    }
    for op in self.stmatrix_ops.iter().take(8) {
      let stride = op
        .row_stride_bytes
        .map_or_else(|| "dyn".into(), |s| format!("{s}B"));
      let src = if op.from_mma_acc { "mma-acc" } else { "regs" };
      out.push_str(&format!(
        "  [stmatrix] L{:<5} d={} x{} src={:<7} stride={:<6} banks={}-way misalign={}\n",
        op.line, op.loop_depth, op.x_count, src, stride, op.bank_ways, op.misaligned_lanes
      ));
    }
    for iss in &self.issues {
      out.push_str(&format!(
        "  {}[{}] L{}: {} ({})\n",
        iss.severity.as_str().to_ascii_uppercase(),
        iss.kind,
        iss.line,
        iss.detail,
        iss.instruction
      ));
    }
    out
  }

  pub fn to_json(&self) -> String {
    let mut s = format!(
      "{{\"kernel\":{},\"warp_id\":{},\"ldmatrix_count\":{},\"mma_count\":{},\"stmatrix_count\":{},\"ldmatrix\":[",
      json_escape(&self.kernel),
      self.warp_id,
      self.ldmatrix_ops.len(),
      self.mma_ops.len(),
      self.stmatrix_ops.len()
    );
    for (i, op) in self.ldmatrix_ops.iter().enumerate() {
      if i > 0 {
        s.push(',');
      }
      let stride = op.row_stride_bytes.map_or_else(|| "null".into(), |v| v.to_string());
      s.push_str(&format!(
        "{{\"line\":{},\"loop_depth\":{},\"opcode\":{},\"trans\":{},\"x_count\":{},\"bank_ways\":{},\"misaligned_lanes\":{},\"row_stride_bytes\":{stride}}}",
        op.line, op.loop_depth, json_escape(&op.opcode), op.trans, op.x_count, op.bank_ways, op.misaligned_lanes
      ));
    }
    s.push_str("],\"mma\":[");
    for (i, m) in self.mma_ops.iter().enumerate() {
      if i > 0 {
        s.push(',');
      }
      s.push_str(&format!(
        "{{\"line\":{},\"loop_depth\":{},\"shape\":{},\"a_layout\":{},\"b_layout\":{},\"a_origin\":{},\"b_origin\":{}}}",
        m.line,
        m.loop_depth,
        json_escape(&m.shape),
        json_escape(&m.a_layout),
        json_escape(&m.b_layout),
        json_escape(&m.a_origin),
        json_escape(&m.b_origin)
      ));
    }
    s.push_str("],\"stmatrix\":[");
    for (i, op) in self.stmatrix_ops.iter().enumerate() {
      if i > 0 {
        s.push(',');
      }
      let stride = op.row_stride_bytes.map_or_else(|| "null".into(), |v| v.to_string());
      s.push_str(&format!(
        "{{\"line\":{},\"loop_depth\":{},\"opcode\":{},\"trans\":{},\"x_count\":{},\"bank_ways\":{},\"misaligned_lanes\":{},\"row_stride_bytes\":{stride},\"from_mma_acc\":{}}}",
        op.line, op.loop_depth, json_escape(&op.opcode), op.trans, op.x_count, op.bank_ways, op.misaligned_lanes, op.from_mma_acc
      ));
    }
    s.push_str("],\"issues\":[");
    for (i, iss) in self.issues.iter().enumerate() {
      if i > 0 {
        s.push(',');
      }
      s.push_str(&format!(
        "{{\"severity\":{},\"kind\":{},\"line\":{},\"loop_depth\":{},\"instruction\":{},\"detail\":{},\"fix\":{}}}",
        json_escape(iss.severity.as_str()),
        json_escape(&iss.kind),
        iss.line,
        iss.loop_depth,
        json_escape(&iss.instruction),
        json_escape(&iss.detail),
        json_escape(&iss.fix)
      ));
    }
    s.push_str("]}");
    s
  }
}

/// Built-in Tensor Core fragment integrity rule catching duplicate fragment regs, mixed `.trans`
/// polarity, and duplicate `ldmatrix`/`stmatrix` 8-row subtiles across producer & consumer warps.
pub struct TcFragmentMismatchRule;

impl Rule for TcFragmentMismatchRule {
  fn id(&self) -> &str {
    "tc-fragment-mismatch"
  }
  fn summary(&self) -> &str {
    "Verifies ldmatrix/mma.sync/stmatrix fragment provenance, .trans consistency, and distinct subtile mapping"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    if !kernel.caps.has_mma && !kernel.caps.has_ldmatrix && !kernel.caps.has_stmatrix {
      return Vec::new();
    }
    if kernel.blocks.is_empty() || kernel.instructions.is_empty() {
      return Vec::new();
    }
    let plan = WarpCompactPlan::build(kernel, true);
    let ld_compact = LdFragCompact::build(kernel);
    let cta_threads = kernel.directives.threads_per_cta().unwrap_or(0);
    let (probes, n_probes) = probe_warps(cta_threads);
    let mut first_warn: Option<Finding> = None;
    for &wid in &probes[..n_probes] {
      let rep = analyze_tc_fragments_with_plan(kernel, &plan, Some(&ld_compact), wid, false);
      if rep.issues.is_empty() {
        continue;
      }
      let worst_sev = if rep.issues.iter().any(|i| i.severity == Severity::Reject) {
        Severity::Reject
      } else {
        Severity::Warn
      };
      let first = rep
        .issues
        .iter()
        .find(|i| i.severity == worst_sev)
        .unwrap_or(&rep.issues[0]);
      let finding = Finding {
        rule_id: self.id().into(),
        severity: worst_sev,
        kernel: kernel.name.to_string(),
        line: first.line,
        loop_depth: first.loop_depth,
        instruction: first.instruction.clone(),
        count: rep.issues.len(),
        why_slow: first.detail.clone(),
        mgpu_fix: first.fix.clone(),
      };
      if worst_sev == Severity::Reject {
        return vec![finding];
      }
      if first_warn.is_none() {
        first_warn = Some(finding);
      }
    }
    first_warn.into_iter().collect()
  }
}
