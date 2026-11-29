use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{BasicBlock, FastHashMap, Instruction, NaturalLoop, RegDeclTable};

fn resolve_scoped<'a, 'm, T>(
  map: &'m FastHashMap<(usize, &'a str), T>,
  scope_parents: &[Option<usize>],
  mut scope_id: usize,
  name: &'a str,
) -> Option<&'m T> {
  loop {
    if let Some(val) = map.get(&(scope_id, name)) {
      return Some(val);
    }
    match scope_parents.get(scope_id).copied().flatten() {
      Some(parent) => scope_id = parent,
      None => return None,
    }
  }
}

#[allow(clippy::type_complexity)]
pub(crate) fn build_cfg_and_loops<'a>(
  instructions: &mut [Instruction<'a>],
  inst_scopes: &[usize],
  labels: &[(usize, &'a str, usize)],
  scope_parents: &[Option<usize>],
  branch_targets: &FastHashMap<(usize, &'a str), Vec<&'a str>>,
) -> (Vec<BasicBlock<'a>>, Vec<NaturalLoop>, Vec<usize>, Vec<Option<usize>>) {
  let mut blocks: Vec<BasicBlock<'a>> = Vec::with_capacity(labels.len().saturating_mul(2).max(4));
  let mut label_to_block: FastHashMap<(usize, &'a str), usize> =
    FastHashMap::with_capacity_and_hasher(labels.len(), Default::default());

  let mut cur_label: Option<(&'a str, usize)> = None;
  let mut cur_start = 0usize;

  let flush_block = |blocks: &mut Vec<BasicBlock<'a>>,
                     label_to_block: &mut FastHashMap<(usize, &'a str), usize>,
                     cur_label: &mut Option<(&'a str, usize)>,
                     cur_start: &mut usize,
                     cur_end: usize| {
    if cur_label.is_some() || *cur_start < cur_end {
      let id = blocks.len();
      let lbl_name = cur_label.map(|(lbl, sid)| {
        label_to_block.insert((sid, lbl), id);
        lbl
      });
      blocks.push(BasicBlock {
        id,
        label: lbl_name,
        inst_range: *cur_start..cur_end,
        succs: Vec::new(),
        preds: Vec::new(),
        loop_depth: 0,
      });
      *cur_label = None;
      *cur_start = cur_end;
    }
  };

  let mut li = 0usize;
  for (idx, inst) in instructions.iter().enumerate() {
    while li < labels.len() && labels[li].0 == idx {
      flush_block(&mut blocks, &mut label_to_block, &mut cur_label, &mut cur_start, idx);
      cur_label = Some((labels[li].1, labels[li].2));
      li += 1;
    }
    if inst.is_terminator() {
      flush_block(&mut blocks, &mut label_to_block, &mut cur_label, &mut cur_start, idx + 1);
    }
  }
  while li < labels.len() {
    flush_block(&mut blocks, &mut label_to_block, &mut cur_label, &mut cur_start, instructions.len());
    cur_label = Some((labels[li].1, labels[li].2));
    li += 1;
  }
  flush_block(&mut blocks, &mut label_to_block, &mut cur_label, &mut cur_start, instructions.len());

  if blocks.is_empty() {
    return (blocks, Vec::new(), Vec::new(), Vec::new());
  }

  let n = blocks.len();
  for (id, block) in blocks.iter_mut().enumerate() {
    let range = block.inst_range.clone();
    for idx in range.clone() {
      instructions[idx].block_id = id;
    }
    let last_idx = range.end.checked_sub(1).filter(|&i| i >= range.start);
    let mut succs = Vec::new();
    match last_idx {
      Some(li) => {
        let inst = &instructions[li];
        let scope_id = inst_scopes[li];
        if let Some(target_lbl) = inst.branch_target() {
          if let Some(&target_id) = resolve_scoped(&label_to_block, scope_parents, scope_id, target_lbl) {
            succs.push(target_id);
          }
        } else if let Some(list_lbl) = inst.brx_target_list() {
          if let Some(targets) = resolve_scoped(branch_targets, scope_parents, scope_id, list_lbl) {
            for &t in targets {
              if let Some(&target_id) = resolve_scoped(&label_to_block, scope_parents, scope_id, t) {
                if !succs.contains(&target_id) {
                  succs.push(target_id);
                }
              }
            }
          }
        }
        if !inst.is_unconditional_terminator() && id + 1 < n {
          let next_id = id + 1;
          if !succs.contains(&next_id) {
            succs.push(next_id);
          }
        }
      }
      None => {
        if id + 1 < n {
          succs.push(id + 1);
        }
      }
    }
    block.succs = succs;
  }

  for id in 0..n {
    let succs = blocks[id].succs.clone();
    for s in succs {
      blocks[s].preds.push(id);
    }
  }

  let (doms, rpo) = compute_dominators(&blocks);
  let loops = detect_natural_loops(&blocks, &doms, &rpo);

  for lp in &loops {
    for &b in &lp.body {
      blocks[b].loop_depth += 1;
    }
  }
  for b in &blocks {
    for idx in b.inst_range.clone() {
      instructions[idx].loop_depth = b.loop_depth;
    }
  }

  let mut loops: Vec<NaturalLoop> = loops
    .into_iter()
    .map(|mut lp| {
      lp.depth = blocks[lp.header].loop_depth;
      lp.is_mbarrier_spin = compute_is_mbarrier_spin(instructions, &blocks, &lp.body);
      lp
    })
    .collect();
  for i in 0..loops.len() {
    let hdr = loops[i].header;
    let has_nested = loops.iter().any(|other| {
      other.header != hdr && !other.is_mbarrier_spin && loops[i].body.contains(&other.header)
    });
    loops[i].has_nested_compute = has_nested;
  }

  (blocks, loops, rpo, doms)
}

fn compute_is_mbarrier_spin(
  instructions: &[Instruction<'_>],
  blocks: &[BasicBlock<'_>],
  body: &BTreeSet<usize>,
) -> bool {
  let mut has_mbarrier_wait = false;
  let mut inst_count = 0usize;
  for &bid in body {
    for inst in &instructions[blocks[bid].inst_range.clone()] {
      inst_count += 1;
      if inst_count > 20 {
        return false;
      }
      if inst.opcode == "mbarrier" && (inst.has_mod("try_wait") || inst.has_mod("test_wait")) {
        has_mbarrier_wait = true;
      } else if matches!(
        inst.opcode,
        "ld"
          | "st"
          | "cp"
          | "atom"
          | "red"
          | "mma"
          | "wgmma"
          | "tcgen05"
          | "tcgen06"
          | "ldmatrix"
          | "stmatrix"
          | "fma"
          | "mad"
          | "mul"
          | "div"
          | "rem"
          | "call"
      ) || (matches!(inst.opcode, "bar" | "barrier") && !inst.has_mod("warp"))
      {
        return false;
      }
    }
  }
  has_mbarrier_wait
}

/// Iterative Cooper-Harvey-Kennedy dominator computation using an explicit DFS stack.
fn compute_dominators(blocks: &[BasicBlock<'_>]) -> (Vec<Option<usize>>, Vec<usize>) {
  let n = blocks.len();
  let mut visited = vec![false; n];
  let mut postorder = Vec::with_capacity(n);

  let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
  visited[0] = true;
  while let Some((u, next_idx)) = stack.last_mut() {
    let u_val = *u;
    if *next_idx < blocks[u_val].succs.len() {
      let v = blocks[u_val].succs[*next_idx];
      *next_idx += 1;
      if !visited[v] {
        visited[v] = true;
        stack.push((v, 0));
      }
    } else {
      postorder.push(u_val);
      stack.pop();
    }
  }

  let mut rpo = postorder;
  rpo.reverse();
  let mut rpo_num = vec![usize::MAX; n];
  for (i, &b) in rpo.iter().enumerate() {
    rpo_num[b] = i;
  }

  let mut idom: Vec<Option<usize>> = vec![None; n];
  idom[0] = Some(0);

  let intersect = |mut b1: usize, mut b2: usize, idom: &[Option<usize>], rpo_num: &[usize]| -> usize {
    while b1 != b2 {
      while rpo_num[b1] > rpo_num[b2] {
        b1 = idom[b1].unwrap_or(0);
      }
      while rpo_num[b2] > rpo_num[b1] {
        b2 = idom[b2].unwrap_or(0);
      }
    }
    b1
  };

  let mut changed = true;
  while changed {
    changed = false;
    for &b in rpo.iter().skip(1) {
      let mut new_idom: Option<usize> = None;
      for &p in &blocks[b].preds {
        if idom[p].is_some() {
          new_idom = Some(match new_idom {
            None => p,
            Some(cur) => intersect(p, cur, &idom, &rpo_num),
          });
        }
      }
      if new_idom.is_some() && idom[b] != new_idom {
        idom[b] = new_idom;
        changed = true;
      }
    }
  }
  (idom, rpo)
}

pub(crate) fn dominates(header: usize, mut node: usize, idom: &[Option<usize>]) -> bool {
  if idom[node].is_none() {
    return false;
  }
  loop {
    if node == header {
      return true;
    }
    match idom[node] {
      Some(parent) if parent != node => node = parent,
      _ => return false,
    }
  }
}

fn detect_natural_loops(
  blocks: &[BasicBlock<'_>],
  idom: &[Option<usize>],
  rpo: &[usize],
) -> Vec<NaturalLoop> {
  let mut by_header: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();

  for b in blocks {
    if idom[b.id].is_none() {
      continue;
    }
    for &succ in &b.succs {
      if dominates(succ, b.id, idom) {
        let entry = by_header.entry(succ).or_insert_with(|| {
          let mut set = BTreeSet::new();
          set.insert(succ);
          set
        });
        if entry.insert(b.id) || b.id == succ {
          let mut stack = vec![b.id];
          while let Some(cur) = stack.pop() {
            if cur == succ {
              continue;
            }
            for &p in &blocks[cur].preds {
              if idom[p].is_some() && entry.insert(p) {
                stack.push(p);
              }
            }
          }
        }
      }
    }
  }

  // Tarjan SCC fallback: catch irreducible / mid-entry loops missed by single-dominator back-edges.
  let mut covered: BTreeSet<usize> = BTreeSet::new();
  for body in by_header.values() {
    covered.extend(body.iter().copied());
  }
  let mut rpo_pos: Vec<usize> = vec![usize::MAX; blocks.len()];
  for (pos, &bid) in rpo.iter().enumerate() {
    rpo_pos[bid] = pos;
  }
  let mut out: Vec<NaturalLoop> = by_header
    .into_iter()
    .map(|(header, body)| NaturalLoop {
      header,
      body,
      depth: 1,
      is_mbarrier_spin: false,
      has_nested_compute: false,
    })
    .collect();
  for scc in tarjan_sccs(blocks, idom) {
    let is_cyclic = scc.len() >= 2 || blocks[scc[0]].succs.contains(&scc[0]);
    if !is_cyclic || scc.iter().all(|b| covered.contains(b)) {
      continue;
    }
    let header = scc.iter().copied().min_by_key(|&b| rpo_pos[b]).unwrap_or(scc[0]);
    out.push(NaturalLoop {
      header,
      body: scc.into_iter().collect(),
      depth: 1,
      is_mbarrier_spin: false,
      has_nested_compute: false,
    });
  }

  out
}

fn tarjan_sccs(blocks: &[BasicBlock<'_>], idom: &[Option<usize>]) -> Vec<Vec<usize>> {
  let n = blocks.len();
  let mut index = vec![usize::MAX; n];
  let mut lowlink = vec![0usize; n];
  let mut on_stack = vec![false; n];
  let mut tarjan_stack: Vec<usize> = Vec::new();
  let mut cur_idx = 0usize;
  let mut sccs = Vec::new();

  for start in 0..n {
    if idom[start].is_none() || index[start] != usize::MAX {
      continue;
    }
    // Iterative Tarjan DFS: `(node, next_succ_idx)`.
    let mut call_stack: Vec<(usize, usize)> = vec![(start, 0)];
    index[start] = cur_idx;
    lowlink[start] = cur_idx;
    cur_idx += 1;
    tarjan_stack.push(start);
    on_stack[start] = true;

    while let Some((v, si)) = call_stack.last_mut() {
      let v_id = *v;
      if *si < blocks[v_id].succs.len() {
        let w = blocks[v_id].succs[*si];
        *si += 1;
        if idom[w].is_none() {
          continue;
        }
        if index[w] == usize::MAX {
          index[w] = cur_idx;
          lowlink[w] = cur_idx;
          cur_idx += 1;
          tarjan_stack.push(w);
          on_stack[w] = true;
          call_stack.push((w, 0));
        } else if on_stack[w] {
          lowlink[v_id] = lowlink[v_id].min(index[w]);
        }
      } else {
        call_stack.pop();
        if let Some(&(parent, _)) = call_stack.last() {
          lowlink[parent] = lowlink[parent].min(lowlink[v_id]);
        }
        if lowlink[v_id] == index[v_id] {
          if tarjan_stack.last() == Some(&v_id) && !blocks[v_id].succs.contains(&v_id) {
            tarjan_stack.pop();
            on_stack[v_id] = false;
          } else {
            let mut comp = Vec::new();
            while let Some(w) = tarjan_stack.pop() {
              on_stack[w] = false;
              comp.push(w);
              if w == v_id {
                break;
              }
            }
            sccs.push(comp);
          }
        }
      }
    }
  }
  sccs
}

#[inline]
pub(crate) fn is_ptx_special_reg(r: &str) -> bool {
  let b = r.as_bytes();
  // Fast reject normal virtual regs (`%r0`, `%f12`, `%p0`, `%rd5`, `%r_foo`) in 3 instructions.
  if b.len() < 4 || b[0] != b'%' || !b[2].is_ascii_lowercase() {
    return false;
  }
  match b[1] {
    b't' => r.starts_with("%tid.") || matches!(r, "%tid" | "%total_smem_size"),
    b'n' => {
      r.starts_with("%ntid.")
        || r.starts_with("%nctaid.")
        || r.starts_with("%nclusterid.")
        || matches!(r, "%ntid" | "%nctaid" | "%nclusterid" | "%nwarpid" | "%nsmid")
    }
    b'c' => {
      r.starts_with("%ctaid.")
        || r.starts_with("%clusterid.")
        || r.starts_with("%cluster_ctaid.")
        || r.starts_with("%cluster_nctaid.")
        || matches!(
          r,
          "%ctaid"
            | "%clusterid"
            | "%cluster_ctaid"
            | "%cluster_nctaid"
            | "%clock"
            | "%clock_hi"
            | "%clock64"
            | "%cluster_ctarank"
            | "%cluster_nctarank"
            | "%current_graph_exec"
        )
    }
    b'l' => r == "%laneid" || r.starts_with("%lanemask_"),
    b'w' => r == "%warpid",
    b's' => r == "%smid",
    b'g' => matches!(r, "%gridid" | "%globaltimer" | "%globaltimer_lo" | "%globaltimer_hi"),
    b'd' => r == "%dynamic_smem_size",
    b'a' => r == "%aggr_smem_size",
    b'i' => r == "%is_explicit_cluster",
    b'r' => r.starts_with("%reserved_smem_offset_"),
    b'e' => r
      .strip_prefix("%envreg")
      .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|c| c.is_ascii_digit())),
    b'p' => r.strip_prefix("%pm").is_some_and(|rest| {
      let idx = rest.strip_suffix("_64").unwrap_or(rest);
      idx.len() == 1 && matches!(idx.as_bytes()[0], b'0'..=b'7')
    }),
    _ => false,
  }
}

#[inline]
pub(crate) fn strip_vec_lane(name: &str) -> &str {
  let b = name.as_bytes();
  if b.len() >= 2
    && b[b.len() - 2] == b'.'
    && matches!(b[b.len() - 1], b'x' | b'y' | b'z' | b'w' | b'r' | b'g' | b'b' | b'a')
  {
    &name[..b.len() - 2]
  } else {
    name
  }
}

#[inline]
pub(crate) fn has_vec_lane_suffix(name: &str) -> bool {
  strip_vec_lane(name).len() != name.len()
}

#[inline]
fn special_reg_bit(r: &str) -> u16 {
  use crate::ir::*;
  match r {
    "%tid.x" => SPEC_TID_X,
    "%tid.y" => SPEC_TID_Y,
    "%tid.z" => SPEC_TID_Z,
    "%laneid" => SPEC_LANEID,
    "%ctaid.x" => SPEC_CTAID_X,
    "%ctaid.y" => SPEC_CTAID_Y,
    "%ctaid.z" => SPEC_CTAID_Z,
    "%nctaid.x" => SPEC_NCTAID_X,
    "%nctaid.y" => SPEC_NCTAID_Y,
    "%nctaid.z" => SPEC_NCTAID_Z,
    "%ntid.x" | "%ntid.y" | "%ntid.z" | "%warpid" | "%nwarpid" => SPEC_CTA_SMALL_OTHER,
    _ => 0,
  }
}

/// Build a shared scoped-register index + flat per-instruction def/use CSR once per kernel
/// for reuse across liveness, correctness rules, and the 32-lane warp simulator.
pub fn build_scoped_reg_index<'a>(
  instructions: &[Instruction<'a>],
  inst_scopes: &[usize],
  scope_parents: &[Option<usize>],
  reg_decls: &RegDeclTable<'a>,
  entry_defined_regs: &[&'a str],
) -> crate::ir::ScopedRegIndex<'a> {
  let n_inst = instructions.len();
  let single_scope = scope_parents.len() <= 1;
  let est = (n_inst / 2).clamp(32, 1024);
  let mut decl_map: FastHashMap<(usize, &'a str), u32> = if single_scope {
    FastHashMap::default()
  } else {
    FastHashMap::with_capacity_and_hasher(est, Default::default())
  };
  let mut use_map: FastHashMap<(usize, &'a str), u32> =
    FastHashMap::with_capacity_and_hasher(est, Default::default());
  let mut id_slots: Vec<u32> = Vec::with_capacity(est);
  let mut id_decl_bits: Vec<u32> = Vec::with_capacity(est);
  let mut id_names: Vec<(usize, &'a str)> = Vec::with_capacity(est);
  let mut intern = |r: &'a str, sc: usize| -> Option<(u32, bool)> {
    if r == "_" || is_ptx_special_reg(r) {
      return None;
    }
    let canon = strip_vec_lane(r);
    let has_lane = canon.len() != r.len();
    if let Some(&existing) = use_map.get(&(sc, canon)) {
      return Some((existing, has_lane));
    }
    let (decl_sc, slots, decl_bits) =
      if let Some((s, sl, bits)) = reg_decls.resolve(scope_parents, sc, canon) {
        (s, sl, bits)
      } else if canon.starts_with('%') {
        let prefix = canon.trim_end_matches(|c: char| c.is_ascii_digit());
        let sl = if prefix == "%p" || prefix == "%pred" {
          0
        } else if matches!(prefix, "%rd" | "%fd" | "%ud" | "%sd") {
          2
        } else {
          1
        };
        (0, sl, 0)
      } else {
        (0, u32::MAX, 0)
      };
    let id = if single_scope {
      let next = id_slots.len() as u32;
      id_slots.push(slots);
      id_decl_bits.push(decl_bits);
      id_names.push((decl_sc, canon));
      next
    } else if let Some(&existing) = decl_map.get(&(decl_sc, canon)) {
      existing
    } else {
      let next = id_slots.len() as u32;
      decl_map.insert((decl_sc, canon), next);
      id_slots.push(slots);
      id_decl_bits.push(decl_bits);
      id_names.push((decl_sc, canon));
      next
    };
    use_map.insert((sc, canon), id);
    Some((id, has_lane))
  };
  for &r in entry_defined_regs {
    let _ = intern(r, 0);
  }
  let mut inst_def_offs = Vec::with_capacity(n_inst + 1);
  let mut inst_def_data = Vec::with_capacity(n_inst + (n_inst >> 2));
  let mut inst_use_offs = Vec::with_capacity(n_inst + 1);
  let mut inst_use_data = Vec::with_capacity(n_inst.saturating_mul(2));
  let mut inst_pred_id = vec![u32::MAX; n_inst];
  let mut inst_special_srcs = vec![0u16; n_inst];
  inst_def_offs.push(0u32);
  inst_use_offs.push(0u32);
  for (idx, inst) in instructions.iter().enumerate() {
    let sc = inst_scopes[idx];
    inst.for_each_dst_reg(|r| {
      if let Some((id, has_lane)) = intern(r, sc) {
        inst_def_data.push((id << 1) | u32::from(has_lane));
      }
    });
    inst_def_offs.push(inst_def_data.len() as u32);
    if let Some(p) = &inst.predicate {
      if p.reg != "_" {
        if let Some((id, _)) = intern(p.reg, sc) {
          inst_pred_id[idx] = id;
        }
      }
    }
    let mut spec = 0u16;
    inst.for_each_data_src_reg(|r| {
      if let Some((id, _)) = intern(r, sc) {
        inst_use_data.push(id);
      } else if r.starts_with('%') {
        spec |= special_reg_bit(r);
      }
    });
    inst_special_srcs[idx] = spec;
    inst_use_offs.push(inst_use_data.len() as u32);
  }
  let num_regs = id_slots.len();
  crate::ir::ScopedRegIndex {
    map: use_map,
    num_regs,
    id_slots,
    id_decl_bits,
    id_names,
    inst_def_offs,
    inst_def_data,
    inst_use_offs,
    inst_use_data,
    inst_pred_id,
    inst_special_srcs,
  }
}

/// Shared CFG reaching-defs + backward liveness result reused by `compute_max_live_32bit_regs`,
/// `liveness_report`, `reg_alloc`, and `ScopedRegCollisionRule`.
pub(crate) struct CfgLiveness<'a> {
  pub num_regs: usize,
  pub words: usize,
  pub id_slots: Vec<u32>,
  pub id_names: Vec<(usize, &'a str)>,
  pub def_offs: Vec<u32>,
  /// Packed `(reg_id << 1) | kills`, where `kills == 1` iff the def kills any prior value of `reg_id`.
  pub def_data: Vec<u32>,
  pub use_offs: Vec<u32>,
  pub use_data: Vec<u32>,
  pub live_in: Vec<u64>,
  pub live_out: Vec<u64>,
}

pub(crate) fn compute_cfg_liveness<'a>(
  instructions: &[Instruction<'a>],
  blocks: &[BasicBlock<'a>],
  rpo: &[usize],
  scoped_regs: &crate::ir::ScopedRegIndex<'a>,
  entry_defined_regs: &[&'a str],
  include_predicates: bool,
) -> CfgLiveness<'a> {
  if blocks.is_empty() || instructions.is_empty() || scoped_regs.num_regs == 0 {
    return CfgLiveness {
      num_regs: 0,
      words: 1,
      id_slots: Vec::new(),
      id_names: Vec::new(),
      def_offs: Vec::new(),
      def_data: Vec::new(),
      use_offs: Vec::new(),
      use_data: Vec::new(),
      live_in: Vec::new(),
      live_out: Vec::new(),
    };
  }

  let mut raw_to_liv = vec![u32::MAX; scoped_regs.num_regs];
  let mut id_slots: Vec<u32> = Vec::with_capacity(scoped_regs.num_regs);
  let mut id_names: Vec<(usize, &'a str)> = Vec::with_capacity(scoped_regs.num_regs);
  for (raw_id, slot) in raw_to_liv.iter_mut().enumerate() {
    let slots = scoped_regs.id_slots[raw_id];
    if slots == u32::MAX || (slots == 0 && !include_predicates) {
      continue;
    }
    *slot = id_slots.len() as u32;
    id_slots.push(slots);
    id_names.push(scoped_regs.id_names[raw_id]);
  }
  let lookup = |r: &str, scope_id: usize| -> Option<u32> {
    let raw = scoped_regs.lookup(r, scope_id)?;
    let lid = raw_to_liv[raw];
    (lid != u32::MAX).then_some(lid)
  };

  let entry_ids: Vec<u32> = entry_defined_regs.iter().filter_map(|&r| lookup(r, 0)).collect();
  let n_inst = instructions.len();
  let mut def_offs = Vec::with_capacity(n_inst + 1);
  let mut def_data: Vec<u32> = Vec::with_capacity(scoped_regs.inst_def_data.len());
  let mut use_offs = Vec::with_capacity(n_inst + 1);
  let mut use_data: Vec<u32> = Vec::with_capacity(scoped_regs.inst_use_data.len());
  def_offs.push(0u32);
  use_offs.push(0u32);
  for idx in 0..n_inst {
    for &packed in scoped_regs.inst_defs(idx) {
      let lid = raw_to_liv[(packed >> 1) as usize];
      if lid != u32::MAX {
        def_data.push((lid << 1) | (packed & 1));
      }
    }
    def_offs.push(def_data.len() as u32);
    let pid = scoped_regs.inst_pred_id[idx];
    if pid != u32::MAX {
      let lid = raw_to_liv[pid as usize];
      if lid != u32::MAX {
        use_data.push(lid);
      }
    }
    for &raw in scoped_regs.inst_uses(idx) {
      let lid = raw_to_liv[raw as usize];
      if lid != u32::MAX {
        use_data.push(lid);
      }
    }
    use_offs.push(use_data.len() as u32);
  }

  let num_regs = id_slots.len();
  if num_regs == 0 {
    return CfgLiveness {
      num_regs: 0,
      words: 1,
      id_slots,
      id_names,
      def_offs,
      def_data,
      use_offs,
      use_data,
      live_in: Vec::new(),
      live_out: Vec::new(),
    };
  }
  let words = num_regs.div_ceil(64);
  let nb = blocks.len();
  let total_words = nb * words;
  let max_iters = nb.saturating_mul(2).max(256);

  // Forward reaching-defs pass using contiguous flat bitsets + RPO dirty worklist.
  let mut entry_seed = vec![0u64; words];
  for id in entry_ids {
    entry_seed[(id as usize) / 64] |= 1u64 << ((id as usize) % 64);
  }
  let mut blk_gen_def = vec![0u64; total_words];
  let mut ever_def = entry_seed.clone();
  for (bid, b) in blocks.iter().enumerate() {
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
  let mut reach_in = vec![0u64; total_words];
  let mut reach_out = vec![0u64; total_words];
  let mut rpo_all: Vec<usize> = rpo.to_vec();
  if rpo_all.len() < nb {
    let mut in_rpo = vec![false; nb];
    for &b in rpo {
      in_rpo[b] = true;
    }
    for (bid, &present) in in_rpo.iter().enumerate() {
      if !present {
        rpo_all.push(bid);
      }
    }
  }
  let mut dirty = vec![true; nb];
  let mut any_dirty = true;
  let mut iters = 0usize;
  let mut tmp = vec![0u64; words];
  while any_dirty && iters < max_iters {
    any_dirty = false;
    iters += 1;
    for &bid in &rpo_all {
      if !dirty[bid] {
        continue;
      }
      dirty[bid] = false;
      let row = bid * words;
      if bid == 0 {
        tmp.copy_from_slice(&entry_seed);
      } else {
        tmp.fill(0);
      }
      for &p in &blocks[bid].preds {
        let prow = p * words;
        for w in 0..words {
          tmp[w] |= reach_out[prow + w];
        }
      }
      let mut out_changed = false;
      for w in 0..words {
        let in_w = tmp[w];
        let out_w = in_w | blk_gen_def[row + w];
        reach_in[row + w] = in_w;
        if out_w != reach_out[row + w] {
          reach_out[row + w] = out_w;
          out_changed = true;
        }
      }
      if out_changed {
        for &s in &blocks[bid].succs {
          dirty[s] = true;
          any_dirty = true;
        }
      }
    }
  }

  // Per-instruction kill decision packed in-place into `def_data` (low bit = kills).
  let mut cur_reach = vec![0u64; words];
  for (bid, b) in blocks.iter().enumerate() {
    let row = bid * words;
    cur_reach.copy_from_slice(&reach_in[row..row + words]);
    for idx in b.inst_range.clone() {
      let is_pred = instructions[idx].predicate.is_some();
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
  for (bid, b) in blocks.iter().enumerate() {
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
  dirty.fill(true);
  any_dirty = true;
  iters = 0;
  while any_dirty && iters < max_iters {
    any_dirty = false;
    iters += 1;
    for &bid in &postorder {
      if !dirty[bid] {
        continue;
      }
      dirty[bid] = false;
      let row = bid * words;
      tmp.fill(0);
      for &s in &blocks[bid].succs {
        let srow = s * words;
        for w in 0..words {
          tmp[w] |= live_in[srow + w];
        }
      }
      let mut in_changed = false;
      for w in 0..words {
        let undef_mask = !ever_def[w];
        let out_w = tmp[w] & (reach_out[row + w] | undef_mask);
        let in_w = (blk_use[row + w] | (out_w & !blk_def[row + w])) & (reach_in[row + w] | undef_mask);
        live_out[row + w] = out_w;
        if in_w != live_in[row + w] {
          live_in[row + w] = in_w;
          in_changed = true;
        }
      }
      if in_changed {
        for &p in &blocks[bid].preds {
          dirty[p] = true;
          any_dirty = true;
        }
      }
    }
  }

  CfgLiveness {
    num_regs,
    words,
    id_slots,
    id_names,
    def_offs,
    def_data,
    use_offs,
    use_data,
    live_in,
    live_out,
  }
}

pub(crate) fn compute_max_live_32bit_regs<'a>(
  instructions: &[Instruction<'a>],
  blocks: &[BasicBlock<'a>],
  rpo: &[usize],
  scoped_regs: &crate::ir::ScopedRegIndex<'a>,
  entry_defined_regs: &[&'a str],
) -> u32 {
  let liv = compute_cfg_liveness(
    instructions,
    blocks,
    rpo,
    scoped_regs,
    entry_defined_regs,
    false,
  );
  if liv.num_regs == 0 {
    return 0;
  }

  let mut peak = 0u32;
  let mut cur = vec![0u64; liv.words];
  let mut newly_added: Vec<usize> = Vec::new();
  for (bid, b) in blocks.iter().enumerate() {
    let row = bid * liv.words;
    cur.copy_from_slice(&liv.live_out[row..row + liv.words]);
    let mut cur_slots = 0u32;
    for (w, &word) in cur.iter().enumerate() {
      let mut x = word;
      while x != 0 {
        let tz = x.trailing_zeros() as usize;
        cur_slots = cur_slots.saturating_add(liv.id_slots[w * 64 + tz]);
        x &= x - 1;
      }
    }
    peak = peak.max(cur_slots);
    for idx in b.inst_range.clone().rev() {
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
      peak = peak.max(cur_slots);
      // Clear every killing def AND every dead def that was only temporarily added for this inst's output slot.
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
      peak = peak.max(cur_slots);
    }
  }
  peak
}
