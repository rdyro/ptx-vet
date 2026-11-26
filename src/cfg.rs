use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::ir::{BasicBlock, Instruction, NaturalLoop};
use crate::parser::BodyItem;

/// Scope-aware register declaration table supporting exact names and parameterized `%r<N>` prefixes.
#[derive(Debug, Default)]
pub(crate) struct RegDeclMap<'a> {
  exact: HashMap<(usize, &'a str), u32>,
  param: HashMap<usize, Vec<(&'a str, u32, u32)>>,
}

impl<'a> RegDeclMap<'a> {
  pub(crate) fn insert_exact(&mut self, scope_id: usize, name: &'a str, slots: u32) {
    self.exact.insert((scope_id, name), slots);
  }

  pub(crate) fn insert_param(&mut self, scope_id: usize, prefix: &'a str, count: u32, slots: u32) {
    self.param.entry(scope_id).or_default().push((prefix, count, slots));
  }

  /// Resolve `(decl_scope, slots)` for a register reference from `scope_id`, walking parent scopes.
  pub(crate) fn resolve(
    &self,
    scope_parents: &[Option<usize>],
    mut scope_id: usize,
    name: &str,
  ) -> Option<(usize, u32)> {
    let base = strip_vec_lane(name);
    loop {
      if let Some(&slots) = self.exact.get(&(scope_id, base)) {
        return Some((scope_id, slots));
      }
      if let Some(entries) = self.param.get(&scope_id) {
        let mut best: Option<(usize, u32)> = None;
        for &(prefix, count, slots) in entries {
          if let Some(rest) = base.strip_prefix(prefix) {
            if !rest.is_empty()
              && rest.bytes().all(|b| b.is_ascii_digit())
              && rest.parse::<u32>().ok().is_some_and(|idx| idx < count)
              && best.is_none_or(|(best_len, _)| prefix.len() > best_len)
            {
              best = Some((prefix.len(), slots));
            }
          }
        }
        if let Some((_, slots)) = best {
          return Some((scope_id, slots));
        }
      }
      match scope_parents.get(scope_id).copied().flatten() {
        Some(parent) => scope_id = parent,
        None => return None,
      }
    }
  }

  pub(crate) fn is_declared(
    &self,
    scope_parents: &[Option<usize>],
    scope_id: usize,
    name: &str,
  ) -> bool {
    self.resolve(scope_parents, scope_id, name).is_some()
  }
}

fn resolve_scoped<'a, T: Copy>(
  map: &HashMap<(usize, &'a str), T>,
  scope_parents: &[Option<usize>],
  mut scope_id: usize,
  name: &'a str,
) -> Option<T> {
  loop {
    if let Some(&val) = map.get(&(scope_id, name)) {
      return Some(val);
    }
    match scope_parents.get(scope_id).copied().flatten() {
      Some(parent) => scope_id = parent,
      None => return None,
    }
  }
}

fn resolve_branch_list<'a, 'm>(
  map: &'m HashMap<(usize, &'a str), Vec<&'a str>>,
  scope_parents: &[Option<usize>],
  mut scope_id: usize,
  name: &'a str,
) -> Option<&'m [&'a str]> {
  loop {
    if let Some(vals) = map.get(&(scope_id, name)) {
      return Some(vals.as_slice());
    }
    match scope_parents.get(scope_id).copied().flatten() {
      Some(parent) => scope_id = parent,
      None => return None,
    }
  }
}

#[allow(clippy::type_complexity)]
pub(crate) fn build_cfg_and_loops<'a>(
  items: Vec<BodyItem<'a>>,
  scope_parents: &[Option<usize>],
  branch_targets: &HashMap<(usize, &'a str), Vec<&'a str>>,
) -> (Vec<Instruction<'a>>, Vec<usize>, Vec<BasicBlock<'a>>, Vec<NaturalLoop>, Vec<usize>) {
  let mut instructions: Vec<Instruction<'a>> = Vec::new();
  let mut inst_scopes: Vec<usize> = Vec::new();
  let mut blocks: Vec<BasicBlock<'a>> = Vec::new();
  let mut label_to_block: HashMap<(usize, &'a str), usize> = HashMap::new();

  let mut cur_label: Option<(&'a str, usize)> = None;
  let mut cur_start = 0usize;

  let flush_block = |blocks: &mut Vec<BasicBlock<'a>>,
                     label_to_block: &mut HashMap<(usize, &'a str), usize>,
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

  for item in items {
    match item {
      BodyItem::Label { name, scope_id } => {
        flush_block(&mut blocks, &mut label_to_block, &mut cur_label, &mut cur_start, instructions.len());
        cur_label = Some((name, scope_id));
      }
      BodyItem::Inst { inst, scope_id } => {
        let is_term = inst.is_terminator();
        instructions.push(inst);
        inst_scopes.push(scope_id);
        if is_term {
          flush_block(
            &mut blocks,
            &mut label_to_block,
            &mut cur_label,
            &mut cur_start,
            instructions.len(),
          );
        }
      }
    }
  }
  flush_block(&mut blocks, &mut label_to_block, &mut cur_label, &mut cur_start, instructions.len());

  if blocks.is_empty() {
    return (instructions, inst_scopes, blocks, Vec::new(), Vec::new());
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
          if let Some(target_id) = resolve_scoped(&label_to_block, scope_parents, scope_id, target_lbl) {
            succs.push(target_id);
          }
        } else if let Some(list_lbl) = inst.brx_target_list() {
          if let Some(targets) = resolve_branch_list(branch_targets, scope_parents, scope_id, list_lbl) {
            for &t in targets {
              if let Some(target_id) = resolve_scoped(&label_to_block, scope_parents, scope_id, t) {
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
  let loops = detect_natural_loops(&blocks, &instructions, &doms, &rpo);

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

  let loops = loops
    .into_iter()
    .map(|mut lp| {
      lp.depth = blocks[lp.header].loop_depth;
      lp
    })
    .collect();

  (instructions, inst_scopes, blocks, loops, rpo)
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

fn dominates(header: usize, mut node: usize, idom: &[Option<usize>]) -> bool {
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
  instructions: &[Instruction<'_>],
  idom: &[Option<usize>],
  rpo: &[usize],
) -> Vec<NaturalLoop> {
  let mut by_header: BTreeMap<usize, (BTreeSet<usize>, usize)> = BTreeMap::new();

  for b in blocks {
    if idom[b.id].is_none() {
      continue;
    }
    for &succ in &b.succs {
      if dominates(succ, b.id, idom) {
        let back_line = b
          .inst_range
          .end
          .checked_sub(1)
          .filter(|&i| i >= b.inst_range.start)
          .map_or(0, |i| instructions[i].line);
        let entry = by_header.entry(succ).or_insert_with(|| {
          let mut set = BTreeSet::new();
          set.insert(succ);
          (set, back_line)
        });
        if entry.0.insert(b.id) || b.id == succ {
          let mut stack = vec![b.id];
          while let Some(cur) = stack.pop() {
            if cur == succ {
              continue;
            }
            for &p in &blocks[cur].preds {
              if idom[p].is_some() && entry.0.insert(p) {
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
  for (body, _) in by_header.values() {
    covered.extend(body.iter().copied());
  }
  let mut rpo_pos: HashMap<usize, usize> = HashMap::with_capacity(rpo.len());
  for (pos, &bid) in rpo.iter().enumerate() {
    rpo_pos.insert(bid, pos);
  }
  for scc in tarjan_sccs(blocks, idom) {
    let is_cyclic = scc.len() >= 2 || blocks[scc[0]].succs.contains(&scc[0]);
    if !is_cyclic || scc.iter().all(|b| covered.contains(b)) {
      continue;
    }
    let header = scc
      .iter()
      .copied()
      .min_by_key(|b| rpo_pos.get(b).copied().unwrap_or(usize::MAX))
      .unwrap_or(scc[0]);
    let back_line = scc
      .iter()
      .copied()
      .filter(|&b| blocks[b].succs.contains(&header))
      .filter_map(|b| {
        blocks[b]
          .inst_range
          .end
          .checked_sub(1)
          .filter(|&i| i >= blocks[b].inst_range.start)
          .map(|i| instructions[i].line)
      })
      .next()
      .unwrap_or(0);
    let body: BTreeSet<usize> = scc.into_iter().collect();
    let entry = by_header.entry(header).or_insert_with(|| (BTreeSet::new(), back_line));
    entry.0.extend(body);
  }

  by_header
    .into_iter()
    .map(|(header, (body, back_edge_line))| NaturalLoop { header, body, depth: 1, back_edge_line })
    .collect()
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
  sccs
}

fn is_ptx_special_reg(r: &str) -> bool {
  const SPECIAL_PREFIXES: &[&str] = &[
    "%tid.",
    "%ntid.",
    "%ctaid.",
    "%nctaid.",
    "%clusterid.",
    "%nclusterid.",
    "%cluster_ctaid.",
    "%cluster_nctaid.",
    "%lanemask_",
    "%envreg",
    "%pm",
    "%reserved_smem_offset_",
  ];
  if SPECIAL_PREFIXES.iter().any(|p| r.starts_with(p)) {
    return true;
  }
  matches!(
    r,
    "%tid"
      | "%ntid"
      | "%ctaid"
      | "%nctaid"
      | "%clusterid"
      | "%nclusterid"
      | "%cluster_ctaid"
      | "%cluster_nctaid"
      | "%laneid"
      | "%warpid"
      | "%nwarpid"
      | "%smid"
      | "%nsmid"
      | "%gridid"
      | "%clock"
      | "%clock_hi"
      | "%clock64"
      | "%globaltimer"
      | "%globaltimer_lo"
      | "%globaltimer_hi"
      | "%dynamic_smem_size"
      | "%total_smem_size"
      | "%aggr_smem_size"
      | "%is_explicit_cluster"
      | "%cluster_ctarank"
      | "%cluster_nctarank"
      | "%current_graph_exec"
  )
}

pub(crate) fn strip_vec_lane(name: &str) -> &str {
  match name.rsplit_once('.') {
    Some((lhs, "x" | "y" | "z" | "w" | "r" | "g" | "b" | "a")) => lhs,
    _ => name,
  }
}

fn has_vec_lane_suffix(name: &str) -> bool {
  strip_vec_lane(name) != name
}

/// Bitset-based CFG liveness analysis estimating peak simultaneous live 32-bit registers.
/// Uses a forward reaching-defs pass so predicated/partial-lane writes do not leak live to entry
/// across loops or preceding blocks, while preserving loop-carried values and synthetic free inputs.
pub(crate) fn compute_max_live_32bit_regs<'a>(
  instructions: &[Instruction<'a>],
  inst_scopes: &[usize],
  blocks: &[BasicBlock<'a>],
  rpo: &[usize],
  scope_parents: &[Option<usize>],
  reg_decls: &RegDeclMap<'a>,
  entry_defined_regs: &[&'a str],
) -> u32 {
  if blocks.is_empty() || instructions.is_empty() {
    return 0;
  }

  let mut reg_to_id: HashMap<(usize, &'a str), usize> = HashMap::new();
  let mut id_slots: Vec<u32> = Vec::new();
  let mut intern = |r: &'a str, scope_id: usize| -> Option<usize> {
    if is_ptx_special_reg(r) {
      return None;
    }
    let (decl_scope, slots) = if let Some(found) = reg_decls.resolve(scope_parents, scope_id, r) {
      found
    } else if r.starts_with('%') {
      let prefix = strip_vec_lane(r).trim_end_matches(|c: char| c.is_ascii_digit());
      let s = if prefix == "%p" || prefix == "%pred" {
        0
      } else if matches!(prefix, "%rd" | "%fd" | "%ud" | "%sd") {
        2
      } else {
        1
      };
      (0, s)
    } else {
      return None;
    };
    if slots == 0 {
      return None;
    }
    let canonical = strip_vec_lane(r);
    if let Some(&id) = reg_to_id.get(&(decl_scope, canonical)) {
      return Some(id);
    }
    let id = id_slots.len();
    reg_to_id.insert((decl_scope, canonical), id);
    id_slots.push(slots);
    Some(id)
  };

  let entry_ids: Vec<usize> = entry_defined_regs.iter().filter_map(|&r| intern(r, 0)).collect();
  let mut inst_defs: Vec<Vec<(usize, bool)>> = Vec::with_capacity(instructions.len());
  let mut inst_uses: Vec<Vec<usize>> = Vec::with_capacity(instructions.len());
  for (idx, inst) in instructions.iter().enumerate() {
    let sc = inst_scopes[idx];
    let defs: Vec<(usize, bool)> = inst
      .dst_regs()
      .into_iter()
      .filter_map(|r| intern(r, sc).map(|id| (id, has_vec_lane_suffix(r))))
      .collect();
    let uses: Vec<usize> = inst.src_regs().into_iter().filter_map(|r| intern(r, sc)).collect();
    inst_defs.push(defs);
    inst_uses.push(uses);
  }

  let num_regs = id_slots.len();
  if num_regs == 0 {
    return 0;
  }
  let words = num_regs.div_ceil(64);
  let nb = blocks.len();
  let max_iters = nb.saturating_mul(2).max(256);

  // Forward reaching-defs pass (registers that may already have a definition upon entering each block).
  let mut entry_seed = vec![0u64; words];
  for id in entry_ids {
    entry_seed[id / 64] |= 1u64 << (id % 64);
  }
  let mut blk_gen_def = vec![vec![0u64; words]; nb];
  let mut ever_def = entry_seed.clone();
  for (bid, b) in blocks.iter().enumerate() {
    for idx in b.inst_range.clone() {
      for &(d, _) in &inst_defs[idx] {
        blk_gen_def[bid][d / 64] |= 1u64 << (d % 64);
        ever_def[d / 64] |= 1u64 << (d % 64);
      }
    }
  }
  let mut reach_in = vec![vec![0u64; words]; nb];
  let mut reach_out = vec![vec![0u64; words]; nb];
  let mut rpo_all: Vec<usize> = rpo.to_vec();
  if rpo_all.len() < nb {
    let in_rpo: BTreeSet<usize> = rpo.iter().copied().collect();
    for bid in 0..nb {
      if !in_rpo.contains(&bid) {
        rpo_all.push(bid);
      }
    }
  }
  let mut changed = true;
  let mut iters = 0usize;
  while changed && iters < max_iters {
    changed = false;
    iters += 1;
    for &bid in &rpo_all {
      for w in 0..words {
        let mut in_w = if bid == 0 { entry_seed[w] } else { 0u64 };
        for &p in &blocks[bid].preds {
          in_w |= reach_out[p][w];
        }
        let out_w = in_w | blk_gen_def[bid][w];
        if in_w != reach_in[bid][w] || out_w != reach_out[bid][w] {
          reach_in[bid][w] = in_w;
          reach_out[bid][w] = out_w;
          changed = true;
        }
      }
    }
  }

  // Per-instruction kill decision: unpredicated full write always kills; predicated or first-lane write
  // kills iff no prior definition can reach it (prevents SSA/lane-init leaks back to entry).
  let mut inst_kills: Vec<Vec<usize>> = vec![Vec::new(); instructions.len()];
  let mut cur_reach = vec![0u64; words];
  for (bid, b) in blocks.iter().enumerate() {
    cur_reach.copy_from_slice(&reach_in[bid]);
    for idx in b.inst_range.clone() {
      let is_pred = instructions[idx].predicate.is_some();
      for &(d, is_partial) in &inst_defs[idx] {
        let (w, bit) = (d / 64, 1u64 << (d % 64));
        let had_prior = (cur_reach[w] & bit) != 0;
        if (!is_partial && !is_pred) || !had_prior {
          inst_kills[idx].push(d);
        }
        cur_reach[w] |= bit;
      }
    }
  }

  let mut blk_use = vec![vec![0u64; words]; nb];
  let mut blk_def = vec![vec![0u64; words]; nb];
  for (bid, b) in blocks.iter().enumerate() {
    for idx in b.inst_range.clone() {
      for &u in &inst_uses[idx] {
        let (w, bit) = (u / 64, 1u64 << (u % 64));
        if (blk_def[bid][w] & bit) == 0 {
          blk_use[bid][w] |= bit;
        }
      }
      for &d in &inst_kills[idx] {
        blk_def[bid][d / 64] |= 1u64 << (d % 64);
      }
    }
  }

  let postorder: Vec<usize> = rpo_all.iter().rev().copied().collect();
  let mut live_in = vec![vec![0u64; words]; nb];
  let mut live_out = vec![vec![0u64; words]; nb];
  changed = true;
  iters = 0;
  while changed && iters < max_iters {
    changed = false;
    iters += 1;
    for &bid in &postorder {
      for w in 0..words {
        let mut out_w = 0u64;
        for &s in &blocks[bid].succs {
          out_w |= live_in[s][w];
        }
        // Mask out registers defined elsewhere that cannot yet have been defined at this block boundary.
        out_w &= reach_out[bid][w] | !ever_def[w];
        let in_w = (blk_use[bid][w] | (out_w & !blk_def[bid][w])) & (reach_in[bid][w] | !ever_def[w]);
        if out_w != live_out[bid][w] || in_w != live_in[bid][w] {
          live_out[bid][w] = out_w;
          live_in[bid][w] = in_w;
          changed = true;
        }
      }
    }
  }

  let count_slots = |bits: &[u64]| -> u32 {
    let mut total = 0u32;
    for (w, &word) in bits.iter().enumerate() {
      let mut x = word;
      while x != 0 {
        let tz = x.trailing_zeros() as usize;
        total = total.saturating_add(id_slots[w * 64 + tz]);
        x &= x - 1;
      }
    }
    total
  };

  let mut peak = 0u32;
  let mut cur = vec![0u64; words];
  for (bid, b) in blocks.iter().enumerate() {
    cur.copy_from_slice(&live_out[bid]);
    peak = peak.max(count_slots(&cur));
    for idx in b.inst_range.clone().rev() {
      for &(d, _) in &inst_defs[idx] {
        cur[d / 64] |= 1u64 << (d % 64);
      }
      peak = peak.max(count_slots(&cur));
      for &d in &inst_kills[idx] {
        cur[d / 64] &= !(1u64 << (d % 64));
      }
      for &u in &inst_uses[idx] {
        cur[u / 64] |= 1u64 << (u % 64);
      }
      peak = peak.max(count_slots(&cur));
    }
  }
  peak
}
