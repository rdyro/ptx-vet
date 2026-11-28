use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{BasicBlock, FastHashMap, Instruction, NaturalLoop, RegDeclTable};
use crate::parser::BodyItem;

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
  items: Vec<BodyItem<'a>>,
  scope_parents: &[Option<usize>],
  branch_targets: &FastHashMap<(usize, &'a str), Vec<&'a str>>,
) -> (
  Vec<Instruction<'a>>,
  Vec<usize>,
  Vec<BasicBlock<'a>>,
  Vec<NaturalLoop>,
  Vec<usize>,
  Vec<Option<usize>>,
) {
  let mut instructions: Vec<Instruction<'a>> = Vec::new();
  let mut inst_scopes: Vec<usize> = Vec::new();
  let mut blocks: Vec<BasicBlock<'a>> = Vec::new();
  let mut label_to_block: FastHashMap<(usize, &'a str), usize> = FastHashMap::default();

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
    return (instructions, inst_scopes, blocks, Vec::new(), Vec::new(), Vec::new());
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
      lp.is_mbarrier_spin = compute_is_mbarrier_spin(&instructions, &blocks, &lp.body);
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

  (instructions, inst_scopes, blocks, loops, rpo, doms)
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

pub(crate) fn is_ptx_special_reg(r: &str) -> bool {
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
    "%reserved_smem_offset_",
  ];
  if SPECIAL_PREFIXES.iter().any(|p| r.starts_with(p)) {
    return true;
  }
  if let Some(rest) = r.strip_prefix("%envreg") {
    return !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit());
  }
  if let Some(rest) = r.strip_prefix("%pm") {
    let idx = rest.strip_suffix("_64").unwrap_or(rest);
    return idx.len() == 1 && matches!(idx.as_bytes()[0], b'0'..=b'7');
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

pub(crate) fn has_vec_lane_suffix(name: &str) -> bool {
  strip_vec_lane(name) != name
}

/// Flat-bitset CFG liveness analysis estimating peak simultaneous live 32-bit registers.
/// Uses contiguous `nb * words` bitsets, CSR per-instruction def/use tables, and O(1) incremental
/// live-slot counting for high CPU throughput on multi-thousand-register kernels.
/// Build a shared scoped-register index once per kernel for reuse across correctness rules
/// and the 32-lane warp simulator (eliminating redundant HashMap builds per rule).
pub fn build_scoped_reg_index<'a>(
  instructions: &[Instruction<'a>],
  inst_scopes: &[usize],
  scope_parents: &[Option<usize>],
  reg_decls: &RegDeclTable<'a>,
  entry_defined_regs: &[&'a str],
) -> crate::ir::ScopedRegIndex<'a> {
  let mut decl_map: FastHashMap<(usize, &'a str), u32> = FastHashMap::default();
  let mut use_map: FastHashMap<(usize, &'a str), u32> = FastHashMap::default();
  let mut id_slots: Vec<u32> = Vec::new();
  let mut id_decl_bits: Vec<u32> = Vec::new();
  let mut id_names: Vec<(usize, &'a str)> = Vec::new();
  let mut intern = |r: &'a str, sc: usize| {
    if r == "_" || is_ptx_special_reg(r) {
      return;
    }
    let canon = strip_vec_lane(r);
    if use_map.contains_key(&(sc, canon)) {
      return;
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
    let id = if let Some(&existing) = decl_map.get(&(decl_sc, canon)) {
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
  };
  for &r in entry_defined_regs {
    intern(r, 0);
  }
  for (idx, inst) in instructions.iter().enumerate() {
    let sc = inst_scopes[idx];
    inst.for_each_dst_reg(|r| intern(r, sc));
    inst.for_each_src_reg(|r| intern(r, sc));
  }
  let num_regs = id_slots.len();
  crate::ir::ScopedRegIndex { map: use_map, num_regs, id_slots, id_decl_bits, id_names }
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_cfg_liveness<'a>(
  instructions: &[Instruction<'a>],
  inst_scopes: &[usize],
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
  let mut def_data: Vec<u32> = Vec::with_capacity(n_inst * 2);
  let mut use_offs = Vec::with_capacity(n_inst + 1);
  let mut use_data: Vec<u32> = Vec::with_capacity(n_inst * 3);
  def_offs.push(0u32);
  use_offs.push(0u32);
  for (idx, inst) in instructions.iter().enumerate() {
    let sc = inst_scopes[idx];
    inst.for_each_dst_reg(|r| {
      if let Some(id) = lookup(r, sc) {
        def_data.push((id << 1) | u32::from(has_vec_lane_suffix(r)));
      }
    });
    def_offs.push(def_data.len() as u32);
    inst.for_each_src_reg(|r| {
      if let Some(id) = lookup(r, sc) {
        use_data.push(id);
      }
    });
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
  inst_scopes: &[usize],
  blocks: &[BasicBlock<'a>],
  rpo: &[usize],
  scoped_regs: &crate::ir::ScopedRegIndex<'a>,
  entry_defined_regs: &[&'a str],
) -> u32 {
  let liv = compute_cfg_liveness(
    instructions,
    inst_scopes,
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
