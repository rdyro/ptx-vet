use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::ir::{BasicBlock, Instruction, NaturalLoop};
use crate::parser::BodyItem;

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

pub(crate) fn build_cfg_and_loops<'a>(
  items: Vec<BodyItem<'a>>,
  scope_parents: &[Option<usize>],
  branch_targets: &HashMap<(usize, &'a str), Vec<&'a str>>,
) -> (Vec<Instruction<'a>>, Vec<BasicBlock<'a>>, Vec<NaturalLoop>) {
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
    return (instructions, blocks, Vec::new());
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

  let doms = compute_dominators(&blocks);
  let loops = detect_natural_loops(&blocks, &instructions, &doms);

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

  (instructions, blocks, loops)
}

/// Iterative Cooper-Harvey-Kennedy dominator computation using an explicit DFS stack.
fn compute_dominators(blocks: &[BasicBlock<'_>]) -> Vec<Option<usize>> {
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
  idom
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

  by_header
    .into_iter()
    .map(|(header, (body, back_edge_line))| NaturalLoop { header, body, depth: 1, back_edge_line })
    .collect()
}

fn is_special_or_pred_reg(r: &str) -> bool {
  if !r.starts_with('%') {
    return true;
  }
  if r.contains('.') {
    return true; // %tid.x, %ctaid.x, %ntid.x, etc.
  }
  matches!(
    r,
    "%laneid" | "%warpid" | "%nwarpid" | "%smid" | "%nsmid" | "%clock" | "%clock64" | "%globaltimer" | "%pm0"
  )
}

fn lookup_reg_slots(name: &str, reg_widths: &HashMap<&str, u32>) -> u32 {
  if is_special_or_pred_reg(name) {
    return 0;
  }
  if let Some(&w) = reg_widths.get(name) {
    return w;
  }
  let prefix = name.trim_end_matches(|c: char| c.is_ascii_digit());
  if let Some(&w) = reg_widths.get(prefix) {
    return w;
  }
  if prefix == "%p" || prefix == "%pred" {
    0
  } else if prefix == "%rd" || prefix == "%fd" || prefix == "%ud" || prefix == "%sd" {
    2
  } else {
    1
  }
}

/// Bitset-based backward CFG liveness analysis estimating peak simultaneous live 32-bit registers.
pub(crate) fn compute_max_live_32bit_regs<'a>(
  instructions: &[Instruction<'a>],
  blocks: &[BasicBlock<'a>],
  reg_widths: &HashMap<&'a str, u32>,
) -> u32 {
  if blocks.is_empty() || instructions.is_empty() {
    return 0;
  }

  let mut reg_to_id: HashMap<&'a str, usize> = HashMap::new();
  let mut id_slots: Vec<u32> = Vec::new();
  let mut intern = |r: &'a str| -> Option<usize> {
    let slots = lookup_reg_slots(r, reg_widths);
    if slots == 0 {
      return None;
    }
    if let Some(&id) = reg_to_id.get(r) {
      return Some(id);
    }
    let id = id_slots.len();
    reg_to_id.insert(r, id);
    id_slots.push(slots);
    Some(id)
  };

  let mut inst_defs: Vec<Vec<usize>> = Vec::with_capacity(instructions.len());
  let mut inst_uses: Vec<Vec<usize>> = Vec::with_capacity(instructions.len());
  for inst in instructions {
    let defs: Vec<usize> = inst.dst_regs().into_iter().filter_map(&mut intern).collect();
    let uses: Vec<usize> = inst.src_regs().into_iter().filter_map(&mut intern).collect();
    inst_defs.push(defs);
    inst_uses.push(uses);
  }

  let num_regs = id_slots.len();
  if num_regs == 0 {
    return 0;
  }
  let words = num_regs.div_ceil(64);
  let nb = blocks.len();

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
      for &d in &inst_defs[idx] {
        blk_def[bid][d / 64] |= 1u64 << (d % 64);
      }
    }
  }

  let mut live_in = vec![vec![0u64; words]; nb];
  let mut live_out = vec![vec![0u64; words]; nb];
  let mut changed = true;
  let mut iters = 0usize;
  while changed && iters < 64 {
    changed = false;
    iters += 1;
    for bid in (0..nb).rev() {
      for w in 0..words {
        let mut out_w = 0u64;
        for &s in &blocks[bid].succs {
          out_w |= live_in[s][w];
        }
        let in_w = blk_use[bid][w] | (out_w & !blk_def[bid][w]);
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
      // Peak occurs right after defs are live together with remaining live_out, or before defs kill.
      for &d in &inst_defs[idx] {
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
