use crate::cfg::{has_vec_lane_suffix, is_ptx_special_reg, strip_vec_lane};
use crate::ir::{FastHashMap, Instruction, KernelIr, Operand, StateSpace};
use crate::rules::{ArchContext, Finding, Rule, Severity};

/// Static register def-use, declaration bounds, vector arity, and scalar width checks.
pub struct RegDefUseSafetyRule;

impl Rule for RegDefUseSafetyRule {
  fn id(&self) -> &str {
    "reg-def-use-safety"
  }
  fn summary(&self) -> &str {
    "Rejects undeclared/out-of-bounds registers, vector arity or width mismatches, and uninitialized reads"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    let has_decls = !kernel.reg_decls.is_empty();

    // 1. Undeclared register references, vector arity, and operand width mismatches.
    for (idx, inst) in kernel.instructions.iter().enumerate() {
      let sc = kernel.inst_scopes[idx];
      if has_decls {
        if let Some(p) = &inst.predicate {
          if let Some(f) = check_reg_declared(self.id(), kernel, inst, sc, p.reg) {
            return vec![f];
          }
        }
        for r in inst.dst_regs() {
          if let Some(f) = check_reg_declared(self.id(), kernel, inst, sc, r) {
            return vec![f];
          }
        }
        for r in inst.src_regs() {
          if let Some(f) = check_reg_declared(self.id(), kernel, inst, sc, r) {
            return vec![f];
          }
        }
      }
      if let Some(f) = check_vec_arity(self.id(), kernel, inst) {
        return vec![f];
      }
      if has_decls {
        if let Some(f) = check_scalar_width(self.id(), kernel, inst, sc) {
          return vec![f];
        }
      }
    }

    // 2. Uninitialized register reads (use-before-def) on full compiled kernels (those with
    //    `ld.param` or `.func` register inputs so small synthetic PTX fragments do not false-fail).
    let is_full_kernel = !kernel.entry_defined_regs.is_empty()
      || kernel.instructions.iter().any(|i| i.opcode == "ld" && i.state_space == StateSpace::Param);
    if has_decls && is_full_kernel {
      if let Some(f) = check_uninit_reads(self.id(), kernel) {
        return vec![f];
      }
    }

    Vec::new()
  }
}

fn check_reg_declared(
  rule_id: &str,
  kernel: &KernelIr<'_>,
  inst: &Instruction<'_>,
  scope_id: usize,
  reg: &str,
) -> Option<Finding> {
  if !reg.starts_with('%') || reg == "_" || is_ptx_special_reg(reg) {
    return None;
  }
  if kernel.reg_decls.resolve(&kernel.scope_parents, scope_id, reg).is_some() {
    return None;
  }
  Some(Finding {
    rule_id: rule_id.into(),
    severity: Severity::Reject,
    kernel: kernel.name.to_string(),
    line: inst.line,
    loop_depth: inst.loop_depth,
    instruction: inst.format_short(),
    count: 1,
    why_slow: format!(
      "Register '{}' is not declared in scope (or exceeds its .reg <N> count); ptxas will reject this PTX.",
      reg
    ),
    mgpu_fix: "Declare the register or widen its `.reg .<type> %prefix<N>;` declaration to cover the index.".into(),
  })
}

fn vec_operand_len(op: &Operand<'_>) -> Option<usize> {
  match op {
    Operand::Vec(v) | Operand::VecPair(v, _) => Some(v.len()),
    _ => None,
  }
}

fn check_vec_arity(rule_id: &str, kernel: &KernelIr<'_>, inst: &Instruction<'_>) -> Option<Finding> {
  // Check ld.v2/v4 and st.v2/v4 data operand arity.
  if matches!(inst.opcode, "ld" | "st") && inst.vec_width > 1 {
    let data_idx = usize::from(inst.opcode == "st");
    if let Some(op) = inst.operands.get(data_idx) {
      let actual = vec_operand_len(op).unwrap_or(1);
      if actual != inst.vec_width as usize {
        return Some(Finding {
          rule_id: rule_id.into(),
          severity: Severity::Reject,
          kernel: kernel.name.to_string(),
          line: inst.line,
          loop_depth: inst.loop_depth,
          instruction: inst.format_short(),
          count: 1,
          why_slow: format!(
            "{} specifies .v{} vector width but data operand has {} register(s); ptxas rejects arity mismatches.",
            inst.raw_opcode, inst.vec_width, actual
          ),
          mgpu_fix: format!("Pass a {}-register vector operand `{{r0, ...}}` matching .v{}.", inst.vec_width, inst.vec_width),
        });
      }
    }
  }

  // Check ldmatrix / stmatrix .x1/.x2/.x4 register vector arity.
  if matches!(inst.opcode, "ldmatrix" | "stmatrix") {
    let expected = if inst.has_exact_mod("x4") {
      Some(4usize)
    } else if inst.has_exact_mod("x2") {
      Some(2usize)
    } else if inst.has_exact_mod("x1") {
      Some(1usize)
    } else {
      None
    };
    if let Some(exp) = expected {
      let data_idx = usize::from(inst.opcode == "stmatrix");
      if let Some(op) = inst.operands.get(data_idx) {
        let actual = vec_operand_len(op).unwrap_or(1);
        if actual != exp {
          return Some(Finding {
            rule_id: rule_id.into(),
            severity: Severity::Reject,
            kernel: kernel.name.to_string(),
            line: inst.line,
            loop_depth: inst.loop_depth,
            instruction: inst.format_short(),
            count: 1,
            why_slow: format!(
              "{} requires {} 32-bit destination/source registers for .x{}, got {}.",
              inst.raw_opcode, exp, exp, actual
            ),
            mgpu_fix: format!("Provide exactly {} registers in `{{...}}` for {}.", exp, inst.raw_opcode),
          });
        }
      }
    }
  }

  // Check standard warp mma.sync.m16n8k16 (f16/bf16 -> f32) operand vector arities: {4}, {4}, {2}, {4}.
  if inst.opcode == "mma"
    && inst.has_exact_mod("m16n8k16")
    && inst.operands.len() == 4
    && (inst.has_exact_mod("f16") || inst.has_exact_mod("bf16"))
    && inst.has_exact_mod("f32")
    && !inst.has_exact_mod("sp")
  {
    let expected = [4usize, 4, 2, 4];
    for (slot, &exp) in expected.iter().enumerate() {
      if let Some(actual) = vec_operand_len(&inst.operands[slot]) {
        if actual != exp {
          return Some(Finding {
            rule_id: rule_id.into(),
            severity: Severity::Reject,
            kernel: kernel.name.to_string(),
            line: inst.line,
            loop_depth: inst.loop_depth,
            instruction: inst.format_short(),
            count: 1,
            why_slow: format!(
              "mma.sync.m16n8k16 operand {} requires {} registers, got {}.",
              slot, exp, actual
            ),
            mgpu_fix: "Match PTX m16n8k16 fragment vector sizes: D={4}, A={4}, B={2}, C={4}.".into(),
          });
        }
      }
    }
  }
  None
}

fn check_scalar_width(
  rule_id: &str,
  kernel: &KernelIr<'_>,
  inst: &Instruction<'_>,
  scope_id: usize,
) -> Option<Finding> {
  if inst.vec_width != 1 {
    return None;
  }
  let dtype = inst.dtype?;
  let req_bits = dtype.bit_width();
  if req_bits <= 8 {
    return None;
  }
  let check_all_regs = matches!(inst.opcode, "add" | "sub" | "and" | "or" | "xor" | "shl" | "shr")
    || (inst.opcode == "mul" && !inst.has_exact_mod("wide"));
  let check_data_only = matches!(inst.opcode, "ld" | "st") && !inst.has_mod("matrix");
  if !check_all_regs && !check_data_only {
    return None;
  }
  let op_indices: &[usize] = if check_data_only {
    if inst.opcode == "ld" { &[0] } else { &[1] }
  } else {
    &[0, 1, 2]
  };
  for &oi in op_indices {
    let Some(op) = inst.operands.get(oi) else {
      continue;
    };
    let Operand::Reg(r) = op else {
      continue;
    };
    if !r.starts_with('%') || *r == "_" || is_ptx_special_reg(r) || has_vec_lane_suffix(r) {
      continue;
    }
    // Shift amount (operand 2 of shl/shr) is always u32 in PTX regardless of instruction dtype.
    if matches!(inst.opcode, "shl" | "shr") && oi == 2 {
      continue;
    }
    if let Some((_, _, decl_bits)) = kernel.reg_decls.resolve(&kernel.scope_parents, scope_id, r) {
      if decl_bits < req_bits {
        return Some(Finding {
          rule_id: rule_id.into(),
          severity: Severity::Reject,
          kernel: kernel.name.to_string(),
          line: inst.line,
          loop_depth: inst.loop_depth,
          instruction: inst.format_short(),
          count: 1,
          why_slow: format!(
            "Register '{}' is declared {}-bit, which is narrower than the {}-bit operand required by {}.",
            r, decl_bits, req_bits, inst.raw_opcode
          ),
          mgpu_fix: format!(
            "Use a {}-bit register or convert '{}' explicitly with cvt before {}.",
            req_bits, r, inst.raw_opcode
          ),
        });
      }
    }
  }
  None
}

fn check_uninit_reads<'a>(rule_id: &str, kernel: &KernelIr<'a>) -> Option<Finding> {
  if kernel.blocks.is_empty() || kernel.instructions.is_empty() {
    return None;
  }
  let mut reg_to_id: FastHashMap<(usize, &'a str), u32> = FastHashMap::default();
  let mut scoped_cache: FastHashMap<(usize, &'a str), u32> = FastHashMap::default();
  let mut intern = |r: &'a str, sc: usize| -> Option<u32> {
    if !r.starts_with('%') || r == "_" || is_ptx_special_reg(r) {
      return None;
    }
    let canon = strip_vec_lane(r);
    if let Some(&id) = scoped_cache.get(&(sc, canon)) {
      return Some(id);
    }
    let (decl_scope, _, _) = kernel.reg_decls.resolve(&kernel.scope_parents, sc, canon)?;
    let next_id = reg_to_id.len() as u32;
    let id = *reg_to_id.entry((decl_scope, canon)).or_insert(next_id);
    scoped_cache.insert((sc, canon), id);
    Some(id)
  };

  let entry_ids: Vec<u32> = kernel.entry_defined_regs.iter().filter_map(|&r| intern(r, 0)).collect();
  let n_inst = kernel.instructions.len();
  let mut def_offs = Vec::with_capacity(n_inst + 1);
  let mut def_data: Vec<u32> = Vec::with_capacity(n_inst * 2);
  def_offs.push(0u32);
  for (idx, inst) in kernel.instructions.iter().enumerate() {
    let sc = kernel.inst_scopes[idx];
    for r in inst.dst_regs() {
      if let Some(id) = intern(r, sc) {
        def_data.push(id);
      }
    }
    def_offs.push(def_data.len() as u32);
    if let Some(p) = &inst.predicate {
      let _ = intern(p.reg, sc);
    }
    for r in inst.src_regs() {
      let _ = intern(r, sc);
    }
  }

  let lookup = |r: &str, sc: usize| -> Option<u32> {
    if !r.starts_with('%') || r == "_" || is_ptx_special_reg(r) {
      return None;
    }
    scoped_cache.get(&(sc, strip_vec_lane(r))).copied()
  };

  let num_regs = reg_to_id.len();
  if num_regs == 0 {
    return None;
  }
  let words = num_regs.div_ceil(64);
  let nb = kernel.blocks.len();
  let mut entry_seed = vec![0u64; words];
  for id in entry_ids {
    entry_seed[(id as usize) / 64] |= 1u64 << ((id as usize) % 64);
  }
  let mut blk_gen = vec![0u64; nb * words];
  for (bid, b) in kernel.blocks.iter().enumerate() {
    let row = bid * words;
    for idx in b.inst_range.clone() {
      for &d in &def_data[def_offs[idx] as usize..def_offs[idx + 1] as usize] {
        blk_gen[row + (d as usize) / 64] |= 1u64 << ((d as usize) % 64);
      }
    }
  }
  let mut reach_in = vec![0u64; nb * words];
  let mut reach_out = vec![0u64; nb * words];
  let max_iters = nb.saturating_mul(2).max(128);
  let mut changed = true;
  let mut iters = 0usize;
  while changed && iters < max_iters {
    changed = false;
    iters += 1;
    for &bid in &kernel.rpo {
      let row = bid * words;
      for w in 0..words {
        let mut in_w = if bid == 0 { entry_seed[w] } else { 0u64 };
        for &p in &kernel.blocks[bid].preds {
          in_w |= reach_out[p * words + w];
        }
        let out_w = in_w | blk_gen[row + w];
        if in_w != reach_in[row + w] || out_w != reach_out[row + w] {
          reach_in[row + w] = in_w;
          reach_out[row + w] = out_w;
          changed = true;
        }
      }
    }
  }

  let mut cur = vec![0u64; words];
  for &bid in &kernel.rpo {
    let row = bid * words;
    cur.copy_from_slice(&reach_in[row..row + words]);
    for idx in kernel.blocks[bid].inst_range.clone() {
      let inst = &kernel.instructions[idx];
      let sc = kernel.inst_scopes[idx];
      if let Some(p) = &inst.predicate {
        if let Some(id) = lookup(p.reg, sc) {
          if (cur[(id as usize) / 64] & (1u64 << ((id as usize) % 64))) == 0 {
            return Some(uninit_finding(rule_id, kernel, inst, p.reg));
          }
        }
      }
      // LLVM routinely emits `mov.b32 %r, {%rs_def, %rs_undef}` to widen a 16-bit value with
      // poison upper bits; allow an undefined lane inside a `mov` pack vector if another lane is defined.
      let is_mov_pack = inst.opcode == "mov"
        && matches!(inst.operands.get(1), Some(Operand::Vec(v)) if v.len() >= 2);
      if is_mov_pack {
        if let Some(Operand::Vec(v)) = inst.operands.get(1) {
          let any_def = v.iter().any(|&r| {
            lookup(r, sc).is_none_or(|id| (cur[(id as usize) / 64] & (1u64 << ((id as usize) % 64))) != 0)
          });
          if !any_def {
            return Some(uninit_finding(rule_id, kernel, inst, v[0]));
          }
        }
      } else {
        for r in inst.src_regs() {
          if let Some(id) = lookup(r, sc) {
            if (cur[(id as usize) / 64] & (1u64 << ((id as usize) % 64))) == 0 {
              return Some(uninit_finding(rule_id, kernel, inst, r));
            }
          }
        }
      }
      for &d in &def_data[def_offs[idx] as usize..def_offs[idx + 1] as usize] {
        cur[(d as usize) / 64] |= 1u64 << ((d as usize) % 64);
      }
    }
  }
  None
}

fn uninit_finding(rule_id: &str, kernel: &KernelIr<'_>, inst: &Instruction<'_>, reg: &str) -> Finding {
  Finding {
    rule_id: rule_id.into(),
    severity: Severity::Reject,
    kernel: kernel.name.to_string(),
    line: inst.line,
    loop_depth: inst.loop_depth,
    instruction: inst.format_short(),
    count: 1,
    why_slow: format!(
      "Register '{}' is read with no reaching definition from kernel entry (likely typo or broken register rename).",
      reg
    ),
    mgpu_fix: "Initialize the register before use or fix the register name mismatch.".into(),
  }
}

/// Detects warp/CTA collective `.sync` instructions predicated on a lane-divergent predicate.
pub struct DivergentSyncHazardRule;

impl Rule for DivergentSyncHazardRule {
  fn id(&self) -> &str {
    "divergent-sync-hazard"
  }
  fn summary(&self) -> &str {
    "Rejects warp/CTA collective sync instructions predicated on a lane-divergent predicate"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    check_divergent_sync(self.id(), kernel)
  }
}

fn is_collective_sync_inst(inst: &Instruction<'_>) -> bool {
  (matches!(inst.opcode, "bar" | "barrier") && inst.has_mod("sync"))
    || (matches!(inst.opcode, "ldmatrix" | "stmatrix" | "mma" | "shfl") && inst.has_mod("sync"))
    || (inst.opcode == "wgmma"
      && (inst.has_mod("mma_async")
        || inst.has_mod("fence")
        || inst.has_mod("commit_group")
        || inst.has_mod("wait_group")))
}

fn check_divergent_sync<'a>(rule_id: &str, kernel: &KernelIr<'a>) -> Vec<Finding> {
    if kernel.blocks.is_empty()
      || kernel.instructions.is_empty()
      || !kernel.instructions.iter().any(|i| i.predicate.is_some() && is_collective_sync_inst(i))
    {
      return Vec::new();
    }
    // Intern all non-special regs (including predicates) into dense u32 IDs with O(1) scoped cache.
    let mut reg_to_id: FastHashMap<(usize, &'a str), u32> = FastHashMap::default();
    let mut scoped_cache: FastHashMap<(usize, &'a str), u32> = FastHashMap::default();
    let mut intern = |r: &'a str, sc: usize| -> Option<u32> {
      if is_ptx_special_reg(r) || r == "_" {
        return None;
      }
      let canon = strip_vec_lane(r);
      if let Some(&id) = scoped_cache.get(&(sc, canon)) {
        return Some(id);
      }
      let decl_sc = kernel.reg_decls.resolve(&kernel.scope_parents, sc, canon).map_or(0, |(s, _, _)| s);
      let next = reg_to_id.len() as u32;
      let id = *reg_to_id.entry((decl_sc, canon)).or_insert(next);
      scoped_cache.insert((sc, canon), id);
      Some(id)
    };

    for (idx, inst) in kernel.instructions.iter().enumerate() {
      let sc = kernel.inst_scopes[idx];
      if let Some(p) = &inst.predicate {
        let _ = intern(p.reg, sc);
      }
      for r in inst.dst_regs() {
        let _ = intern(r, sc);
      }
      for r in inst.src_regs() {
        let _ = intern(r, sc);
      }
    }
    let num_regs = reg_to_id.len();
    if num_regs == 0 {
      return Vec::new();
    }
    let words = num_regs.div_ceil(64);
    let nb = kernel.blocks.len();
    let mut div_out = vec![0u64; nb * words];
    let mut cur = vec![0u64; words];

    let step_div = |inst: &Instruction<'_>, sc: usize, bits: &mut [u64]| {
      let lookup = |r: &str| -> Option<usize> {
        if is_ptx_special_reg(r) || r == "_" {
          return None;
        }
        scoped_cache.get(&(sc, strip_vec_lane(r))).map(|&id| id as usize)
      };
      // `vote.sync`, `redux.sync`, and `shfl.sync.idx` with constant lane produce warp-uniform values.
      let makes_uniform = matches!(inst.opcode, "vote" | "redux")
        || (inst.opcode == "shfl"
          && inst.has_exact_mod("idx")
          && inst.operands.get(2).and_then(Operand::as_i64).is_some());
      // `tid.x >> >=5` or `tid.x / >=32` produces warp-uniform warp/warpgroup IDs.
      let shift_to_warp = (inst.opcode == "shr"
        && inst.operands.get(2).and_then(Operand::as_i64).is_some_and(|s| s >= 5))
        || (inst.opcode == "div"
          && inst.operands.get(2).and_then(Operand::as_i64).is_some_and(|d| d >= 32));
      let is_lane_seed = |r: &str| matches!(r, "%laneid" | "%tid.x");
      let src_div = inst.opcode == "elect"
        || (!makes_uniform
          && !shift_to_warp
          && inst.src_regs().into_iter().any(|r| {
            is_lane_seed(r)
              || lookup(r).is_some_and(|id| (bits[id / 64] & (1u64 << (id % 64))) != 0)
          }));
      for d in inst.dst_regs() {
        if let Some(id) = lookup(d) {
          let (w, bit) = (id / 64, 1u64 << (id % 64));
          if src_div {
            bits[w] |= bit;
          } else if inst.predicate.is_none() {
            bits[w] &= !bit;
          }
        }
      }
    };

    let mut changed = true;
    let mut iters = 0usize;
    let max_iters = nb.saturating_mul(2).max(64);
    while changed && iters < max_iters {
      changed = false;
      iters += 1;
      for &bid in &kernel.rpo {
        cur.fill(0);
        for &p in &kernel.blocks[bid].preds {
          for w in 0..words {
            cur[w] |= div_out[p * words + w];
          }
        }
        for idx in kernel.blocks[bid].inst_range.clone() {
          step_div(&kernel.instructions[idx], kernel.inst_scopes[idx], &mut cur);
        }
        let row = bid * words;
        for w in 0..words {
          if cur[w] != div_out[row + w] {
            div_out[row + w] = cur[w];
            changed = true;
          }
        }
      }
    }

    for &bid in &kernel.rpo {
      cur.fill(0);
      for &p in &kernel.blocks[bid].preds {
        for w in 0..words {
          cur[w] |= div_out[p * words + w];
        }
      }
      for idx in kernel.blocks[bid].inst_range.clone() {
        let inst = &kernel.instructions[idx];
        let sc = kernel.inst_scopes[idx];
        if is_collective_sync_inst(inst) {
          if let Some(p) = &inst.predicate {
            if let Some(&id) = scoped_cache.get(&(sc, strip_vec_lane(p.reg))) {
              let id = id as usize;
              if (cur[id / 64] & (1u64 << (id % 64))) != 0 {
                return vec![Finding {
                  rule_id: rule_id.into(),
                  severity: Severity::Reject,
                  kernel: kernel.name.to_string(),
                  line: inst.line,
                  loop_depth: inst.loop_depth,
                  instruction: inst.format_short(),
                  count: 1,
                  why_slow: format!(
                    "Collective sync instruction '{}' is predicated on lane-divergent predicate '{}' (derived from %laneid/%tid.x/elect.sync), risking warp/CTA deadlock or undefined behavior.",
                    inst.raw_opcode, p.reg
                  ),
                  mgpu_fix: "Ensure all participating lanes execute .sync collectives uniformly (predicate only on warp/CTA-uniform conditions).".into(),
                }];
              }
            }
          }
        }
        step_div(inst, sc, &mut cur);
      }
    }
    Vec::new()
}

/// Rejects TMA SMEM->GMEM stores (`cp.async.bulk.tensor.*.global.shared*`) reached from `st.shared`/`stmatrix`
/// without an intervening `fence.proxy.async` (missing `plgpu.commit_smem()`).
pub struct TmaStoreOrderingHazardRule;

impl Rule for TmaStoreOrderingHazardRule {
  fn id(&self) -> &str {
    "tma-store-ordering-hazard"
  }
  fn summary(&self) -> &str {
    "Rejects TMA SMEM->GMEM stores reached from st.shared/stmatrix without an intervening fence.proxy.async"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }
  fn min_sm(&self) -> u32 {
    90
  }
  fn is_memory_or_pipeline(&self) -> bool {
    true
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    if !kernel.instructions.iter().any(Instruction::is_tma_smem_to_gmem) {
      return Vec::new();
    }
    let nb = kernel.blocks.len();
    let is_smem_write = |i: &Instruction<'_>| {
      (i.opcode == "st" && i.state_space == StateSpace::Shared) || i.opcode == "stmatrix"
    };
    let is_async_fence = |i: &Instruction<'_>| {
      i.opcode == "fence" && i.has_mod("proxy") && i.has_mod("async")
    };

    let mut dirty_out = vec![false; nb];
    let mut changed = true;
    let mut iters = 0usize;
    let max_iters = nb.saturating_mul(4).max(32);
    while changed && iters < max_iters {
      changed = false;
      iters += 1;
      for b in &kernel.blocks {
        let mut dirty = b.preds.iter().any(|&p| dirty_out[p]);
        for inst in &kernel.instructions[b.inst_range.clone()] {
          if is_smem_write(inst) {
            dirty = true;
          } else if is_async_fence(inst) {
            dirty = false;
          }
        }
        if dirty != dirty_out[b.id] {
          dirty_out[b.id] = dirty;
          changed = true;
        }
      }
    }

    for b in &kernel.blocks {
      let mut dirty = b.preds.iter().any(|&p| dirty_out[p]);
      for inst in &kernel.instructions[b.inst_range.clone()] {
        if dirty && inst.is_tma_smem_to_gmem() {
          return vec![Finding {
            rule_id: self.id().into(),
            severity: Severity::Reject,
            kernel: kernel.name.to_string(),
            line: inst.line,
            loop_depth: inst.loop_depth,
            instruction: inst.format_short(),
            count: 1,
            why_slow: "TMA SMEM->GMEM store can be reached after st.shared/stmatrix without fence.proxy.async; the async proxy may read stale shared memory data.".into(),
            mgpu_fix: "Emit `fence.proxy.async.shared::cta;` (plgpu.commit_smem()) and synchronize participating warps before cp.async.bulk.tensor.".into(),
          }];
        }
        if is_smem_write(inst) {
          dirty = true;
        } else if is_async_fence(inst) {
          dirty = false;
        }
      }
    }
    Vec::new()
  }
}

/// Rejects static `[sym + offset]` shared-memory accesses that exceed a declared `.shared` buffer size.
pub struct SmemStaticOobRule;

impl Rule for SmemStaticOobRule {
  fn id(&self) -> &str {
    "smem-static-oob"
  }
  fn summary(&self) -> &str {
    "Rejects constant-offset [sym+off] shared-memory accesses exceeding a static .shared declaration"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }
  fn is_memory_or_pipeline(&self) -> bool {
    true
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    if kernel.shared_decls.is_empty() {
      return Vec::new();
    }
    let mut sizes: FastHashMap<&str, u64> = FastHashMap::default();
    for d in &kernel.shared_decls {
      sizes.insert(d.name, d.bytes);
    }

    for inst in &kernel.instructions {
      let is_smem_op = (matches!(inst.opcode, "ld" | "st") && inst.state_space == StateSpace::Shared)
        || matches!(inst.opcode, "ldmatrix" | "stmatrix");
      if !is_smem_op {
        continue;
      }
      let access_bytes = if matches!(inst.opcode, "ldmatrix" | "stmatrix") {
        16u64
      } else {
        u64::from(inst.transfer_bits().div_ceil(8))
      };
      for op in &inst.operands {
        let Operand::Mem { base: None, regs, offset, raw } = op else {
          continue;
        };
        if !regs.is_empty() {
          continue;
        }
        let inner = raw.trim().trim_start_matches('[').trim_end_matches(']');
        let sym = inner.split(['+', '-']).next().unwrap_or("").trim();
        let Some(&limit) = sizes.get(sym) else {
          continue;
        };
        let off = offset.unwrap_or(0);
        if off < 0 || (off as u64).saturating_add(access_bytes) > limit {
          return vec![Finding {
            rule_id: self.id().into(),
            severity: Severity::Reject,
            kernel: kernel.name.to_string(),
            line: inst.line,
            loop_depth: inst.loop_depth,
            instruction: inst.format_short(),
            count: 1,
            why_slow: format!(
              "Static shared-memory access [{} + {}] ({}B) is out of bounds for `.shared {}` ({} bytes).",
              sym, off, access_bytes, sym, limit
            ),
            mgpu_fix: "Fix the SMEM byte offset or enlarge the static .shared allocation.".into(),
          }];
        }
      }
    }
    Vec::new()
  }
}
