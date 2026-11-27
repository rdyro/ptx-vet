use crate::cfg::{has_vec_lane_suffix, is_ptx_special_reg};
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

    // 0. Reject user `.reg` declarations that shadow PTX predefined special registers (e.g. `%pm0..%pm7`!).
    if let Some(shadowed) = kernel.reg_decls.first_shadowed_special_reg() {
      return vec![Finding {
        rule_id: self.id().into(),
        severity: Severity::Reject,
        kernel: kernel.name.to_string(),
        line: kernel.line,
        loop_depth: 0,
        instruction: format!(".reg {shadowed}"),
        count: 1,
        why_slow: format!(
          "Register declaration '{shadowed}' shadows a PTX predefined special register (e.g. %pm0..%pm7 hardware performance monitors read back as 0!)."
        ),
        mgpu_fix: "Rename the user register prefix (e.g. `%pf<N>` instead of `%pm<N>`) so it never collides with PTX special registers.".into(),
      }];
    }

    // 1. Undeclared register references, vector arity, and operand width mismatches.
    for (idx, inst) in kernel.instructions.iter().enumerate() {
      let sc = kernel.inst_scopes[idx];
      if has_decls {
        let mut undecl: Option<Finding> = None;
        inst.for_each_dst_reg(|r| {
          if undecl.is_none() {
            undecl = check_reg_declared(self.id(), kernel, inst, sc, r);
          }
        });
        if let Some(f) = undecl {
          return vec![f];
        }
        inst.for_each_src_reg(|r| {
          if undecl.is_none() {
            undecl = check_reg_declared(self.id(), kernel, inst, sc, r);
          }
        });
        if let Some(f) = undecl {
          return vec![f];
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

  // Check ldmatrix / stmatrix .m8n8/.m16n16 .x1/.x2/.x4 register vector arity.
  if matches!(inst.opcode, "ldmatrix" | "stmatrix") {
    let per_mat = if inst.has_exact_mod("m8n8") {
      Some(1usize)
    } else if inst.has_exact_mod("m16n16") {
      Some(2usize)
    } else {
      None
    };
    let mult = if inst.has_exact_mod("x4") {
      Some(4usize)
    } else if inst.has_exact_mod("x2") {
      Some(2usize)
    } else if inst.has_exact_mod("x1") {
      Some(1usize)
    } else {
      None
    };
    if let (Some(pm), Some(m)) = (per_mat, mult) {
      let exp = pm * m;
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
              "{} requires {} 32-bit destination/source registers, got {}.",
              inst.raw_opcode, exp, actual
            ),
            mgpu_fix: format!("Provide exactly {} registers in `{{...}}` for {}.", exp, inst.raw_opcode),
          });
        }
      }
    }
  }

  // Check standard warp mma.sync.m16n8k16 (f16/bf16 A,B -> f16/f32 D,C) operand vector arities.
  if inst.opcode == "mma"
    && inst.has_exact_mod("m16n8k16")
    && inst.operands.len() == 4
    && !inst.has_exact_mod("sp")
  {
    let mut dts = [None; 4];
    let mut n_dt = 0usize;
    for &m in &inst.modifiers {
      if let Some(dt) = crate::ir::DataType::parse(m) {
        if n_dt < 4 {
          dts[n_dt] = Some(dt);
          n_dt += 1;
        }
      }
    }
    if let [Some(d_dt), Some(a_dt), Some(b_dt), Some(c_dt)] = dts {
      use crate::ir::DataType::{Bf16, F16, F32};
      if matches!(a_dt, F16 | Bf16)
        && matches!(b_dt, F16 | Bf16)
        && matches!(d_dt, F16 | F32)
        && matches!(c_dt, F16 | F32)
      {
        let expected = [
          if d_dt == F16 { 2usize } else { 4 },
          4,
          2,
          if c_dt == F16 { 2 } else { 4 },
        ];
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
                mgpu_fix: format!(
                  "Match PTX m16n8k16 fragment vector sizes: D={{{}}}, A={{4}}, B={{2}}, C={{{}}}.",
                  expected[0], expected[3]
                ),
              });
            }
          }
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
  let num_regs = kernel.scoped_regs.num_regs;
  if num_regs == 0 {
    return None;
  }
  let lookup = |r: &str, sc: usize| -> Option<u32> {
    if !r.starts_with('%') {
      return None;
    }
    kernel.scoped_regs.lookup(r, sc).map(|id| id as u32)
  };

  let n_inst = kernel.instructions.len();
  let mut def_offs = Vec::with_capacity(n_inst + 1);
  let mut def_data: Vec<u32> = Vec::with_capacity(n_inst * 2);
  def_offs.push(0u32);
  for (idx, inst) in kernel.instructions.iter().enumerate() {
    let sc = kernel.inst_scopes[idx];
    inst.for_each_dst_reg(|r| {
      if let Some(id) = lookup(r, sc) {
        def_data.push(id);
      }
    });
    def_offs.push(def_data.len() as u32);
  }

  let words = num_regs.div_ceil(64);
  let nb = kernel.blocks.len();
  let mut entry_seed = vec![0u64; words];
  for &r in &kernel.entry_defined_regs {
    if let Some(id) = lookup(r, 0) {
      entry_seed[(id as usize) / 64] |= 1u64 << ((id as usize) % 64);
    }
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
  let mut tmp = vec![0u64; words];
  let max_iters = nb.saturating_mul(2).max(128);
  let mut changed = true;
  let mut iters = 0usize;
  while changed && iters < max_iters {
    changed = false;
    iters += 1;
    for &bid in &kernel.rpo {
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
      // LLVM routinely emits `mov.b32 %r, {%rs_def, %rs_undef}` to widen a 16-bit value with
      // poison upper bits; allow an undefined lane inside a `mov` pack vector if another lane is defined.
      let is_mov_pack = inst.opcode == "mov"
        && matches!(inst.operands.get(1), Some(Operand::Vec(v)) if v.len() >= 2);
      if is_mov_pack {
        if let Some(p) = &inst.predicate {
          if let Some(id) = lookup(p.reg, sc) {
            if (cur[(id as usize) / 64] & (1u64 << ((id as usize) % 64))) == 0 {
              return Some(uninit_finding(rule_id, kernel, inst, p.reg));
            }
          }
        }
        if let Some(Operand::Vec(v)) = inst.operands.get(1) {
          let any_def = v.iter().any(|&r| {
            lookup(r, sc).is_none_or(|id| (cur[(id as usize) / 64] & (1u64 << ((id as usize) % 64))) != 0)
          });
          if !any_def {
            return Some(uninit_finding(rule_id, kernel, inst, v[0]));
          }
        }
      } else {
        // For `wgmma.mma_async` with a dynamic register `scale-d` (e.g. `selp` on first iter),
        // `d` may be conditionally zeroed; only check `d` when `scale-d` is a non-zero immediate.
        let skip_wgmma_d = inst.opcode == "wgmma"
          && inst.has_mod("mma_async")
          && {
            let sd_idx = if inst.has_exact_mod("sp") { 5 } else { 3 };
            inst.operands.get(sd_idx).is_some_and(|o| o.as_i64().is_none())
          };
        let mut bad_reg: Option<&str> = None;
        if skip_wgmma_d {
          if let Some(p) = &inst.predicate {
            if let Some(id) = lookup(p.reg, sc) {
              if (cur[(id as usize) / 64] & (1u64 << ((id as usize) % 64))) == 0 {
                bad_reg = Some(p.reg);
              }
            }
          }
          if bad_reg.is_none() {
            for op in inst.operands.iter().skip(1) {
              op.for_each_reg(|r| {
                if bad_reg.is_none() {
                  if let Some(id) = lookup(r, sc) {
                    if (cur[(id as usize) / 64] & (1u64 << ((id as usize) % 64))) == 0 {
                      bad_reg = Some(r);
                    }
                  }
                }
              });
            }
          }
        } else {
          inst.for_each_src_reg(|r| {
            if bad_reg.is_none() {
              if let Some(id) = lookup(r, sc) {
                if (cur[(id as usize) / 64] & (1u64 << ((id as usize) % 64))) == 0 {
                  bad_reg = Some(r);
                }
              }
            }
          });
        }
        if let Some(r) = bad_reg {
          return Some(uninit_finding(rule_id, kernel, inst, r));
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

fn is_full_warp_membermask(op: Option<&Operand<'_>>) -> bool {
  op.and_then(Operand::as_i64).is_some_and(|m| (m as u32) == 0xFFFF_FFFF)
}

fn is_collective_barrier_sync(inst: &Instruction<'_>) -> bool {
  if !matches!(inst.opcode, "bar" | "barrier") || !inst.has_mod("sync") {
    return false;
  }
  if inst.has_exact_mod("warp") {
    // Sub-warp `bar.warp.sync <partial_mask>` is legal under divergent predicates/branches.
    is_full_warp_membermask(inst.operands.first())
  } else {
    true
  }
}

fn is_collective_sync_inst(inst: &Instruction<'_>) -> bool {
  is_collective_barrier_sync(inst)
    || (matches!(inst.opcode, "ldmatrix" | "stmatrix" | "mma") && inst.has_mod("sync"))
    || (inst.opcode == "shfl" && inst.has_mod("sync") && is_full_warp_membermask(inst.operands.get(4)))
    || (inst.opcode == "wgmma"
      && (inst.has_mod("mma_async")
        || inst.has_mod("fence")
        || inst.has_mod("commit_group")
        || inst.has_mod("wait_group")))
}

fn check_divergent_sync<'a>(rule_id: &str, kernel: &KernelIr<'a>) -> Vec<Finding> {
  if kernel.blocks.is_empty() || kernel.instructions.is_empty() {
    return Vec::new();
  }
  let has_pred_sync = kernel.instructions.iter().any(|i| i.predicate.is_some() && is_collective_sync_inst(i));
  let has_any_sync = has_pred_sync || kernel.instructions.iter().any(is_collective_sync_inst);
  let has_cond_bra = kernel.instructions.iter().any(|i| i.opcode == "bra" && i.predicate.is_some());
  if !has_any_sync || (!has_pred_sync && !has_cond_bra) {
    return Vec::new();
  }

  let num_regs = kernel.scoped_regs.num_regs;
  if num_regs == 0 {
    return Vec::new();
  }
  let lookup = |r: &str, sc: usize| -> Option<u32> { kernel.scoped_regs.lookup(r, sc).map(|id| id as u32) };

  // Pre-build flat CSR def/use arrays + per-instruction flags (zero heap allocs inside fixpoint!).
  let n_inst = kernel.instructions.len();
  let mut def_offs = Vec::with_capacity(n_inst + 1);
  let mut def_data: Vec<u32> = Vec::with_capacity(n_inst * 2);
  let mut use_offs = Vec::with_capacity(n_inst + 1);
  let mut use_data: Vec<u32> = Vec::with_capacity(n_inst * 3);
  let mut inst_flags = vec![0u8; n_inst];
  // Flag bits: 1=seeds_div, 2=seeds_tid_x, 4=makes_uniform, 8=shift_to_warp, 16=is_mov_copy, 32=has_pred
  let mut pred_id = vec![u32::MAX; n_inst];
  let cta_dims = kernel.directives.reqntid.or(kernel.directives.maxntid).unwrap_or([128, 1, 1]);
  let nx = cta_dims[0].max(1);
  let ny = cta_dims[1].max(1);
  let nz = cta_dims[2].max(1);
  let tid_y_varies = ny > 1 && !nx.is_multiple_of(32);
  let tid_z_varies = nz > 1 && !nx.saturating_mul(ny).is_multiple_of(32);
  let tid_x_warp_aligned = (ny == 1 && nz == 1) || nx.is_multiple_of(32);
  def_offs.push(0u32);
  use_offs.push(0u32);
  for (idx, inst) in kernel.instructions.iter().enumerate() {
    let sc = kernel.inst_scopes[idx];
    let mut flags = 0u8;
    if let Some(p) = &inst.predicate {
      flags |= 32;
      if let Some(id) = lookup(p.reg, sc) {
        pred_id[idx] = id;
      }
    }
    if matches!(inst.opcode, "elect" | "atom") {
      flags |= 1;
    }
    let shfl_idx_full_warp_bcast = inst.opcode == "shfl"
      && inst.has_exact_mod("idx")
      && inst.operands.get(2).and_then(Operand::as_i64).is_some()
      && inst.operands.get(3).and_then(Operand::as_i64).is_some_and(|c| ((c >> 8) & 31) == 0 && (c & 31) == 31)
      && (inst.operands.get(4).is_none() || is_full_warp_membermask(inst.operands.get(4)));
    if matches!(inst.opcode, "vote" | "redux") || shfl_idx_full_warp_bcast {
      flags |= 4;
    }
    let is_warp_boundary_setp = |i: &Instruction<'_>| -> bool {
      if i.opcode != "setp" || i.operands.len() != 3 {
        return false;
      }
      let (imm, swapped) = if let Some(c) = i.operands[2].as_i64() {
        (c, false)
      } else if let Some(c) = i.operands[1].as_i64() {
        (c, true)
      } else {
        return false;
      };
      if imm < 0 {
        return false;
      }
      let is_lt_ge = i.has_exact_mod("lt") || i.has_exact_mod("ge") || i.has_exact_mod("lo") || i.has_exact_mod("hs");
      let is_le_gt = i.has_exact_mod("le") || i.has_exact_mod("gt") || i.has_exact_mod("ls") || i.has_exact_mod("hi");
      if (!swapped && is_lt_ge) || (swapped && is_le_gt) {
        imm % 32 == 0
      } else if (!swapped && is_le_gt) || (swapped && is_lt_ge) {
        imm.checked_add(1).is_some_and(|v| v % 32 == 0)
      } else {
        false
      }
    };
    if tid_x_warp_aligned
      && ((inst.opcode == "shr" && inst.operands.get(2).and_then(Operand::as_i64).is_some_and(|s| s >= 5))
        || (inst.opcode == "div"
          && inst.operands.get(2).and_then(Operand::as_i64).is_some_and(|d| d >= 32 && d % 32 == 0))
        || (inst.opcode == "and"
          && inst.operands.get(2).and_then(Operand::as_i64).is_some_and(|m| (m & 31) == 0))
        || is_warp_boundary_setp(inst))
    {
      flags |= 8;
    }
    if matches!(inst.opcode, "mov" | "cvt") && inst.operands.len() == 2 {
      flags |= 16;
    }
    inst.for_each_dst_reg(|r| {
      if let Some(id) = lookup(r, sc) {
        def_data.push(id);
      }
    });
    def_offs.push(def_data.len() as u32);
    // Record non-predicate source registers separately from predicate so predicate divergence is always checked.
    let mut saw_tid_x = false;
    let mut saw_lane_seed = false;
    let mut has_dst = false;
    inst.for_each_dst_reg(|_| has_dst = true);
    let skip_n = usize::from(has_dst && inst.opcode != "wgmma");
    for op in inst.operands.iter().skip(skip_n) {
      op.for_each_reg(|r| {
        if r == "%tid.x" {
          saw_tid_x = true;
          saw_lane_seed = true;
        } else if r == "%laneid" || (tid_y_varies && r == "%tid.y") || (tid_z_varies && r == "%tid.z") {
          saw_lane_seed = true;
        } else if let Some(id) = lookup(r, sc) {
          use_data.push(id);
        }
      });
    }
    if saw_lane_seed {
      flags |= 1;
    }
    if saw_tid_x && (flags & 16) != 0 {
      flags |= 2;
    }
    inst_flags[idx] = flags;
    use_offs.push(use_data.len() as u32);
  }

  let words = num_regs.div_ceil(64);
  let nb = kernel.blocks.len();
  let mut div_out = vec![0u64; nb * words];
  let mut tid_out = vec![0u64; nb * words];
  let mut cur_div = vec![0u64; words];
  let mut cur_tid = vec![0u64; words];

  let step_inst_div = |idx: usize, div: &mut [u64], tid: &mut [u64]| {
    let flags = inst_flags[idx];
    let pid = pred_id[idx];
    let pred_div = pid != u32::MAX && (div[(pid as usize) / 64] & (1u64 << ((pid as usize) % 64))) != 0;
    let uses = &use_data[use_offs[idx] as usize..use_offs[idx + 1] as usize];
    let defs = &def_data[def_offs[idx] as usize..def_offs[idx + 1] as usize];
    let makes_uniform = (flags & 4) != 0;
    let shift_to_warp = (flags & 8) != 0;
    let src_is_tid = (flags & 2) != 0
      || (uses.len() == 1 && (tid[(uses[0] as usize) / 64] & (1u64 << ((uses[0] as usize) % 64))) != 0);
    let clears_div = makes_uniform || (shift_to_warp && src_is_tid);
    let src_div = pred_div
      || ((flags & 1) != 0 && !(shift_to_warp && src_is_tid))
      || (!clears_div
        && uses.iter().any(|&u| (div[(u as usize) / 64] & (1u64 << ((u as usize) % 64))) != 0));
    let dst_is_tid = !pred_div && ((flags & 2) != 0 || ((flags & 16) != 0 && src_is_tid));
    let unpred = (flags & 32) == 0;
    for &d in defs {
      let (w, bit) = ((d as usize) / 64, 1u64 << ((d as usize) % 64));
      if src_div {
        div[w] |= bit;
      } else if unpred {
        div[w] &= !bit;
      }
      if dst_is_tid {
        tid[w] |= bit;
      } else if unpred {
        tid[w] &= !bit;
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
      cur_div.fill(0);
      cur_tid.fill(0);
      for &p in &kernel.blocks[bid].preds {
        let prow = p * words;
        for w in 0..words {
          cur_div[w] |= div_out[prow + w];
          cur_tid[w] |= tid_out[prow + w];
        }
      }
      for idx in kernel.blocks[bid].inst_range.clone() {
        step_inst_div(idx, &mut cur_div, &mut cur_tid);
      }
      let row = bid * words;
      for w in 0..words {
        if cur_div[w] != div_out[row + w] || cur_tid[w] != tid_out[row + w] {
          div_out[row + w] = cur_div[w];
          tid_out[row + w] = cur_tid[w];
          changed = true;
        }
      }
    }
  }

  // 1. Check directly predicated collective syncs (`@%p_div bar.sync / ldmatrix.sync / ...`).
  let mut div_branch_blocks: Vec<(usize, &str)> = Vec::new();
  for &bid in &kernel.rpo {
    cur_div.fill(0);
    cur_tid.fill(0);
    for &p in &kernel.blocks[bid].preds {
      let prow = p * words;
      for w in 0..words {
        cur_div[w] |= div_out[prow + w];
        cur_tid[w] |= tid_out[prow + w];
      }
    }
    let range = kernel.blocks[bid].inst_range.clone();
    let last_idx = range.end.checked_sub(1);
    for idx in range {
      let inst = &kernel.instructions[idx];
      let pid = pred_id[idx];
      let p_is_div = pid != u32::MAX && (cur_div[(pid as usize) / 64] & (1u64 << ((pid as usize) % 64))) != 0;
      if p_is_div && is_collective_sync_inst(inst) {
        let preg = inst.predicate.as_ref().map_or("%p", |p| p.reg);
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
            inst.raw_opcode, preg
          ),
          mgpu_fix: "Ensure all participating lanes execute .sync collectives uniformly (predicate only on warp/CTA-uniform conditions).".into(),
        }];
      }
      if Some(idx) == last_idx
        && inst.opcode == "bra"
        && !inst.has_exact_mod("uni")
        && p_is_div
        && kernel.blocks[bid].succs.len() >= 2
      {
        div_branch_blocks.push((bid, inst.predicate.as_ref().map_or("%p", |p| p.reg)));
      }
      step_inst_div(idx, &mut cur_div, &mut cur_tid);
    }
  }

  // 2. Check collective syncs control-dependent on a lane-divergent branch (`@%p_div bra`).
  // A sync block `c` is control-dependent on divergent branch `b` iff `c` does NOT post-dominate `b`
  // and is reachable from a proper subset of `b`'s successors without leaving `b`'s reconvergence region.
  if !div_branch_blocks.is_empty() && nb <= 512 {
    let bwords = nb.div_ceil(64);
    let mut pdom = vec![!0u64; nb * bwords];
    let tail_mask = if nb.is_multiple_of(64) { !0u64 } else { (1u64 << (nb % 64)) - 1 };
    for b in 0..nb {
      pdom[b * bwords + bwords - 1] = tail_mask;
      if kernel.blocks[b].succs.is_empty() {
        for w in 0..bwords {
          pdom[b * bwords + w] = 0;
        }
        pdom[b * bwords + b / 64] = 1u64 << (b % 64);
      }
    }
    let mut pchanged = true;
    let mut piters = 0usize;
    let mut acc = vec![0u64; bwords];
    while pchanged && piters < nb.saturating_mul(2).max(64) {
      pchanged = false;
      piters += 1;
      for &bid in kernel.rpo.iter().rev() {
        let succs = &kernel.blocks[bid].succs;
        if succs.is_empty() {
          continue;
        }
        let s0 = succs[0] * bwords;
        acc.copy_from_slice(&pdom[s0..s0 + bwords]);
        for &s in &succs[1..] {
          let srow = s * bwords;
          for w in 0..bwords {
            acc[w] &= pdom[srow + w];
          }
        }
        acc[bid / 64] |= 1u64 << (bid % 64);
        let row = bid * bwords;
        for w in 0..bwords {
          if acc[w] != pdom[row + w] {
            pdom[row + w] = acc[w];
            pchanged = true;
          }
        }
      }
    }

    // For each divergent branch `b`, walk from each successor stopping at any post-dominator of `b`.
    let mut visited = vec![false; nb];
    let mut stack = Vec::new();
    for (b, preg) in div_branch_blocks {
      let brow = b * bwords;
      visited.fill(false);
      stack.clear();
      for &s in &kernel.blocks[b].succs {
        if (pdom[brow + s / 64] & (1u64 << (s % 64))) == 0 && !visited[s] {
          visited[s] = true;
          stack.push(s);
        }
      }
      while let Some(c) = stack.pop() {
        for idx in kernel.blocks[c].inst_range.clone() {
          let inst = &kernel.instructions[idx];
          // Flag collective syncs (bar.sync, full-mask shfl.sync, ldmatrix/stmatrix/mma.sync, wgmma)
          // strictly inside a lane-divergent branch region.
          if is_collective_sync_inst(inst) {
            return vec![Finding {
              rule_id: rule_id.into(),
              severity: Severity::Reject,
              kernel: kernel.name.to_string(),
              line: inst.line,
              loop_depth: inst.loop_depth,
              instruction: inst.format_short(),
              count: 1,
              why_slow: format!(
                "Collective sync '{}' executes inside a lane-divergent branch (predicated on '{}'), risking warp/CTA deadlock.",
                inst.raw_opcode, preg
              ),
              mgpu_fix: "Hoist collective .sync ops out of the lane-divergent branch (or branch on a warp-uniform threshold like tid < 32 / use a matching partial membermask).".into(),
            }];
          }
        }
        for &ns in &kernel.blocks[c].succs {
          if (pdom[brow + ns / 64] & (1u64 << (ns % 64))) == 0 && !visited[ns] {
            visited[ns] = true;
            stack.push(ns);
          }
        }
      }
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
      (matches!(i.opcode, "st" | "atom" | "red") && i.state_space == StateSpace::Shared) || i.opcode == "stmatrix"
    };
    let is_async_fence = |i: &Instruction<'_>| {
      i.predicate.is_none()
        && i.opcode == "fence"
        && i.has_mod("proxy")
        && i.has_mod("async")
        && !i.has_mod("global")
    };

    let mut dirty_out = vec![false; nb];
    let mut changed = true;
    let mut iters = 0usize;
    let max_iters = nb.saturating_mul(4).max(32);
    while changed && iters < max_iters {
      changed = false;
      iters += 1;
      for &bid in &kernel.rpo {
        let b = &kernel.blocks[bid];
        let mut dirty = b.preds.iter().any(|&p| dirty_out[p]);
        for inst in &kernel.instructions[b.inst_range.clone()] {
          if is_smem_write(inst) {
            dirty = true;
          } else if is_async_fence(inst) {
            dirty = false;
          }
        }
        if dirty != dirty_out[bid] {
          dirty_out[bid] = dirty;
          changed = true;
        }
      }
    }

    for &bid in &kernel.rpo {
      let b = &kernel.blocks[bid];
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

/// Detects cross-iteration shared-memory WAR hazards across a loop back-edge when a multi-warp CTA
/// loop synchronizes SMEM with `bar.sync` (no `mbarrier`) and a loop-tail SMEM read can reach a
/// loop-head SMEM write across the back-edge with zero intervening CTA barrier.
pub struct SmemLoopBarrierHazardRule;

impl Rule for SmemLoopBarrierHazardRule {
  fn id(&self) -> &str {
    "smem-loop-barrier-hazard"
  }
  fn summary(&self) -> &str {
    "Rejects CTA bar.sync loops where a loop-tail SMEM read reaches a loop-head SMEM write across the back-edge without a barrier (WAR race)"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }
  fn is_memory_or_pipeline(&self) -> bool {
    true
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    if kernel.directives.threads_per_cta().is_some_and(|t| t <= 32) {
      return Vec::new();
    }
    if kernel.caps.has_tma_gmem_to_smem || kernel.instructions.iter().any(|i| i.opcode == "mbarrier") {
      return Vec::new();
    }

    let is_cta_bar = |i: &Instruction<'_>| {
      matches!(i.opcode, "bar" | "barrier") && i.has_mod("sync") && !i.has_mod("warp")
    };
    let is_smem_write = |i: &Instruction<'_>| {
      (matches!(i.opcode, "st" | "atom" | "red") && i.state_space == StateSpace::Shared)
        || i.opcode == "stmatrix"
        || i.is_cp_async()
    };
    let is_smem_read = |i: &Instruction<'_>| {
      (i.opcode == "ld" && i.state_space == StateSpace::Shared) || i.opcode == "ldmatrix"
    };

    for lp in &kernel.loops {
      if crate::rules::pipeline::is_mbarrier_spin_loop(kernel, lp)
        || crate::rules::pipeline::has_nested_compute_loop(kernel, lp)
      {
        continue;
      }
      let mut has_bar = false;
      let mut has_write = false;
      let mut has_read = false;
      let mut has_multistage_cp_wait = false;
      for &bid in &lp.body {
        for inst in &kernel.instructions[kernel.blocks[bid].inst_range.clone()] {
          if is_cta_bar(inst) {
            has_bar = true;
          }
          if is_smem_write(inst) {
            has_write = true;
          }
          if is_smem_read(inst) {
            has_read = true;
          }
          if inst.opcode == "cp"
            && inst.has_mod("async")
            && inst.has_mod("wait_group")
            && inst.operands.first().and_then(|o| o.as_i64()).is_some_and(|n| n >= 1)
          {
            has_multistage_cp_wait = true;
          }
        }
      }
      if !has_bar || !has_write || !has_read || has_multistage_cp_wait {
        continue;
      }

      // 1. Propagate `read_since_bar` inside `lp` WITHOUT crossing back-edge to `lp.header`,
      //    so `read_at_header_entry` is true iff some back-edge reaches `lp.header` with an
      //    unbarriered SMEM read live.
      let mut out_read: FastHashMap<usize, bool> = FastHashMap::default();
      for &bid in &lp.body {
        out_read.insert(bid, false);
      }
      let mut changed = true;
      let mut iters = 0usize;
      while changed && iters < lp.body.len().saturating_mul(3).max(8) {
        changed = false;
        iters += 1;
        for &bid in &lp.body {
          let mut live = if bid == lp.header {
            false
          } else {
            kernel.blocks[bid]
              .preds
              .iter()
              .any(|p| lp.body.contains(p) && *out_read.get(p).unwrap_or(&false))
          };
          for inst in &kernel.instructions[kernel.blocks[bid].inst_range.clone()] {
            if is_cta_bar(inst) {
              live = false;
            } else if is_smem_read(inst) {
              live = true;
            }
          }
          if out_read.get(&bid).copied().unwrap_or(false) != live {
            out_read.insert(bid, live);
            changed = true;
          }
        }
      }

      let back_edge_has_live_read = kernel.blocks[lp.header]
        .preds
        .iter()
        .any(|p| lp.body.contains(p) && *out_read.get(p).unwrap_or(&false));
      if !back_edge_has_live_read {
        continue;
      }

      // 2. Starting from `lp.header` with live unbarriered read from previous iter, see if any
      //    SMEM write is reachable BEFORE hitting a CTA `bar.sync`.
      let mut visited = std::collections::BTreeSet::new();
      let mut stack = vec![lp.header];
      visited.insert(lp.header);
      while let Some(bid) = stack.pop() {
        let mut hit_bar = false;
        for inst in &kernel.instructions[kernel.blocks[bid].inst_range.clone()] {
          if is_cta_bar(inst) {
            hit_bar = true;
            break;
          }
          if is_smem_write(inst) {
            return vec![Finding {
              rule_id: self.id().into(),
              severity: Severity::Reject,
              kernel: kernel.name.to_string(),
              line: inst.line,
              loop_depth: lp.depth,
              instruction: inst.format_short(),
              count: 1,
              why_slow: "Loop-tail SMEM read reaches this loop-head SMEM write across the back-edge with zero intervening bar.sync; a fast warp can overwrite SMEM while a slower warp is still reading the previous iteration (WAR race).".into(),
              mgpu_fix: "Insert `bar.sync 0;` after the loop's SMEM consumers (or move the stage-swap barrier to the loop tail) before overwriting SMEM in the next iteration.".into(),
            }];
          }
        }
        if !hit_bar {
          for &s in &kernel.blocks[bid].succs {
            if s != lp.header && lp.body.contains(&s) && visited.insert(s) {
              stack.push(s);
            }
          }
        }
      }
    }
    Vec::new()
  }
}
