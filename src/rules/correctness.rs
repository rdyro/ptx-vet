use crate::cfg::{has_vec_lane_suffix, is_ptx_special_reg};
use crate::ir::{FastHashMap, Instruction, KernelIr, Operand, StateSpace};
use crate::rules::{ArchContext, Finding, Rule, Severity};

/// Static register def-use, declaration bounds, vector arity, and scalar width checks.
/// Pre-`ptxas` PTX syntax guardrails catching common assembler-fatal errors in milliseconds.
pub struct PtxSyntaxInvalidRule;

impl Rule for PtxSyntaxInvalidRule {
  fn id(&self) -> &str {
    "ptx-syntax-invalid"
  }
  fn summary(&self) -> &str {
    "Rejects ptxas-fatal PTX syntax mistakes (.extern .shared inside .entry/.func, immediates on packed .f16x2/.bf16x2 ops)"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    if let Some(&line) = kernel.extern_shared_lines.first() {
      return vec![Finding {
        rule_id: self.id().into(),
        severity: Severity::Reject,
        kernel: kernel.name.to_string(),
        line,
        loop_depth: 0,
        instruction: ".extern .shared ... (inside function body)".into(),
        count: kernel.extern_shared_lines.len(),
        why_slow: "PTX forbids `.extern .shared` declarations inside `.entry`/`.func` bodies; `ptxas` aborts with a syntax error.".into(),
        mgpu_fix: "Move `.extern .shared .align ... .b8 smem[];` to module scope above `.visible .entry`.".into(),
      }];
    }
    for inst in &kernel.instructions {
      if matches!(
        inst.opcode,
        "add" | "sub" | "mul" | "fma" | "max" | "min" | "neg" | "abs" | "ex2" | "tanh" | "set" | "setp"
      ) && (inst.has_exact_mod("f16x2") || inst.has_exact_mod("bf16x2"))
      {
        // In PTX ISA, 4-operand `set`/`setp` on `.f16x2` takes a `.pred` combiner at operand 3
        // where `ptxas` accepts immediate `0`/`1`; only the packed-half source operands (1..3) disallow immediates.
        let src_end = if matches!(inst.opcode, "set" | "setp") && inst.has_exact_mod("f16x2") {
          inst.operands.len().min(3)
        } else {
          inst.operands.len()
        };
        if inst.operands.get(1..src_end).is_some_and(|ops| {
          ops
            .iter()
            .any(|o| matches!(o, Operand::Imm(_) | Operand::NegImm(_) | Operand::ConstInt(_)))
        }) {
          return vec![Finding::at_inst(
            self.id(),
            Severity::Reject,
            kernel,
            inst,
            1,
            "Packed half-precision instructions (`.f16x2`/`.bf16x2`) do not accept immediate operands in PTX; `ptxas` rejects with an argument mismatch error.",
            "Materialize the packed 32-bit constant in a `.b32` register (`mov.b32 %c, 0x...;`) before calling packed `.f16x2`/`.bf16x2` ops.",
          )];
        }
      }
    }
    Vec::new()
  }
}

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
    // Every non-special `%` register referenced in any instruction was interned into `scoped_regs`;
    // if none has `id_decl_bits == 0`, every referenced `%` register is already proven declared.
    let need_decl_check = has_decls && kernel.scoped_regs.id_decl_bits.contains(&0);
    for (idx, inst) in kernel.instructions.iter().enumerate() {
      let sc = kernel.inst_scopes[idx];
      if need_decl_check {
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
  if kernel.scoped_regs.lookup(reg, scope_id).is_some_and(|id| kernel.scoped_regs.id_decl_bits[id] > 0) {
    return None;
  }
  Some(Finding::at_inst(
    rule_id,
    Severity::Reject,
    kernel,
    inst,
    1,
    format!(
      "Register '{}' is not declared in scope (or exceeds its .reg <N> count); ptxas will reject this PTX.",
      reg
    ),
    "Declare the register or widen its `.reg .<type> %prefix<N>;` declaration to cover the index.",
  ))
}

fn vec_operand_len(op: &Operand<'_>) -> Option<usize> {
  match op {
    Operand::Vec(v) => Some(v.len()),
    Operand::VecPair(vp) => Some(vp.0.len()),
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
    for m in inst.modifiers() {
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
    if let Some(decl_bits) = kernel
      .scoped_regs
      .lookup(r, scope_id)
      .map(|id| kernel.scoped_regs.id_decl_bits[id])
      .filter(|&b| b > 0)
    {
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
  let sr = &kernel.scoped_regs;
  let num_regs = sr.num_regs;
  if num_regs == 0 {
    return None;
  }
  let lookup = |r: &str, sc: usize| -> Option<u32> {
    if !r.starts_with('%') {
      return None;
    }
    sr.lookup(r, sc).map(|id| id as u32)
  };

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
      for &packed in sr.inst_defs(idx) {
        let d = (packed >> 1) as usize;
        blk_gen[row + d / 64] |= 1u64 << (d % 64);
      }
    }
  }
  let mut reach_in = vec![0u64; nb * words];
  let mut reach_out = vec![0u64; nb * words];
  let mut tmp = vec![0u64; words];
  let max_iters = nb.saturating_mul(2).max(128);
  let mut dirty = vec![true; nb];
  let mut any_dirty = true;
  let mut iters = 0usize;
  while any_dirty && iters < max_iters {
    any_dirty = false;
    iters += 1;
    for &bid in &kernel.rpo {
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
      for &p in &kernel.blocks[bid].preds {
        let prow = p * words;
        for w in 0..words {
          tmp[w] |= reach_out[prow + w];
        }
      }
      let mut out_changed = false;
      for w in 0..words {
        let in_w = tmp[w];
        let out_w = in_w | blk_gen[row + w];
        reach_in[row + w] = in_w;
        if out_w != reach_out[row + w] {
          reach_out[row + w] = out_w;
          out_changed = true;
        }
      }
      if out_changed {
        for &s in &kernel.blocks[bid].succs {
          dirty[s] = true;
          any_dirty = true;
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
        let pid = sr.inst_pred_id[idx];
        if pid != u32::MAX {
          let u = pid as usize;
          if (cur[u / 64] & (1u64 << (u % 64))) == 0 && sr.id_names[u].1.starts_with('%') {
            return Some(uninit_finding(rule_id, kernel, inst, inst.predicate.as_ref().map_or(sr.id_names[u].1, |p| p.reg)));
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
        if skip_wgmma_d {
          let mut bad_reg: Option<&str> = None;
          let pid = sr.inst_pred_id[idx];
          if pid != u32::MAX {
            let u = pid as usize;
            if (cur[u / 64] & (1u64 << (u % 64))) == 0 && sr.id_names[u].1.starts_with('%') {
              bad_reg = Some(inst.predicate.as_ref().map_or(sr.id_names[u].1, |p| p.reg));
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
          if let Some(r) = bad_reg {
            return Some(uninit_finding(rule_id, kernel, inst, r));
          }
        } else {
          // Fast zero-HashMap check over precomputed CSR uses + predicate; only recover exact
          // operand spelling on the cold error path.
          let mut hit = false;
          let pid = sr.inst_pred_id[idx];
          if pid != u32::MAX {
            let u = pid as usize;
            if (cur[u / 64] & (1u64 << (u % 64))) == 0 && sr.id_names[u].1.starts_with('%') {
              hit = true;
            }
          }
          if !hit {
            for &uid in sr.inst_uses(idx) {
              let u = uid as usize;
              if (cur[u / 64] & (1u64 << (u % 64))) == 0 && sr.id_names[u].1.starts_with('%') {
                hit = true;
                break;
              }
            }
          }
          if hit {
            let mut bad_reg: Option<&str> = None;
            inst.for_each_src_reg(|r| {
              if bad_reg.is_none() {
                if let Some(id) = lookup(r, sc) {
                  if (cur[(id as usize) / 64] & (1u64 << ((id as usize) % 64))) == 0 {
                    bad_reg = Some(r);
                  }
                }
              }
            });
            if let Some(r) = bad_reg {
              return Some(uninit_finding(rule_id, kernel, inst, r));
            }
          }
        }
      }
      for &packed in sr.inst_defs(idx) {
        let d = (packed >> 1) as usize;
        cur[d / 64] |= 1u64 << (d % 64);
      }
    }
  }
  None
}

fn uninit_finding(rule_id: &str, kernel: &KernelIr<'_>, inst: &Instruction<'_>, reg: &str) -> Finding {
  Finding::at_inst(
    rule_id,
    Severity::Reject,
    kernel,
    inst,
    1,
    format!(
      "Register '{}' is read with no reaching definition from kernel entry (likely typo or broken register rename).",
      reg
    ),
    "Initialize the register before use or fix the register name mismatch.",
  )
}

pub(crate) fn compute_post_dominators(kernel: &KernelIr<'_>) -> (Vec<u64>, usize) {
  let nb = kernel.blocks.len();
  let bwords = nb.div_ceil(64).max(1);
  let mut pdom = vec![!0u64; nb * bwords];
  let tail_mask = if nb.is_multiple_of(64) { !0u64 } else { (1u64 << (nb % 64)) - 1 };
  let is_may_exit = |b: usize| {
    let blk = &kernel.blocks[b];
    blk.succs.is_empty()
      || blk
        .inst_range
        .end
        .checked_sub(1)
        .filter(|&i| i >= blk.inst_range.start)
        .is_some_and(|i| matches!(kernel.instructions[i].opcode, "ret" | "exit"))
  };
  for b in 0..nb {
    pdom[b * bwords + bwords - 1] = tail_mask;
    if is_may_exit(b) {
      pdom[b * bwords..(b + 1) * bwords].fill(0);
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
      if is_may_exit(bid) {
        continue;
      }
      let succs = &kernel.blocks[bid].succs;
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
  (pdom, bwords)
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

pub(crate) struct LaneDivergenceInfo<'a> {
  pub inst_pred_is_div: Vec<bool>,
  pub inst_expect_tx_div: Vec<bool>,
  pub div_branch_blocks: Vec<(usize, &'a str)>,
}

/// Computes per-instruction lane-divergent predicate flags, cooperative `expect_tx` divergent-count flags,
/// and lane-divergent conditional branch blocks (shared between `DivergentSyncHazardRule` and
/// `TmaTcgenSingleThreadIssueRule`).
pub(crate) fn compute_lane_divergence<'a>(kernel: &KernelIr<'a>) -> LaneDivergenceInfo<'a> {
  let n_inst = kernel.instructions.len();
  let mut inst_pred_is_div = vec![false; n_inst];
  let mut inst_expect_tx_div = vec![false; n_inst];
  let mut div_branch_blocks: Vec<(usize, &'a str)> = Vec::new();
  let sr = &kernel.scoped_regs;
  let num_regs = sr.num_regs;
  if kernel.blocks.is_empty() || n_inst == 0 || num_regs == 0 {
    return LaneDivergenceInfo { inst_pred_is_div, inst_expect_tx_div, div_branch_blocks };
  }

  // Reuse precomputed `scoped_regs` CSR (zero def/use rebuilds or HashMap lookups!).
  let mut inst_flags = vec![0u8; n_inst];
  // Flag bits: 1=seeds_div, 2=seeds_tid_x, 4=makes_uniform, 8=shift_to_warp, 16=is_mov_copy, 32=has_pred
  let cta_dims = kernel.directives.reqntid.or(kernel.directives.maxntid).unwrap_or([128, 1, 1]);
  let nx = cta_dims[0].max(1);
  let ny = cta_dims[1].max(1);
  let nz = cta_dims[2].max(1);
  let tid_y_varies = ny > 1 && !nx.is_multiple_of(32);
  let tid_z_varies = nz > 1 && !nx.saturating_mul(ny).is_multiple_of(32);
  let tid_x_warp_aligned = (ny == 1 && nz == 1) || nx.is_multiple_of(32);
  let lane_seed_mask = crate::ir::SPEC_TID_X
    | crate::ir::SPEC_LANEID
    | if tid_y_varies { crate::ir::SPEC_TID_Y } else { 0 }
    | if tid_z_varies { crate::ir::SPEC_TID_Z } else { 0 };
  for (idx, inst) in kernel.instructions.iter().enumerate() {
    let mut flags = 0u8;
    if inst.predicate.is_some() {
      flags |= 32;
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
      if i.opcode != "setp" || !matches!(i.operands.len(), 3 | 4) {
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
    let warp_setp = is_warp_boundary_setp(inst);
    if tid_x_warp_aligned
      && ((inst.opcode == "shr" && inst.operands.get(2).and_then(Operand::as_i64).is_some_and(|s| s >= 5))
        || (inst.opcode == "div"
          && inst.operands.get(2).and_then(Operand::as_i64).is_some_and(|d| d >= 32 && d % 32 == 0))
        || (inst.opcode == "and"
          && inst.operands.get(2).and_then(Operand::as_i64).is_some_and(|m| (m & 31) == 0))
        || warp_setp)
    {
      flags |= 8;
      if warp_setp && inst.operands.len() == 4 {
        flags |= 64;
      }
    }
    if matches!(inst.opcode, "mov" | "cvt") && inst.operands.len() == 2 {
      flags |= 16;
    }
    let spec = sr.inst_special_srcs[idx];
    if (spec & lane_seed_mask) != 0 {
      flags |= 1;
    }
    if (spec & crate::ir::SPEC_TID_X) != 0 && ((flags & 16) != 0 || (flags & 8) != 0) {
      flags |= 2;
    }
    inst_flags[idx] = flags;
  }

  let words = num_regs.div_ceil(64);
  let nb = kernel.blocks.len();
  let mut div_out = vec![0u64; nb * words];
  let mut tid_out = vec![0u64; nb * words];
  let mut non_tid_out = vec![0u64; nb * words];
  let mut cur_div = vec![0u64; words];
  let mut cur_tid = vec![0u64; words];
  let mut cur_non_tid = vec![0u64; words];

  let step_inst_div = |idx: usize, div: &mut [u64], tid: &mut [u64], non_tid: &mut [u64]| {
    let defs = sr.inst_defs(idx);
    if defs.is_empty() {
      return;
    }
    let flags = inst_flags[idx];
    let pid = sr.inst_pred_id[idx];
    let is_bit = |bits: &[u64], id: u32| (bits[(id as usize) / 64] & (1u64 << ((id as usize) % 64))) != 0;
    let is_pure_tid = |id: u32| is_bit(tid, id) && !is_bit(non_tid, id);
    let pred_div = pid != u32::MAX && is_bit(div, pid);
    let uses = sr.inst_uses(idx);
    let makes_uniform = (flags & 4) != 0;
    let shift_to_warp = (flags & 8) != 0;
    let is_setp4_warp = (flags & 64) != 0;
    let src_is_tid = (flags & 2) != 0 || (uses.len() == 1 && is_pure_tid(uses[0]));
    let src_div = if is_setp4_warp {
      if (flags & 2) != 0 && uses.len() == 1 {
        pred_div || is_bit(div, uses[0])
      } else if uses.len() == 2 && is_pure_tid(uses[0]) {
        pred_div || is_bit(div, uses[1])
      } else {
        pred_div || (flags & 1) != 0 || uses.iter().any(|&u| is_bit(div, u))
      }
    } else {
      let clears_div = makes_uniform || (shift_to_warp && src_is_tid);
      pred_div
        || ((flags & 1) != 0 && !(shift_to_warp && src_is_tid))
        || (!clears_div && uses.iter().any(|&u| is_bit(div, u)))
    };
    let dst_is_tid = !pred_div && (flags & 16) != 0 && src_is_tid;
    let unpred = (flags & 32) == 0;
    for &packed in defs {
      let d = (packed >> 1) as usize;
      let (w, bit) = (d / 64, 1u64 << (d % 64));
      if src_div {
        div[w] |= bit;
      } else if unpred {
        div[w] &= !bit;
      }
      if dst_is_tid {
        tid[w] |= bit;
        if unpred {
          non_tid[w] &= !bit;
        }
      } else {
        non_tid[w] |= bit;
        if unpred {
          tid[w] &= !bit;
        }
      }
    }
  };

  let mut dirty = vec![true; nb];
  let mut any_dirty = true;
  let mut iters = 0usize;
  let max_iters = nb.saturating_mul(2).max(64);
  while any_dirty && iters < max_iters {
    any_dirty = false;
    iters += 1;
    for &bid in &kernel.rpo {
      if !dirty[bid] {
        continue;
      }
      dirty[bid] = false;
      cur_div.fill(0);
      cur_tid.fill(0);
      cur_non_tid.fill(0);
      for &p in &kernel.blocks[bid].preds {
        let prow = p * words;
        for w in 0..words {
          cur_div[w] |= div_out[prow + w];
          cur_tid[w] |= tid_out[prow + w];
          cur_non_tid[w] |= non_tid_out[prow + w];
        }
      }
      for idx in kernel.blocks[bid].inst_range.clone() {
        step_inst_div(idx, &mut cur_div, &mut cur_tid, &mut cur_non_tid);
      }
      let row = bid * words;
      let mut out_changed = false;
      for w in 0..words {
        if cur_div[w] != div_out[row + w]
          || cur_tid[w] != tid_out[row + w]
          || cur_non_tid[w] != non_tid_out[row + w]
        {
          div_out[row + w] = cur_div[w];
          tid_out[row + w] = cur_tid[w];
          non_tid_out[row + w] = cur_non_tid[w];
          out_changed = true;
        }
      }
      if out_changed {
        for &s in &kernel.blocks[bid].succs {
          dirty[s] = true;
          any_dirty = true;
        }
      }
    }
  }

  for &bid in &kernel.rpo {
    cur_div.fill(0);
    cur_tid.fill(0);
    cur_non_tid.fill(0);
    for &p in &kernel.blocks[bid].preds {
      let prow = p * words;
      for w in 0..words {
        cur_div[w] |= div_out[prow + w];
        cur_tid[w] |= tid_out[prow + w];
        cur_non_tid[w] |= non_tid_out[prow + w];
      }
    }
    let range = kernel.blocks[bid].inst_range.clone();
    let last_idx = range.end.checked_sub(1);
    for idx in range {
      let inst = &kernel.instructions[idx];
      let pid = sr.inst_pred_id[idx];
      let p_is_div = pid != u32::MAX && (cur_div[(pid as usize) / 64] & (1u64 << ((pid as usize) % 64))) != 0;
      inst_pred_is_div[idx] = p_is_div;
      if inst.opcode == "mbarrier" && inst.has_mod("expect_tx") {
        if let Some(Operand::Reg(r)) = inst.operands.last() {
          if let Some(id) = sr.lookup(r, kernel.inst_scopes[idx]) {
            inst_expect_tx_div[idx] = (cur_div[id / 64] & (1u64 << (id % 64))) != 0;
          }
        }
      }
      let is_div_branch = Some(idx) == last_idx
        && p_is_div
        && ((inst.opcode == "bra" && !inst.has_exact_mod("uni") && kernel.blocks[bid].succs.len() >= 2)
          || (matches!(inst.opcode, "ret" | "exit") && !kernel.blocks[bid].succs.is_empty()));
      if is_div_branch {
        div_branch_blocks.push((bid, inst.predicate.as_ref().map_or("%p", |p| p.reg)));
      }
      step_inst_div(idx, &mut cur_div, &mut cur_tid, &mut cur_non_tid);
    }
  }
  LaneDivergenceInfo { inst_pred_is_div, inst_expect_tx_div, div_branch_blocks }
}

fn check_divergent_sync<'a>(rule_id: &str, kernel: &KernelIr<'a>) -> Vec<Finding> {
  if kernel.blocks.is_empty() || kernel.instructions.is_empty() {
    return Vec::new();
  }
  let has_pred_sync = kernel.instructions.iter().any(|i| i.predicate.is_some() && is_collective_sync_inst(i));
  let has_any_sync = has_pred_sync || kernel.instructions.iter().any(is_collective_sync_inst);
  let has_cond_bra = kernel
    .instructions
    .iter()
    .any(|i| matches!(i.opcode, "bra" | "ret" | "exit") && i.predicate.is_some());
  if !has_any_sync || (!has_pred_sync && !has_cond_bra) {
    return Vec::new();
  }

  let LaneDivergenceInfo { inst_pred_is_div, div_branch_blocks, .. } = compute_lane_divergence(kernel);
  let nb = kernel.blocks.len();

  // 1. Check directly predicated collective syncs (`@%p_div bar.sync / ldmatrix.sync / ...`).
  for &bid in &kernel.rpo {
    for idx in kernel.blocks[bid].inst_range.clone() {
      let inst = &kernel.instructions[idx];
      if inst_pred_is_div[idx] && is_collective_sync_inst(inst) {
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
    }
  }

  // 2. Check collective syncs control-dependent on a lane-divergent branch (`@%p_div bra`).
  // A sync block `c` is control-dependent on divergent branch `b` iff `c` does NOT post-dominate `b`
  // and is reachable from a proper subset of `b`'s successors without leaving `b`'s reconvergence region.
  if !div_branch_blocks.is_empty() && nb <= 512 {
    let mut block_first_sync: Vec<Option<usize>> = vec![None; nb];
    let mut any_sync = false;
    for (bid, blk) in kernel.blocks.iter().enumerate() {
      for idx in blk.inst_range.clone() {
        if is_collective_sync_inst(&kernel.instructions[idx]) {
          block_first_sync[bid] = Some(idx);
          any_sync = true;
          break;
        }
      }
    }
    if any_sync {
      let (pdom, bwords) = compute_post_dominators(kernel);

      // For each divergent branch `b`, walk from each successor stopping at any post-dominator of `b`
      // (allowing `s == b` so single-block divergent self-loops are inspected!).
      let mut visited_gen = vec![0u32; nb];
      let mut cur_gen = 0u32;
      let mut stack = Vec::new();
      for (b, preg) in div_branch_blocks {
        let brow = b * bwords;
        cur_gen += 1;
        stack.clear();
        for &s in &kernel.blocks[b].succs {
          if (s == b || (pdom[brow + s / 64] & (1u64 << (s % 64))) == 0) && visited_gen[s] != cur_gen {
            visited_gen[s] = cur_gen;
            stack.push(s);
          }
        }
        while let Some(c) = stack.pop() {
          if let Some(idx) = block_first_sync[c] {
            let inst = &kernel.instructions[idx];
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
          for &ns in &kernel.blocks[c].succs {
            if (pdom[brow + ns / 64] & (1u64 << (ns % 64))) == 0 && visited_gen[ns] != cur_gen {
              visited_gen[ns] = cur_gen;
              stack.push(ns);
            }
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

/// Rejects static `[sym + offset]` or constant-offset register SMEM accesses (including `cp.async`)
/// that exceed a declared `.shared` buffer size.
fn parse_sym_expr_const<'a>(
  expr: &str,
  decls: &[crate::ir::SharedDecl<'a>],
) -> Option<(&'a str, i64)> {
  let s = expr.trim();
  let (sym_part, mut rest) = if let Some(inner) = s.strip_prefix("generic(") {
    let close = inner.find(')')?;
    (&inner[..close], inner[close + 1..].trim())
  } else {
    let split = s.find(['+', '-']).unwrap_or(s.len());
    (&s[..split], s[split..].trim())
  };
  let sym_name = sym_part.trim();
  let sym_key = decls.iter().rev().find(|d| d.name == sym_name)?.name;
  let mut total = 0i64;
  while !rest.is_empty() {
    let sign = if let Some(r) = rest.strip_prefix('+') {
      rest = r.trim_start();
      1i64
    } else if let Some(r) = rest.strip_prefix('-') {
      rest = r.trim_start();
      -1i64
    } else {
      return None;
    };
    let next = rest.find(['+', '-']).unwrap_or(rest.len());
    let term = crate::ir::parse_ptx_int(rest[..next].trim())?;
    total = total.checked_add(sign.checked_mul(term)?)?;
    rest = rest[next..].trim();
  }
  Some((sym_key, total))
}

pub struct SmemStaticOobRule;

impl Rule for SmemStaticOobRule {
  fn id(&self) -> &str {
    "smem-static-oob"
  }
  fn summary(&self) -> &str {
    "Rejects constant-offset [sym+off] shared-memory accesses (including cp.async) exceeding a static .shared declaration"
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
    let find_size = |sym: &str| -> Option<(&str, u64)> {
      kernel.shared_decls.iter().rev().find(|d| d.name == sym).map(|d| (d.name, d.bytes))
    };
    let lookup = |r: &str, sc: usize| -> Option<usize> { kernel.scoped_regs.lookup(r, sc) };

    let mut sym_regs: Vec<(usize, (&str, i64))> = Vec::new();
    for block in &kernel.blocks {
      sym_regs.clear();
      for idx in block.inst_range.clone() {
        let inst = &kernel.instructions[idx];
        let sc = kernel.inst_scopes[idx];

        // Check SMEM operand on ld/st.shared, ldmatrix/stmatrix, and cp.async destination.
        let smem_op_and_bytes: Option<(&Operand<'_>, u64)> = if inst.is_cp_async() {
          let bytes = inst.operands.get(2).and_then(Operand::as_i64).unwrap_or(16).max(1) as u64;
          inst.operands.first().map(|op| (op, bytes))
        } else if matches!(inst.opcode, "ldmatrix" | "stmatrix") {
          let op_idx = usize::from(inst.opcode == "ldmatrix");
          inst.operands.get(op_idx).map(|op| (op, 16u64))
        } else if matches!(inst.opcode, "ld" | "st") && inst.state_space == StateSpace::Shared {
          let op_idx = usize::from(inst.opcode == "ld");
          inst.operands.get(op_idx).map(|op| (op, u64::from(inst.transfer_bits().div_ceil(8))))
        } else {
          None
        };

        if let Some((Operand::Mem(m), access_bytes)) = smem_op_and_bytes {
          let single_reg = match (m.base, m.extra_regs.as_deref()) {
            (Some(b), None) => Some(b),
            (None, Some([r])) => Some(*r),
            _ => None,
          };
          let resolved: Option<(&str, i64, u64)> = if m.base.is_none() && m.extra_regs.is_none() {
            let inner = m.raw.trim().trim_start_matches('[').trim_end_matches(']');
            let sym = inner.split(['+', '-']).next().unwrap_or("").trim();
            find_size(sym).map(|(k, limit)| (k, m.offset.unwrap_or(0), limit))
          } else if let Some(reg) = single_reg {
            if !sym_regs.is_empty() {
              lookup(reg, sc)
                .and_then(|id| sym_regs.iter().find(|&&(k, _)| k == id).map(|&(_, v)| v))
                .and_then(|(sym, base_off)| {
                  find_size(sym).map(|(k, limit)| (k, base_off.saturating_add(m.offset.unwrap_or(0)), limit))
                })
            } else {
              None
            }
          } else {
            None
          };
          if let Some((sym, off, limit)) = resolved {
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

        // Track intra-block constant-offset symbolic SMEM pointers (`mov`/`cvta.to.shared`/`add`/`sub`).
        let mut updated_dst: Option<(usize, (&str, i64))> = None;
        if inst.predicate.is_none() {
          if matches!(inst.opcode, "mov" | "cvta" | "cvt") && inst.operands.len() == 2 {
            if let Some(Operand::Reg(dst)) = inst.operands.first() {
              let val = match &inst.operands[1] {
                Operand::Ident(sym) => find_size(sym).map(|(k, _)| (k, 0)),
                Operand::SymExpr(expr) => parse_sym_expr_const(expr, &kernel.shared_decls),
                Operand::Reg(src) if !sym_regs.is_empty() => {
                  lookup(src, sc).and_then(|id| sym_regs.iter().find(|&&(k, _)| k == id).map(|&(_, v)| v))
                }
                _ => None,
              };
              if let Some(v) = val {
                if let Some(dst_id) = lookup(dst, sc) {
                  updated_dst = Some((dst_id, v));
                }
              }
            }
          } else if !sym_regs.is_empty()
            && matches!(inst.opcode, "add" | "sub")
            && inst.operands.len() == 3
            && inst.dtype.is_some_and(crate::ir::DataType::is_int)
          {
            if let Some(Operand::Reg(dst)) = inst.operands.first() {
              let is_32 = inst.dtype.map_or(0, crate::ir::DataType::bit_width) == 32;
              let norm = |v: i64| if is_32 { (v as i32) as i64 } else { v };
              let sign = if inst.opcode == "sub" { -1i64 } else { 1i64 };
              let val = if let (Operand::Reg(src), Some(imm)) = (&inst.operands[1], inst.operands[2].as_i64()) {
                lookup(src, sc)
                  .and_then(|id| sym_regs.iter().find(|&&(k, _)| k == id).map(|&(_, v)| v))
                  .map(|(sym, off)| (sym, off.saturating_add(norm(imm).saturating_mul(sign))))
              } else if inst.opcode == "add" {
                if let (Some(imm), Operand::Reg(src)) = (inst.operands[1].as_i64(), &inst.operands[2]) {
                  lookup(src, sc)
                    .and_then(|id| sym_regs.iter().find(|&&(k, _)| k == id).map(|&(_, v)| v))
                    .map(|(sym, off)| (sym, off.saturating_add(norm(imm))))
                } else {
                  None
                }
              } else {
                None
              };
              if let Some(v) = val {
                if let Some(dst_id) = lookup(dst, sc) {
                  updated_dst = Some((dst_id, v));
                }
              }
            }
          }
        }
        if !sym_regs.is_empty() {
          inst.for_each_dst_reg(|r| {
            if let Some(id) = lookup(r, sc) {
              if let Some(pos) = sym_regs.iter().position(|&(k, _)| k == id) {
                sym_regs.swap_remove(pos);
              }
            }
          });
        }
        if let Some((dst_id, val)) = updated_dst {
          sym_regs.push((dst_id, val));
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

    let cta_threads = kernel.directives.threads_per_cta();
    let is_cta_bar = |i: &Instruction<'_>| crate::rules::pipeline::is_full_cta_barrier(i, cta_threads);
    let is_smem_write = |i: &Instruction<'_>| {
      (matches!(i.opcode, "st" | "atom" | "red") && i.state_space == StateSpace::Shared)
        || i.opcode == "stmatrix"
        || i.is_cp_async()
    };
    let is_smem_read = |i: &Instruction<'_>| {
      (i.opcode == "ld" && i.state_space == StateSpace::Shared) || i.opcode == "ldmatrix"
    };

    for lp in &kernel.loops {
      if lp.is_mbarrier_spin || lp.has_nested_compute {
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
      if !has_bar || !has_read {
        continue;
      }

      // 1. Propagate `read_since_bar` inside `lp` WITHOUT crossing back-edge to `lp.header`,
      //    so `out_read[b]` is true iff `b` can exit with an unbarriered SMEM read live.
      let nb = kernel.blocks.len();
      let mut out_read = vec![false; nb];
      let mut changed = true;
      let mut iters = 0usize;
      while changed && iters < lp.body.len().saturating_mul(3).max(8) {
        changed = false;
        iters += 1;
        for &bid in &lp.body {
          let mut live = if bid == lp.header {
            false
          } else {
            kernel.blocks[bid].preds.iter().any(|&p| lp.body.contains(&p) && out_read[p])
          };
          for inst in &kernel.instructions[kernel.blocks[bid].inst_range.clone()] {
            if is_cta_bar(inst) {
              live = false;
            } else if is_smem_read(inst) {
              live = true;
            }
          }
          if out_read[bid] != live {
            out_read[bid] = live;
            changed = true;
          }
        }
      }

      // 2a. Back-edge WAR check (single-stage loops only: multistage cp.async alternates stage slots).
      if has_write && !has_multistage_cp_wait {
        let back_edge_has_live_read =
          kernel.blocks[lp.header].preds.iter().any(|&p| lp.body.contains(&p) && out_read[p]);
        if back_edge_has_live_read {
          let mut visited = vec![false; nb];
          let mut stack = vec![lp.header];
          visited[lp.header] = true;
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
                if s != lp.header && lp.body.contains(&s) && !visited[s] {
                  visited[s] = true;
                  stack.push(s);
                }
              }
            }
          }
        }
      }

      // 2b. Post-loop SMEM reuse WAR check (single aliased `.shared` buffer, including `.extern .shared`):
      //     A loop exit edge carrying an unbarriered SMEM read (including across a back-edge into a
      //     top-tested loop header) into a post-loop SMEM write without an intervening CTA `bar.sync`
      //     allows fast warps to clobber SMEM while slower warps still read the final iteration.
      if kernel.total_shared_decls == 1 {
        let mut exit_live = out_read;
        let back_edge_live =
          kernel.blocks[lp.header].preds.iter().any(|&p| lp.body.contains(&p) && exit_live[p]);
        if back_edge_live {
          let mut bstack = vec![lp.header];
          let mut bvis = vec![false; nb];
          bvis[lp.header] = true;
          while let Some(bid) = bstack.pop() {
            let hit_bar = kernel.instructions[kernel.blocks[bid].inst_range.clone()].iter().any(is_cta_bar);
            if !hit_bar {
              exit_live[bid] = true;
              for &s in &kernel.blocks[bid].succs {
                if lp.body.contains(&s) && !bvis[s] {
                  bvis[s] = true;
                  bstack.push(s);
                }
              }
            }
          }
        }
        let mut visited = vec![false; nb];
        let mut stack = Vec::new();
        for &bid in &lp.body {
          if exit_live[bid] {
            for &s in &kernel.blocks[bid].succs {
              if !lp.body.contains(&s) && !visited[s] {
                visited[s] = true;
                stack.push(s);
              }
            }
          }
        }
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
                loop_depth: inst.loop_depth,
                instruction: inst.format_short(),
                count: 1,
                why_slow: "Post-loop SMEM write reuses the shared buffer after loop SMEM reads with zero intervening bar.sync; fast warps exiting the loop can overwrite SMEM while slower warps are still reading the final iteration (WAR race).".into(),
                mgpu_fix: "Insert `bar.sync 0;` after the loop before reusing shared memory in the epilogue (e.g. for warp reduction).".into(),
              }];
            }
          }
          if !hit_bar {
            for &s in &kernel.blocks[bid].succs {
              if !lp.body.contains(&s) && !visited[s] {
                visited[s] = true;
                stack.push(s);
              }
            }
          }
        }
      }
    }
    Vec::new()
  }
}

/// Global memory address operand + kind helper shared by tail-OOB and u32-overflow rules.
fn gmem_addr_operand<'a>(inst: &'a Instruction<'a>) -> Option<(&'a Operand<'a>, bool)> {
  // Returns `(addr_operand, is_store)`.
  if inst.is_cp_async() {
    return inst.operands.get(1).map(|op| (op, false));
  }
  if inst.state_space != StateSpace::Global {
    return None;
  }
  match inst.opcode {
    "ld" => inst.operands.get(1).map(|op| (op, false)),
    "st" | "red" => inst.operands.first().map(|op| (op, true)),
    "atom" => {
      if matches!(inst.operands.first(), Some(Operand::Mem(_))) {
        inst.operands.first().map(|op| (op, true))
      } else {
        inst.operands.get(1).map(|op| (op, true))
      }
    }
    _ => None,
  }
}

/// Rejects kernels that bounds-check a CTA grid axis (`%ctaid.{x,y,z}`) on some global memory ops
/// (proving non-tile-multiple support) yet leave another global memory op on that same CTA axis
/// unguarded (no predicate, no dominating branch guard, no `cp.async` src-size, and no index clamp).
pub struct UnguardedGmemTailOobRule;

impl Rule for UnguardedGmemTailOobRule {
  fn id(&self) -> &str {
    "unguarded-gmem-tail-oob"
  }
  fn summary(&self) -> &str {
    "Rejects unguarded global memory reads/cp.async/tiled stores along a CTA axis that is bounds-checked elsewhere in the kernel"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }
  fn is_memory_or_pipeline(&self) -> bool {
    true
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    let nb = kernel.blocks.len();
    let sr = &kernel.scoped_regs;
    let num_regs = sr.num_regs;
    if nb == 0 || nb > 512 || num_regs == 0 || kernel.instructions.is_empty() {
      return Vec::new();
    }
    const CTAID_SPEC: u16 = crate::ir::SPEC_CTAID_X | crate::ir::SPEC_CTAID_Y | crate::ir::SPEC_CTAID_Z;
    if !sr.inst_special_srcs.iter().any(|&m| (m & CTAID_SPEC) != 0)
      || !kernel.instructions.iter().any(|i| gmem_addr_operand(i).is_some())
    {
      return Vec::new();
    }

    let lookup = |r: &str, sc: usize| -> Option<usize> { sr.lookup(r, sc) };

    // Per-register 16-bit taint mask:
    // bits 0..3: CTA axes (%ctaid.x=1, %ctaid.y=2, %ctaid.z=4)
    // bit 3 (0x08): derived from %nctaid.* (grid dims, e.g. L2 swizzle)
    // bits 4..7: CTA axes clamped/wrapped via non-grid min/rem/selp
    // bit 7 (0x80): depends on %tid.* / %laneid (distinguishes tiled ops from 1-per-CTA metadata/reduction slots)
    // bit 8 (0x100): L2-swizzle `in_grp = rem(pid, grp_sz)` marker so grouped vs ungrouped axes separate cleanly
    const AXIS_MASK: u16 = 0x0007;
    const NCTAID_BIT: u16 = 0x0008;
    const CLAMP_SHIFT: u16 = 4;
    const TID_BIT: u16 = 0x0080;
    const SWIZ_REM_BIT: u16 = 0x0100;

    #[derive(Clone, Copy)]
    enum TailKind {
      Noop,
      Normal,
      Setp,
      Div,
      Rem,
      Min,
      Selp { pred_id: u32 },
    }
    #[derive(Clone, Copy)]
    enum TailSrc {
      Empty,
      Csr,
      Extra(u32, u32),
    }
    #[derive(Clone, Copy)]
    struct TailOp {
      kind: TailKind,
      src: TailSrc,
      unpred: bool,
      const_mask: u16,
    }
    let spec_to_tail_mask = |spec: u16| -> u16 {
      let mut m = (spec >> 4) & 0x7;
      if (spec & (crate::ir::SPEC_NCTAID_X | crate::ir::SPEC_NCTAID_Y | crate::ir::SPEC_NCTAID_Z)) != 0 {
        m |= NCTAID_BIT;
      }
      if (spec & (crate::ir::SPEC_TID_X | crate::ir::SPEC_TID_Y | crate::ir::SPEC_TID_Z | crate::ir::SPEC_LANEID)) != 0
      {
        m |= TID_BIT;
      }
      m
    };

    let n_inst = kernel.instructions.len();
    let mut ops: Vec<TailOp> = Vec::with_capacity(n_inst);
    let mut extra_src_pool: Vec<u32> = Vec::new();
    let mut any_ctaid = false;

    for (idx, inst) in kernel.instructions.iter().enumerate() {
      let sc = kernel.inst_scopes[idx];
      if sr.inst_defs(idx).is_empty() {
        ops.push(TailOp { kind: TailKind::Noop, src: TailSrc::Empty, unpred: true, const_mask: 0 });
        continue;
      }
      if inst.opcode == "ld" && inst.state_space != StateSpace::Param {
        ops.push(TailOp {
          kind: TailKind::Normal,
          src: TailSrc::Empty,
          unpred: inst.predicate.is_none(),
          const_mask: 0,
        });
        continue;
      }

      let mut const_mask = 0u16;
      let mut src = TailSrc::Csr;
      let mut collect_extra = |skip_n: usize| {
        let start = extra_src_pool.len() as u32;
        for op in inst.operands.iter().skip(skip_n) {
          op.for_each_reg(|r| match r {
            "%ctaid.x" => const_mask |= 1,
            "%ctaid.y" => const_mask |= 2,
            "%ctaid.z" => const_mask |= 4,
            "%nctaid.x" | "%nctaid.y" | "%nctaid.z" => const_mask |= NCTAID_BIT,
            "%tid.x" | "%tid.y" | "%tid.z" | "%laneid" => const_mask |= TID_BIT,
            _ => {
              if let Some(id) = lookup(r, sc) {
                extra_src_pool.push(id as u32);
              }
            }
          });
        }
        TailSrc::Extra(start, extra_src_pool.len() as u32)
      };

      let kind = if inst.opcode == "setp" {
        let both_regs = matches!(
          (inst.operands.get(1), inst.operands.get(2)),
          (Some(Operand::Reg(_)), Some(Operand::Reg(_)))
        );
        if !both_regs {
          let start = extra_src_pool.len() as u32;
          if let Some(op3) = inst.operands.get(3) {
            op3.for_each_reg(|r| {
              if let Some(id) = lookup(r, sc) {
                extra_src_pool.push(id as u32);
              }
            });
          }
          src = TailSrc::Extra(start, extra_src_pool.len() as u32);
        } else {
          const_mask = spec_to_tail_mask(sr.inst_special_srcs[idx]);
        }
        TailKind::Setp
      } else {
        if matches!(inst.opcode, "wgmma" | "call" | "tcgen05" | "tcgen06" | "bar" | "barrier") {
          src = collect_extra(usize::from(inst.opcode != "wgmma"));
        } else {
          const_mask = spec_to_tail_mask(sr.inst_special_srcs[idx]);
        }
        match inst.opcode {
          "div" => TailKind::Div,
          "rem" => TailKind::Rem,
          "min" => TailKind::Min,
          "selp" => {
            let pred_id = match inst.operands.get(3) {
              Some(Operand::Reg(pred) | Operand::NegReg(pred)) => lookup(pred, sc).map_or(u32::MAX, |id| id as u32),
              _ => u32::MAX,
            };
            TailKind::Selp { pred_id }
          }
          _ => TailKind::Normal,
        }
      };
      if (const_mask & AXIS_MASK) != 0 {
        any_ctaid = true;
      }
      ops.push(TailOp { kind, src, unpred: inst.predicate.is_none(), const_mask });
    }
    if !any_ctaid {
      return Vec::new();
    }

    // Compact to only registers reachable in the forward taint cone of `const_mask != 0`
    // so the fixed-point state is a tiny L1-resident flat `Vec<u16>`.
    let mut active = vec![false; num_regs];
    loop {
      let mut grown = false;
      for &bid in &kernel.rpo {
        for idx in kernel.blocks[bid].inst_range.clone() {
          let op = ops[idx];
          if matches!(op.kind, TailKind::Noop) {
            continue;
          }
          let mut hit = op.const_mask != 0;
          if !hit {
            let srcs: &[u32] = match op.src {
              TailSrc::Empty => &[],
              TailSrc::Csr => sr.inst_uses(idx),
              TailSrc::Extra(a, b) => &extra_src_pool[a as usize..b as usize],
            };
            hit = srcs.iter().any(|&sid| active[sid as usize]);
          }
          if !hit {
            if let TailKind::Selp { pred_id } = op.kind {
              if pred_id != u32::MAX && active[pred_id as usize] {
                hit = true;
              }
            }
          }
          if hit {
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
    let mut compact = vec![u32::MAX; num_regs];
    let mut n_active = 0usize;
    for (raw, &a) in active.iter().enumerate() {
      if a {
        compact[raw] = n_active as u32;
        n_active += 1;
      }
    }
    if n_active == 0 {
      return Vec::new();
    }

    // 1. CFG fixed-point taint propagation over compact flat `Vec<u16>` + RPO dirty worklist.
    let mut reg_out = vec![0u16; nb * n_active];
    let mut cur = vec![0u16; n_active];

    let step_op = |idx: usize, op: &TailOp, state: &mut [u16]| {
      if matches!(op.kind, TailKind::Noop) {
        return;
      }
      let defs = sr.inst_defs(idx);
      let mut any_active_dst = false;
      for &packed in defs {
        if compact[(packed >> 1) as usize] != u32::MAX {
          any_active_dst = true;
          break;
        }
      }
      if !any_active_dst {
        return;
      }
      let mut src_m = op.const_mask;
      let srcs: &[u32] = match op.src {
        TailSrc::Empty => &[],
        TailSrc::Csr => sr.inst_uses(idx),
        TailSrc::Extra(a, b) => &extra_src_pool[a as usize..b as usize],
      };
      for &sid in srcs {
        let cid = compact[sid as usize];
        if cid != u32::MAX {
          src_m |= state[cid as usize];
        }
      }
      match op.kind {
        TailKind::Noop => return,
        TailKind::Setp => src_m &= AXIS_MASK | TID_BIT,
        TailKind::Div => {
          if (src_m & NCTAID_BIT) != 0 && (src_m & 0x03) == 0x03 {
            let axis = if (src_m & SWIZ_REM_BIT) != 0 { 1 } else { 2 };
            src_m = (src_m & !(AXIS_MASK | SWIZ_REM_BIT | NCTAID_BIT)) | axis;
          }
        }
        TailKind::Rem => {
          if (src_m & NCTAID_BIT) != 0 && (src_m & 0x03) == 0x03 {
            if (src_m & SWIZ_REM_BIT) != 0 {
              src_m = (src_m & !(AXIS_MASK | SWIZ_REM_BIT | NCTAID_BIT)) | 2;
            } else {
              src_m |= SWIZ_REM_BIT;
            }
          } else if (src_m & NCTAID_BIT) == 0 {
            src_m |= (src_m & AXIS_MASK) << CLAMP_SHIFT;
          }
        }
        TailKind::Min => {
          if (src_m & NCTAID_BIT) == 0 {
            src_m |= (src_m & AXIS_MASK) << CLAMP_SHIFT;
          }
        }
        TailKind::Selp { pred_id } => {
          if pred_id != u32::MAX {
            let cid = compact[pred_id as usize];
            if cid != u32::MAX {
              let pm = state[cid as usize] & AXIS_MASK;
              src_m |= pm << CLAMP_SHIFT;
            }
          }
        }
        TailKind::Normal => {}
      }
      for &packed in defs {
        let cid = compact[(packed >> 1) as usize];
        if cid != u32::MAX {
          if op.unpred {
            state[cid as usize] = src_m;
          } else {
            state[cid as usize] |= src_m;
          }
        }
      }
    };

    let mut dirty = vec![true; nb];
    let mut any_dirty = true;
    let mut iters = 0usize;
    let max_iters = nb.saturating_mul(2).max(32);
    while any_dirty && iters < max_iters {
      any_dirty = false;
      iters += 1;
      for &bid in &kernel.rpo {
        if !dirty[bid] {
          continue;
        }
        dirty[bid] = false;
        cur.fill(0);
        for &p in &kernel.blocks[bid].preds {
          let prow = p * n_active;
          for (dst, &src) in cur.iter_mut().zip(&reg_out[prow..prow + n_active]) {
            *dst |= src;
          }
        }
        for idx in kernel.blocks[bid].inst_range.clone() {
          step_op(idx, &ops[idx], &mut cur);
        }
        let row = bid * n_active;
        let out_slice = &mut reg_out[row..row + n_active];
        if cur != *out_slice {
          out_slice.copy_from_slice(&cur);
          for &s in &kernel.blocks[bid].succs {
            dirty[s] = true;
            any_dirty = true;
          }
        }
      }
    }

    // 2. Collect CTA-guarded conditional branches; only compute post-dominators when needed.
    let mut guard_branches: Vec<(usize, u8)> = Vec::new();
    for &b in &kernel.rpo {
      let succs = &kernel.blocks[b].succs;
      if succs.len() < 2 || succs.contains(&b) {
        continue;
      }
      let Some(last_idx) = kernel.blocks[b].inst_range.end.checked_sub(1) else {
        continue;
      };
      let last = &kernel.instructions[last_idx];
      if last.opcode != "bra" {
        continue;
      }
      let pid = sr.inst_pred_id[last_idx];
      if pid == u32::MAX {
        continue;
      }
      let cid = compact[pid as usize];
      if cid == u32::MAX {
        continue;
      }
      let g = (reg_out[b * n_active + cid as usize] & AXIS_MASK) as u8;
      if g != 0 {
        guard_branches.push((b, g));
      }
    }

    // 3. Block `c` is control-guarded by conditional branch `b` iff `b` strictly dominates `c`,
    //    `c` does NOT post-dominate `b` (excludes loop exits & normal join points), AND `c` is
    //    reachable from a proper subset of `b`'s successors without re-entering `b` (excludes
    //    reconverged blocks when one arm has an early exit). Skip self-loop latches.
    let mut dom_guard = vec![0u8; nb];
    if !guard_branches.is_empty() {
      let (pdom, bwords) = compute_post_dominators(kernel);
      let mut reach_cnt = vec![0u16; nb];
      let mut seen_stamp = vec![0u32; nb];
      let mut cur_stamp = 0u32;
      let mut touched: Vec<usize> = Vec::new();
      let mut stack = Vec::new();
      for (b, g) in guard_branches {
        let succs = &kernel.blocks[b].succs;
        let brow = b * bwords;
        touched.clear();
        for &s in succs {
          if (pdom[brow + s / 64] & (1u64 << (s % 64))) != 0 {
            continue;
          }
          cur_stamp += 1;
          stack.clear();
          seen_stamp[s] = cur_stamp;
          stack.push(s);
          while let Some(c) = stack.pop() {
            if reach_cnt[c] == 0 {
              touched.push(c);
            }
            reach_cnt[c] += 1;
            for &ns in &kernel.blocks[c].succs {
              if ns != b && (pdom[brow + ns / 64] & (1u64 << (ns % 64))) == 0 && seen_stamp[ns] != cur_stamp {
                seen_stamp[ns] = cur_stamp;
                stack.push(ns);
              }
            }
          }
        }
        let n_succ = succs.len() as u16;
        for &c in &touched {
          let cnt = reach_cnt[c];
          reach_cnt[c] = 0;
          if c != b && cnt > 0 && cnt < n_succ && crate::cfg::dominates(b, c, &kernel.idom) {
            dom_guard[c] |= g;
          }
        }
      }
    }

    // 4. Inspect every global memory op: record which CTA axes have explicit bounds checks
    //    (branch/predicate/cp.async src-size — NOT mere `rem` ring-buffer wraps), then flag any
    //    unguarded cp.async or thread-tiled global read/store along a bounds-checked CTA axis.
    struct GmemSite {
      inst_idx: usize,
      addr_axes: u8,
      guarded_axes: u8,
      is_store: bool,
      check_candidate: bool,
    }
    let mut sites: Vec<GmemSite> = Vec::new();
    let mut checked_axes = 0u8;
    let mut checked_store_axes = 0u8;

    for &bid in &kernel.rpo {
      cur.fill(0);
      for &p in &kernel.blocks[bid].preds {
        let prow = p * n_active;
        for (dst, &src) in cur.iter_mut().zip(&reg_out[prow..prow + n_active]) {
          *dst |= src;
        }
      }
      let bg = dom_guard[bid];
      for idx in kernel.blocks[bid].inst_range.clone() {
        let inst = &kernel.instructions[idx];
        let sc = kernel.inst_scopes[idx];
        if let Some((addr_op, is_store)) = gmem_addr_operand(inst) {
          let mut am = 0u16;
          addr_op.for_each_reg(|r| {
            if let Some(id) = lookup(r, sc) {
              let cid = compact[id];
              if cid != u32::MAX {
                am |= cur[cid as usize];
              }
            }
          });
          let addr_axes = (am & AXIS_MASK) as u8;
          if addr_axes != 0 {
            let mut explicit_guard = bg;
            let pid = sr.inst_pred_id[idx];
            if pid != u32::MAX {
              let cid = compact[pid as usize];
              if cid != u32::MAX {
                explicit_guard |= (cur[cid as usize] & AXIS_MASK) as u8;
              }
            }
            if inst.is_cp_async() && inst.operands.len() >= 4 {
              let mut sm = 0u8;
              inst.operands[3].for_each_reg(|r| {
                if let Some(id) = lookup(r, sc) {
                  let cid = compact[id];
                  if cid != u32::MAX {
                    sm |= (cur[cid as usize] & AXIS_MASK) as u8;
                  }
                }
              });
              explicit_guard |= sm;
            }
            let clamp_guard = ((am >> CLAMP_SHIFT) & AXIS_MASK) as u8;
            let guarded = explicit_guard | clamp_guard;
            let g_hit = addr_axes & explicit_guard;
            checked_axes |= g_hit;
            if is_store {
              checked_store_axes |= g_hit;
            }
            // Skip CTA-uniform 1-per-CTA metadata/reduction slots (`tile_meta[ctaid]`, `block_max[ctaid]`),
            // while always checking `cp.async` tile copies and thread-indexed global loads/stores.
            let check_candidate = inst.is_cp_async() || (am & TID_BIT) != 0;
            sites.push(GmemSite { inst_idx: idx, addr_axes, guarded_axes: guarded, is_store, check_candidate });
          }
        }
        step_op(idx, &ops[idx], &mut cur);
      }
    }

    if checked_axes == 0 {
      return Vec::new();
    }
    let axis_name = |m: u8| -> &'static str {
      match m {
        1 => "%ctaid.x",
        2 => "%ctaid.y",
        4 => "%ctaid.z",
        3 => "%ctaid.x/%ctaid.y",
        5 => "%ctaid.x/%ctaid.z",
        6 => "%ctaid.y/%ctaid.z",
        _ => "%ctaid.{x,y,z}",
      }
    };

    let mut offenders: Vec<(usize, u8)> = Vec::new();
    for s in &sites {
      let relevant = if s.is_store { checked_store_axes } else { checked_axes };
      let missing = (s.addr_axes & relevant) & !s.guarded_axes;
      if s.check_candidate && missing != 0 {
        offenders.push((s.inst_idx, missing));
      }
    }
    if let Some(&(first_idx, missing)) = offenders.first() {
      let inst = &kernel.instructions[first_idx];
      return vec![Finding {
        rule_id: self.id().into(),
        severity: Severity::Reject,
        kernel: kernel.name.to_string(),
        line: inst.line,
        loop_depth: inst.loop_depth,
        instruction: inst.format_short(),
        count: offenders.len(),
        why_slow: format!(
          "Unguarded global memory access along {} while other global accesses in this kernel bounds-check {} (non-tile-multiple shapes will read/write out of bounds).",
          axis_name(missing),
          axis_name(missing)
        ),
        mgpu_fix: "Guard this access with a bounds check on the CTA coordinate (`setp.lt` + `@%p`/branch, `min`/`selp` clamp, or `cp.async` 4th `src-size` operand).".into(),
      }];
    }
    Vec::new()
  }
}

/// Flags 32-bit `mul.lo`/`mad.lo` dynamic-stride offset arithmetic widened to 64-bit for global memory
/// pointers, which silently wraps modulo 2^32 on large tensors (>= 4 GB bytes or >= 2^32 elements).
pub struct U32GmemOffsetOverflowRule;

impl Rule for U32GmemOffsetOverflowRule {
  fn id(&self) -> &str {
    "u32-gmem-offset-overflow"
  }
  fn summary(&self) -> &str {
    "Flags 32-bit dynamic mul.lo/mad.lo global pointer offset arithmetic that wraps at 4 GB / 2^32 elements"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }
  fn is_memory_or_pipeline(&self) -> bool {
    true
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    let nb = kernel.blocks.len();
    let num_regs = kernel.scoped_regs.num_regs;
    if nb == 0 || num_regs == 0 || kernel.instructions.is_empty() {
      return Vec::new();
    }
    let mut has_gmem = false;
    let mut has_mul32_lo = false;
    let mut has_widen64 = false;
    let mut has_i32_div = false;
    for i in &kernel.instructions {
      if gmem_addr_operand(i).is_some() {
        has_gmem = true;
      }
      let bits = i.dtype.map_or(0, |d| d.bit_width());
      if matches!(i.opcode, "mul" | "mad") && bits == 32 {
        if i.has_exact_mod("lo") {
          has_mul32_lo = true;
        } else if i.has_exact_mod("wide") {
          has_widen64 = true;
        }
      } else if i.opcode == "cvt" && matches!(i.dtype, Some(crate::ir::DataType::U64 | crate::ir::DataType::S64)) {
        has_widen64 = true;
      } else if i.opcode == "div"
        && i.predicate.is_none()
        && matches!(i.dtype, Some(crate::ir::DataType::S32 | crate::ir::DataType::U32))
      {
        has_i32_div = true;
      }
    }
    if !has_gmem || !has_mul32_lo || !has_widen64 {
      return Vec::new();
    }
    let lookup = |r: &str, sc: usize| -> Option<usize> { kernel.scoped_regs.lookup(r, sc) };

    const MUL32_DYN: u16 = 1;
    const MUL32_BYTE: u16 = 2;
    const WIDE_ELEM: u16 = 4;
    const WIDE_BYTE: u16 = 8;
    const CTA_SMALL: u16 = 16;
    const NON_CTA_SMALL: u16 = 32;
    const GRID_YZ_U16: u16 = 64;
    const NON_GRID_YZ_U16: u16 = 128;
    const U16_PROD: u16 = 256;

    let sr = &kernel.scoped_regs;
    let is_cta_small_special = |r: &str| {
      matches!(
        r,
        "%tid.x" | "%tid.y" | "%tid.z" | "%ntid.x" | "%ntid.y" | "%ntid.z" | "%laneid" | "%warpid" | "%nwarpid"
      )
    };
    // Hardware gridDim.{y,z} <= 65535 on all NVIDIA GPUs, so products of two u16 grid indices never overflow u32.
    let is_grid_yz_special = |r: &str| matches!(r, "%ctaid.y" | "%ctaid.z" | "%nctaid.y" | "%nctaid.z");

    // Detect per-block exact NVCC `x % d` lowering (`div q, x, d; mul.lo prod, q, d; sub rem, x, prod`)
    // matching exact dividend `x` and divisor `d` (register or constant) so unrelated `sub`s never lose taint.
    let rem_sub = if has_i32_div {
      let mut rem_sub = vec![false; kernel.instructions.len()];
      #[derive(Clone, Copy, PartialEq, Eq)]
      enum DivOpnd {
        Reg(u32),
        Imm(i64),
      }
      let mut div_defs: FastHashMap<u32, (u32, DivOpnd)> = FastHashMap::default();
      let mut div_prods: FastHashMap<u32, u32> = FastHashMap::default();
      for blk in &kernel.blocks {
        div_defs.clear();
        div_prods.clear();
        for idx in blk.inst_range.clone() {
          let inst = &kernel.instructions[idx];
          let sc = kernel.inst_scopes[idx];
          let is_i32 = matches!(inst.dtype, Some(crate::ir::DataType::S32 | crate::ir::DataType::U32));
          let op_reg = |i: usize| match inst.operands.get(i) {
            Some(Operand::Reg(r)) => lookup(r, sc).map(|id| id as u32),
            _ => None,
          };
          let op_div = |i: usize| match inst.operands.get(i) {
            Some(Operand::Reg(r)) => lookup(r, sc).map(|id| DivOpnd::Reg(id as u32)),
            Some(op) => op.as_i64().map(DivOpnd::Imm),
            None => None,
          };
          let mut new_div: Option<(u32, (u32, DivOpnd))> = None;
          let mut new_prod: Option<(u32, u32)> = None;
          if is_i32 && inst.predicate.is_none() {
            if inst.opcode == "div" {
              if let (Some(q), Some(x), Some(d)) = (op_reg(0), op_reg(1), op_div(2)) {
                if q != x && d != DivOpnd::Reg(q) {
                  new_div = Some((q, (x, d)));
                }
              }
            } else if inst.opcode == "mul" && inst.has_exact_mod("lo") && !div_defs.is_empty() {
              if let (Some(p), Some(a), Some(b)) = (op_reg(0), op_div(1), op_div(2)) {
                let matched_x = match (a, b) {
                  (DivOpnd::Reg(qa), db) if div_defs.get(&qa).is_some_and(|&(_, d)| d == db) => {
                    div_defs.get(&qa).map(|&(x, _)| x)
                  }
                  (da, DivOpnd::Reg(qb)) if div_defs.get(&qb).is_some_and(|&(_, d)| d == da) => {
                    div_defs.get(&qb).map(|&(x, _)| x)
                  }
                  _ => None,
                };
                if let Some(x) = matched_x {
                  if p != x {
                    new_prod = Some((p, x));
                  }
                }
              }
            } else if inst.opcode == "sub" && !div_prods.is_empty() {
              if let (Some(lhs), Some(rhs)) = (op_reg(1), op_reg(2)) {
                if div_prods.get(&rhs).is_some_and(|&x| x == lhs) {
                  rem_sub[idx] = true;
                }
              }
            }
          }
          if !div_defs.is_empty() || !div_prods.is_empty() {
            for &packed in sr.inst_defs(idx) {
              let id32 = packed >> 1;
              div_defs.retain(|&k, &mut (x, d)| k != id32 && x != id32 && d != DivOpnd::Reg(id32));
              div_prods.retain(|&k, &mut x| k != id32 && x != id32);
            }
          }
          if let Some((q, info)) = new_div {
            div_defs.insert(q, info);
          }
          if let Some((p, x)) = new_prod {
            div_prods.insert(p, x);
          }
        }
      }
      rem_sub
    } else {
      Vec::new()
    };

    // Pre-encode per-instruction operands and compact to only registers actually read by
    // integer/pointer ops or global-memory addresses (drops floats/fragments/predicates).
    #[derive(Clone, Copy)]
    enum U32OpKind {
      Clear,
      MulMadLo { is_mad: bool, is_signed: bool, imm_ge2: bool },
      Shl32 { shift_ge1: bool, shift_le8: bool },
      Cvt64,
      MulMadWide { is_mad: bool },
      Prop64,
      Prop32 { is_unary_cta: bool, is_bin_cta: bool, is_rem_sub: bool },
    }
    #[derive(Clone, Copy)]
    struct U32Op {
      kind: U32OpKind,
      unpred: bool,
      op_special_cta: [bool; 3],
      op_special_u16: [bool; 3],
      op_small_imm: [bool; 3],
      op_u16_imm: [bool; 3],
      op_is_reg: [bool; 3],
      op_reg: [u32; 3],
      op_extra_start: u32,
      op_extra_end: u32,
    }
    let n_inst = kernel.instructions.len();
    let mut ops: Vec<U32Op> = Vec::with_capacity(n_inst);
    let mut extra_src_pool: Vec<u32> = Vec::new();
    let mut used_reg = vec![false; num_regs];

    for (idx, inst) in kernel.instructions.iter().enumerate() {
      let sc = kernel.inst_scopes[idx];
      if let Some((addr_op, _)) = gmem_addr_operand(inst) {
        addr_op.for_each_reg(|r| {
          if let Some(id) = lookup(r, sc) {
            used_reg[id] = true;
          }
        });
      }
      let bits = inst.dtype.map_or(0, |d| d.bit_width());
      let kind = if sr.inst_defs(idx).is_empty() {
        U32OpKind::Clear
      } else if matches!(inst.opcode, "mul" | "mad") && inst.has_exact_mod("lo") && bits == 32 {
        let imm = inst
          .operands
          .get(2)
          .and_then(Operand::as_i64)
          .or_else(|| inst.operands.get(1).and_then(Operand::as_i64));
        U32OpKind::MulMadLo {
          is_mad: inst.opcode == "mad",
          is_signed: inst.dtype == Some(crate::ir::DataType::S32),
          imm_ge2: imm.is_some_and(|c| c.unsigned_abs() >= 2),
        }
      } else if inst.opcode == "shl" && bits == 32 {
        let shift_opt = inst.operands.get(2).and_then(Operand::as_i64);
        U32OpKind::Shl32 {
          shift_ge1: shift_opt.unwrap_or(1) >= 1,
          shift_le8: shift_opt.is_some_and(|s| (0..=8).contains(&s)),
        }
      } else if inst.opcode == "cvt" && matches!(inst.dtype, Some(crate::ir::DataType::U64 | crate::ir::DataType::S64)) {
        U32OpKind::Cvt64
      } else if matches!(inst.opcode, "mul" | "mad") && inst.has_exact_mod("wide") && bits == 32 {
        U32OpKind::MulMadWide { is_mad: inst.opcode == "mad" }
      } else if matches!(inst.opcode, "add" | "sub" | "or" | "mov" | "selp" | "shl" | "shr" | "and" | "cvta")
        || (matches!(inst.opcode, "mul" | "mad") && bits == 64)
      {
        if bits == 64 || inst.opcode == "cvta" {
          U32OpKind::Prop64
        } else if bits == 32 {
          U32OpKind::Prop32 {
            is_unary_cta: matches!(inst.opcode, "mov" | "and" | "shr"),
            is_bin_cta: matches!(inst.opcode, "add" | "sub" | "or"),
            is_rem_sub: rem_sub.get(idx).copied().unwrap_or(false),
          }
        } else {
          U32OpKind::Clear
        }
      } else {
        U32OpKind::Clear
      };

      let mut op_special_cta = [false; 3];
      let mut op_special_u16 = [false; 3];
      let mut op_small_imm = [false; 3];
      let mut op_u16_imm = [false; 3];
      let mut op_is_reg = [false; 3];
      let mut op_reg = [u32::MAX; 3];
      let op_extra_start = extra_src_pool.len() as u32;
      if !matches!(kind, U32OpKind::Clear) {
        for slot in 0..3 {
          if let Some(op) = inst.operands.get(slot + 1) {
            if let Some(c) = op.as_i64() {
              op_small_imm[slot] = c.unsigned_abs() <= 1024;
              op_u16_imm[slot] = (0..=65535).contains(&c);
            }
            if let Operand::Reg(r) = op {
              op_is_reg[slot] = true;
              if is_cta_small_special(r) {
                op_special_cta[slot] = true;
                op_special_u16[slot] = true;
              } else if is_grid_yz_special(r) {
                op_special_u16[slot] = true;
              } else if let Some(id) = lookup(r, sc) {
                op_reg[slot] = id as u32;
                used_reg[id] = true;
              }
            } else {
              op.for_each_reg(|r| {
                if is_cta_small_special(r) {
                  op_special_cta[slot] = true;
                  op_special_u16[slot] = true;
                } else if is_grid_yz_special(r) {
                  op_special_u16[slot] = true;
                } else if let Some(id) = lookup(r, sc) {
                  used_reg[id] = true;
                  if op_reg[slot] == u32::MAX {
                    op_reg[slot] = id as u32;
                  } else {
                    extra_src_pool.push(((slot as u32) << 30) | (id as u32));
                  }
                }
              });
            }
          }
        }
      }
      let op_extra_end = extra_src_pool.len() as u32;

      ops.push(U32Op {
        kind,
        unpred: inst.predicate.is_none(),
        op_special_cta,
        op_special_u16,
        op_small_imm,
        op_u16_imm,
        op_is_reg,
        op_reg,
        op_extra_start,
        op_extra_end,
      });
    }

    let mut compact = vec![u32::MAX; num_regs];
    let mut n_active = 0usize;
    for (raw, &u) in used_reg.iter().enumerate() {
      if u {
        compact[raw] = n_active as u32;
        n_active += 1;
      }
    }
    if n_active == 0 {
      return Vec::new();
    }
    for op in &mut ops {
      for r in &mut op.op_reg {
        if *r != u32::MAX {
          *r = compact[*r as usize];
        }
      }
    }
    for packed in &mut extra_src_pool {
      let slot_bits = *packed & 0xC000_0000;
      let cid = compact[(*packed & 0x3FFF_FFFF) as usize];
      *packed = slot_bits | cid;
    }

    let step_op = |idx: usize, op: &U32Op, state: &mut [u16]| {
      let defs = sr.inst_defs(idx);
      if defs.is_empty() {
        return;
      }
      let mut any_dst = false;
      for &packed in defs {
        if compact[(packed >> 1) as usize] != u32::MAX {
          any_dst = true;
          break;
        }
      }
      if !any_dst {
        return;
      }

      let op_taint = |slot: usize, st: &[u16]| -> u16 {
        let mut m = if op.op_special_cta[slot] { CTA_SMALL } else { 0 };
        if op.op_reg[slot] != u32::MAX {
          m |= st[op.op_reg[slot] as usize];
        }
        if op.op_extra_start != op.op_extra_end {
          for &packed in &extra_src_pool[op.op_extra_start as usize..op.op_extra_end as usize] {
            if ((packed >> 30) as usize) == slot {
              m |= st[(packed & 0x3FFF_FFFF) as usize];
            }
          }
        }
        m
      };
      let slot_reg_is_cta_small = |slot: usize, t: u16| -> bool {
        op.op_is_reg[slot]
          && (op.op_special_cta[slot]
            || (op.op_reg[slot] != u32::MAX && (t & CTA_SMALL) != 0 && (t & NON_CTA_SMALL) == 0))
      };
      let slot_is_cta_small_or_imm = |slot: usize, t: u16| -> bool {
        op.op_small_imm[slot] || slot_reg_is_cta_small(slot, t)
      };
      let slot_reg_is_u16 = |slot: usize, t: u16| -> bool {
        op.op_is_reg[slot]
          && (op.op_special_u16[slot]
            || (op.op_reg[slot] != u32::MAX
              && (((t & CTA_SMALL) != 0 && (t & NON_CTA_SMALL) == 0)
                || ((t & GRID_YZ_U16) != 0 && (t & NON_GRID_YZ_U16) == 0))))
      };
      let slot_is_u16_or_imm = |slot: usize, t: u16| -> bool {
        op.op_u16_imm[slot] || slot_reg_is_u16(slot, t)
      };

      let mut dst_taint = 0u16;
      match op.kind {
        U32OpKind::Clear => {}
        U32OpKind::MulMadLo { is_mad, is_signed, imm_ge2 } => {
          let t0 = op_taint(0, state);
          let t1 = op_taint(1, state);
          let t2 = if is_mad { op_taint(2, state) } else { 0 };
          let any_cta_reg = slot_reg_is_cta_small(0, t0) || slot_reg_is_cta_small(1, t1);
          let both_cta_small =
            any_cta_reg && slot_is_cta_small_or_imm(0, t0) && slot_is_cta_small_or_imm(1, t1);
          let both_u16 = !is_signed
            && slot_is_u16_or_imm(0, t0)
            && slot_is_u16_or_imm(1, t1)
            && (!is_mad || slot_is_u16_or_imm(2, t2));
          if op.op_is_reg[0] && op.op_is_reg[1] && !both_cta_small && !both_u16 {
            dst_taint |= MUL32_DYN | ((t0 | t1 | t2) & (MUL32_DYN | MUL32_BYTE));
          } else if both_cta_small && (!is_mad || slot_is_cta_small_or_imm(2, t2)) {
            dst_taint |= CTA_SMALL;
          } else if both_u16 {
            // Unsigned `u16 * u16 + u16 < 2^32`: safe if widened directly to 64-bit, but carries
            // `U16_PROD` so subsequent 32-bit byte scaling (`shl.b32` / `* elem_bytes`) still rejects.
            dst_taint |= U16_PROD | ((t0 | t1 | t2) & (MUL32_DYN | MUL32_BYTE));
          } else {
            let src_mul = (t0 | t1) & (MUL32_DYN | MUL32_BYTE | U16_PROD);
            if src_mul != 0 && imm_ge2 {
              dst_taint |= MUL32_DYN | MUL32_BYTE;
            } else {
              dst_taint |= (t0 | t1 | t2) & (MUL32_DYN | MUL32_BYTE | U16_PROD);
            }
          }
        }
        U32OpKind::Shl32 { shift_ge1, shift_le8 } => {
          let t0 = op_taint(0, state);
          if (t0 & (MUL32_DYN | MUL32_BYTE | U16_PROD)) != 0 && shift_ge1 {
            dst_taint |= MUL32_DYN | MUL32_BYTE;
          } else if slot_reg_is_cta_small(0, t0) && shift_le8 {
            dst_taint |= CTA_SMALL;
          }
        }
        U32OpKind::Cvt64 => {
          let t0 = op_taint(0, state);
          if (t0 & MUL32_BYTE) != 0 {
            dst_taint |= WIDE_BYTE | WIDE_ELEM;
          } else if (t0 & MUL32_DYN) != 0 {
            dst_taint |= WIDE_ELEM;
          }
        }
        U32OpKind::MulMadWide { is_mad } => {
          let t12 = op_taint(0, state) | op_taint(1, state);
          if (t12 & (MUL32_DYN | MUL32_BYTE)) != 0 {
            dst_taint |= WIDE_ELEM;
          }
          if is_mad {
            dst_taint |= op_taint(2, state) & (WIDE_ELEM | WIDE_BYTE);
          }
        }
        U32OpKind::Prop64 => {
          let m = op_taint(0, state) | op_taint(1, state) | op_taint(2, state);
          dst_taint |= m & (WIDE_ELEM | WIDE_BYTE);
        }
        U32OpKind::Prop32 { is_unary_cta, is_bin_cta, is_rem_sub } => {
          let t0 = op_taint(0, state);
          let t1 = op_taint(1, state);
          let m = if is_rem_sub {
            // Exact `x % d` remainder clears `MUL32_DYN`/`U16_PROD`, preserving pre-existing byte-overflow taint.
            t0 & MUL32_BYTE
          } else {
            t0 | t1 | op_taint(2, state)
          };
          dst_taint |= m & (MUL32_DYN | MUL32_BYTE | U16_PROD);
          if (dst_taint & (MUL32_DYN | MUL32_BYTE | U16_PROD)) == 0 {
            if (is_unary_cta && slot_reg_is_cta_small(0, t0))
              || (is_bin_cta
                && (slot_reg_is_cta_small(0, t0) || slot_reg_is_cta_small(1, t1))
                && slot_is_cta_small_or_imm(0, t0)
                && slot_is_cta_small_or_imm(1, t1))
            {
              dst_taint |= CTA_SMALL;
            } else if is_unary_cta && slot_reg_is_u16(0, t0) {
              dst_taint |= GRID_YZ_U16;
            }
          }
        }
      }
      if (dst_taint & CTA_SMALL) == 0 {
        dst_taint |= NON_CTA_SMALL;
      }
      if (dst_taint & (CTA_SMALL | GRID_YZ_U16)) == 0 {
        dst_taint |= NON_GRID_YZ_U16;
      }
      for &packed in defs {
        let cid = compact[(packed >> 1) as usize];
        if cid != u32::MAX {
          if op.unpred {
            state[cid as usize] = dst_taint;
          } else {
            state[cid as usize] |= dst_taint;
          }
        }
      }
    };

    let mut reg_out = vec![0u16; nb * n_active];
    let mut cur = vec![0u16; n_active];
    let mut dirty = vec![true; nb];
    let mut iters = 0usize;
    let max_iters = nb.saturating_mul(2).max(32);
    while iters < max_iters {
      let mut any_changed = false;
      iters += 1;
      for &bid in &kernel.rpo {
        if !dirty[bid] {
          continue;
        }
        dirty[bid] = false;
        cur.fill(0);
        for &p in &kernel.blocks[bid].preds {
          let prow = p * n_active;
          for (dst, &src) in cur.iter_mut().zip(&reg_out[prow..prow + n_active]) {
            *dst |= src;
          }
        }
        for idx in kernel.blocks[bid].inst_range.clone() {
          step_op(idx, &ops[idx], &mut cur);
        }
        let row = bid * n_active;
        let out_slice = &mut reg_out[row..row + n_active];
        if cur != *out_slice {
          out_slice.copy_from_slice(&cur);
          any_changed = true;
          for &s in &kernel.blocks[bid].succs {
            dirty[s] = true;
          }
        }
      }
      if !any_changed {
        break;
      }
    }

    let mut byte_hits: Vec<usize> = Vec::new();
    let mut elem_hits: Vec<usize> = Vec::new();
    for &bid in &kernel.rpo {
      cur.fill(0);
      for &p in &kernel.blocks[bid].preds {
        let prow = p * n_active;
        for (dst, &src) in cur.iter_mut().zip(&reg_out[prow..prow + n_active]) {
          *dst |= src;
        }
      }
      for idx in kernel.blocks[bid].inst_range.clone() {
        let inst = &kernel.instructions[idx];
        let sc = kernel.inst_scopes[idx];
        if let Some((addr_op, _)) = gmem_addr_operand(inst) {
          let mut am = 0u16;
          addr_op.for_each_reg(|r| {
            if let Some(id) = lookup(r, sc) {
              let cid = compact[id];
              if cid != u32::MAX {
                am |= cur[cid as usize];
              }
            }
          });
          if (am & WIDE_BYTE) != 0 {
            byte_hits.push(idx);
          } else if (am & WIDE_ELEM) != 0 {
            elem_hits.push(idx);
          }
        }
        step_op(idx, &ops[idx], &mut cur);
      }
    }

    if let Some(&first_idx) = byte_hits.first() {
      let inst = &kernel.instructions[first_idx];
      return vec![Finding::at_inst(
        self.id(),
        Severity::Reject,
        kernel,
        inst,
        byte_hits.len(),
        "Global pointer offset computes dynamic row*stride AND byte scaling in 32-bit (mul.lo/mad.lo + shl.b32) before widening to 64-bit, silently wrapping modulo 4 GB on large tensors.",
        "Compute 2D/3D global byte offsets in 64-bit using `mul.wide.u32` + `add.u64` + `shl.b64` instead of widening a 32-bit `mul.lo`/`mad.lo`.",
      )];
    }
    if let Some(&first_idx) = elem_hits.first() {
      let inst = &kernel.instructions[first_idx];
      return vec![Finding::at_inst(
        self.id(),
        Severity::Warn,
        kernel,
        inst,
        elem_hits.len(),
        "Global pointer offset multiplies two dynamic 32-bit registers with mul.lo/mad.lo before widening to 64-bit, which silently wraps modulo 2^32 elements on very large tensors.",
        "Use `mul.wide.u32 %rd_off, %row, %stride` + `add.u64` + `shl.b64` to keep the full 64-bit index.",
      )];
    }
    Vec::new()
  }
}

/// Validates PTX named CTA barrier IDs (`0..=15`, including interval-tracked dynamic register IDs
/// and partial-CTA barrier-0 aliasing) and thread arrival counts (non-zero multiples of 32, <= CTA threads).
pub struct NamedBarrierInvalidRule;

#[derive(Clone, Copy, PartialEq, Eq)]
enum IntRange {
  Top,
  Bounded(i64, i64),
  Unknown,
}

impl IntRange {
  fn join(self, other: Self) -> Self {
    match (self, other) {
      (Self::Top, x) | (x, Self::Top) => x,
      (Self::Bounded(a0, a1), Self::Bounded(b0, b1)) => Self::Bounded(a0.min(b0), a1.max(b1)),
      _ => Self::Unknown,
    }
  }
}

fn bit_cover_i64(lo: i64, hi: i64) -> i64 {
  if lo == hi {
    hi
  } else if hi <= 0 {
    0
  } else {
    let bits = 64 - (hi as u64).leading_zeros();
    if bits >= 63 { i64::MAX } else { (1i64 << bits) - 1 }
  }
}

fn checked_i32_range(lo: i128, hi: i128, is_signed: bool) -> IntRange {
  if lo == hi {
    let w = if is_signed { i64::from(lo as i32) } else { i64::from(lo as u32) };
    return IntRange::Bounded(w, w);
  }
  let (min_b, max_b) = if is_signed {
    (i128::from(i32::MIN), i128::from(i32::MAX))
  } else {
    (0i128, i128::from(u32::MAX))
  };
  if lo >= min_b && hi <= max_b {
    IntRange::Bounded(lo as i64, hi as i64)
  } else {
    IntRange::Unknown
  }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum CmpKind {
  Eq,
  Ne,
  Lt,
  Le,
  Gt,
  Ge,
}

impl CmpKind {
  fn invert(self) -> Self {
    match self {
      Self::Eq => Self::Ne,
      Self::Ne => Self::Eq,
      Self::Lt => Self::Ge,
      Self::Le => Self::Gt,
      Self::Gt => Self::Le,
      Self::Ge => Self::Lt,
    }
  }
  fn flip(self) -> Self {
    match self {
      Self::Eq => Self::Eq,
      Self::Ne => Self::Ne,
      Self::Lt => Self::Gt,
      Self::Le => Self::Ge,
      Self::Gt => Self::Lt,
      Self::Ge => Self::Le,
    }
  }
  fn refine_interval(self, lo: i64, hi: i64, c: i64) -> Option<(i64, i64)> {
    let (nlo, nhi) = match self {
      Self::Eq => (lo.max(c), hi.min(c)),
      Self::Ne => {
        if lo == c && hi == c {
          return None;
        } else if lo == c {
          (c.saturating_add(1), hi)
        } else if hi == c {
          (lo, c.saturating_sub(1))
        } else {
          (lo, hi)
        }
      }
      Self::Lt => (lo, hi.min(c.saturating_sub(1))),
      Self::Le => (lo, hi.min(c)),
      Self::Gt => (lo.max(c.saturating_add(1)), hi),
      Self::Ge => (lo.max(c), hi),
    };
    if nlo > nhi { None } else { Some((nlo, nhi)) }
  }
  fn refine(self, r: IntRange, c: i64, is_unsigned: bool) -> IntRange {
    let IntRange::Bounded(lo, hi) = r else {
      return r;
    };
    if !is_unsigned {
      let cs = i64::from(c as i32);
      if lo >= i64::from(i32::MIN) && hi <= i64::from(i32::MAX) {
        return self
          .refine_interval(lo, hi, cs)
          .map_or(IntRange::Top, |(a, b)| IntRange::Bounded(a, b));
      } else if lo > i64::from(i32::MAX) && hi <= i64::from(u32::MAX) {
        let s_lo = i64::from(lo as u32 as i32);
        let s_hi = i64::from(hi as u32 as i32);
        return self
          .refine_interval(s_lo, s_hi, cs)
          .map_or(IntRange::Top, |(a, b)| IntRange::Bounded(a, b));
      } else if lo >= 0 && lo <= i64::from(i32::MAX) && hi > i64::from(i32::MAX) && hi <= i64::from(u32::MAX) {
        let pos = self.refine_interval(lo, i64::from(i32::MAX), cs);
        let neg = self.refine_interval(i64::from(i32::MIN), i64::from(hi as u32 as i32), cs);
        return match (pos, neg) {
          (None, None) => IntRange::Top,
          (Some((a, b)), None) | (None, Some((a, b))) => IntRange::Bounded(a, b),
          (Some((a0, a1)), Some((b0, b1))) => IntRange::Bounded(a0.min(b0), a1.max(b1)),
        };
      } else if lo >= i64::from(i32::MIN) && lo < 0 && hi > i64::from(i32::MAX) && hi <= i64::from(u32::MAX) {
        let main_s = self.refine_interval(lo, i64::from(i32::MAX), cs);
        let wrap_s = self.refine_interval(i64::from(i32::MIN), i64::from(hi as u32 as i32), cs);
        return match (main_s, wrap_s) {
          (None, None) => IntRange::Top,
          (Some((a, b)), None) | (None, Some((a, b))) => IntRange::Bounded(a, b),
          (Some((a0, a1)), Some((b0, b1))) => IntRange::Bounded(a0.min(b0), a1.max(b1)),
        };
      }
      return r;
    }
    let cu = i64::from(c as u32);
    if lo >= 0 && hi <= i64::from(u32::MAX) {
      self
        .refine_interval(lo, hi, cu)
        .map_or(IntRange::Top, |(a, b)| IntRange::Bounded(a, b))
    } else if lo >= i64::from(i32::MIN) && hi < 0 {
      let u_lo = i64::from(lo as i32 as u32);
      let u_hi = i64::from(hi as i32 as u32);
      self
        .refine_interval(u_lo, u_hi, cu)
        .map_or(IntRange::Top, |(a, b)| {
          IntRange::Bounded(i64::from(a as u32 as i32), i64::from(b as u32 as i32))
        })
    } else if lo >= i64::from(i32::MIN) && lo < 0 && hi >= 0 && hi <= i64::from(i32::MAX) {
      let pos = self.refine_interval(0, hi, cu);
      let neg = self.refine_interval(i64::from(lo as i32 as u32), i64::from(u32::MAX), cu);
      match (pos, neg) {
        (None, None) => IntRange::Top,
        (Some((a, b)), None) => IntRange::Bounded(a, b),
        (None, Some((u0, u1))) => IntRange::Bounded(i64::from(u0 as u32 as i32), i64::from(u1 as u32 as i32)),
        (Some((a0, a1)), Some((u0, u1))) => {
          if a0 > 0 {
            IntRange::Bounded(a0, u1)
          } else {
            IntRange::Bounded(i64::from(u0 as u32 as i32), a1)
          }
        }
      }
    } else if lo >= i64::from(i32::MIN) && lo < 0 && hi > i64::from(i32::MAX) && hi <= i64::from(u32::MAX) {
      let pos = self.refine_interval(0, hi, cu);
      let neg = self.refine_interval(i64::from(lo as i32 as u32), i64::from(u32::MAX), cu);
      match (pos, neg) {
        (None, None) => IntRange::Top,
        (Some((a, b)), None) | (None, Some((a, b))) => IntRange::Bounded(a, b),
        (Some((a0, a1)), Some((b0, b1))) => IntRange::Bounded(a0.min(b0), a1.max(b1)),
      }
    } else {
      r
    }
  }
}

fn eval_named_barrier_ranges(kernel: &KernelIr<'_>) -> Vec<Option<(i64, i64)>> {
  let n_inst = kernel.instructions.len();
  let num_regs = kernel.scoped_regs.num_regs;
  let nb = kernel.blocks.len();
  let mut out = vec![None; n_inst];
  if nb == 0 || num_regs == 0 {
    return out;
  }
  let exact_dims = kernel.directives.reqntid;
  let max_dims = kernel.directives.reqntid.or(kernel.directives.maxntid);
  let max_threads = kernel.directives.threads_per_cta();

  let lookup_scalar = |r: &str, sc: usize| {
    if has_vec_lane_suffix(r) { None } else { kernel.scoped_regs.lookup(r, sc) }
  };
  let eval_op = |op: &Operand<'_>, sc: usize, env: &[IntRange], is_signed: bool| -> IntRange {
    if let Some(c) = op.as_i64() {
      let v = if is_signed { i64::from(c as i32) } else { i64::from(c as u32) };
      return IntRange::Bounded(v, v);
    }
    if let Operand::Reg(r) = op {
      return match *r {
        "%laneid" => IntRange::Bounded(0, 31),
        "%tid.x" => max_dims.map_or(IntRange::Unknown, |[dx, _, _]| IntRange::Bounded(0, i64::from(dx.saturating_sub(1)))),
        "%tid.y" => max_dims.map_or(IntRange::Unknown, |[_, dy, _]| IntRange::Bounded(0, i64::from(dy.saturating_sub(1)))),
        "%tid.z" => max_dims.map_or(IntRange::Unknown, |[_, _, dz]| IntRange::Bounded(0, i64::from(dz.saturating_sub(1)))),
        "%ntid.x" => exact_dims.map_or_else(
          || max_dims.map_or(IntRange::Unknown, |[dx, _, _]| IntRange::Bounded(1, i64::from(dx.max(1)))),
          |[dx, _, _]| IntRange::Bounded(i64::from(dx.max(1)), i64::from(dx.max(1))),
        ),
        "%ntid.y" => exact_dims.map_or_else(
          || max_dims.map_or(IntRange::Unknown, |[_, dy, _]| IntRange::Bounded(1, i64::from(dy.max(1)))),
          |[_, dy, _]| IntRange::Bounded(i64::from(dy.max(1)), i64::from(dy.max(1))),
        ),
        "%ntid.z" => exact_dims.map_or_else(
          || max_dims.map_or(IntRange::Unknown, |[_, _, dz]| IntRange::Bounded(1, i64::from(dz.max(1)))),
          |[_, _, dz]| IntRange::Bounded(i64::from(dz.max(1)), i64::from(dz.max(1))),
        ),
        "%warpid" => max_threads.map_or(IntRange::Unknown, |t| IntRange::Bounded(0, i64::from(t.div_ceil(32).saturating_sub(1)))),
        "%nwarpid" => exact_dims.map_or_else(
          || max_threads.map_or(IntRange::Unknown, |t| IntRange::Bounded(1, i64::from(t.div_ceil(32).max(1)))),
          |[dx, dy, dz]| {
            let w = i64::from(dx.saturating_mul(dy).saturating_mul(dz).div_ceil(32).max(1));
            IntRange::Bounded(w, w)
          },
        ),
        _ => lookup_scalar(r, sc).map_or(IntRange::Unknown, |id| env[id]),
      };
    }
    IntRange::Unknown
  };

  #[derive(Clone, Copy, PartialEq, Eq, Hash)]
  struct IntGuard {
    pred_id: usize,
    reg_id: usize,
    cmp: CmpKind,
    imm: i64,
    is_unsigned: bool,
  }
  #[derive(Clone, PartialEq, Eq)]
  struct BarState {
    env: Vec<IntRange>,
    guards: std::collections::HashSet<IntGuard>,
  }
  let unknown_state = || BarState {
    env: vec![IntRange::Unknown; num_regs],
    guards: std::collections::HashSet::new(),
  };

  let sr = &kernel.scoped_regs;
  let step = |idx: usize, st: &mut BarState| {
    let raw_defs = sr.inst_defs(idx);
    if raw_defs.is_empty() {
      return;
    }
    let inst = &kernel.instructions[idx];
    let sc = kernel.inst_scopes[idx];
    let mut dst_ids: Vec<usize> = Vec::with_capacity(raw_defs.len());
    let mut has_vec_dst = false;
    for &packed in raw_defs {
      if (packed & 1) != 0 {
        has_vec_dst = true;
      }
      let id = (packed >> 1) as usize;
      if !dst_ids.contains(&id) {
        dst_ids.push(id);
      }
    }

    // Extract `setp.<cmp>.{u32,s32,b32} %p[|%q], %r, imm` predicate guards before invalidating dst regs.
    let mut new_guards: Vec<IntGuard> = Vec::new();
    if inst.opcode == "setp"
      && inst.predicate.is_none()
      && inst.operands.len() == 3
      && !inst.has_exact_mod("and")
      && !inst.has_exact_mod("or")
      && !inst.has_exact_mod("xor")
      && matches!(
        inst.dtype,
        Some(crate::ir::DataType::U32 | crate::ir::DataType::S32 | crate::ir::DataType::B32)
      )
    {
      let cmp_opt = if inst.has_exact_mod("eq") {
        Some(CmpKind::Eq)
      } else if inst.has_exact_mod("ne") {
        Some(CmpKind::Ne)
      } else if inst.has_exact_mod("lt") || inst.has_exact_mod("lo") {
        Some(CmpKind::Lt)
      } else if inst.has_exact_mod("le") || inst.has_exact_mod("ls") {
        Some(CmpKind::Le)
      } else if inst.has_exact_mod("gt") || inst.has_exact_mod("hi") {
        Some(CmpKind::Gt)
      } else if inst.has_exact_mod("ge") || inst.has_exact_mod("hs") {
        Some(CmpKind::Ge)
      } else {
        None
      };
      if let Some(cmp) = cmp_opt {
        let reg_imm = match (inst.operands.get(1), inst.operands.get(2)) {
          (Some(Operand::Reg(r)), Some(op2)) if op2.as_i64().is_some() => {
            lookup_scalar(r, sc).map(|rid| (rid, cmp, op2.as_i64().unwrap()))
          }
          (Some(op1), Some(Operand::Reg(r))) if op1.as_i64().is_some() => {
            lookup_scalar(r, sc).map(|rid| (rid, cmp.flip(), op1.as_i64().unwrap()))
          }
          _ => None,
        };
        if let Some((reg_id, cmp, imm)) = reg_imm {
          let is_unsigned = inst.dtype != Some(crate::ir::DataType::S32);
          match inst.operands.first() {
            Some(Operand::Reg(p)) => {
              if let Some(pid) = lookup_scalar(p, sc) {
                new_guards.push(IntGuard { pred_id: pid, reg_id, cmp, imm, is_unsigned });
              }
            }
            Some(Operand::RegPair(pair)) => {
              let (p, q) = &**pair;
              let p_opt = if *p == "_" { None } else { lookup_scalar(p, sc) };
              let q_opt = if *q == "_" { None } else { lookup_scalar(q, sc) };
              if !(p_opt.is_some() && p_opt == q_opt) {
                if let Some(pid) = p_opt {
                  new_guards.push(IntGuard { pred_id: pid, reg_id, cmp, imm, is_unsigned });
                }
                if let Some(qid) = q_opt {
                  new_guards.push(IntGuard {
                    pred_id: qid,
                    reg_id,
                    cmp: cmp.invert(),
                    imm,
                    is_unsigned,
                  });
                }
              }
            }
            _ => {}
          }
        }
      }
    }

    if dst_ids.len() > 1 || has_vec_dst {
      for did in dst_ids {
        st.env[did] = IntRange::Unknown;
        st.guards.retain(|g| g.pred_id != did && g.reg_id != did);
      }
      for g in new_guards {
        st.guards.insert(g);
      }
      return;
    }

    let did = dst_ids[0];
    let is_signed = inst.dtype == Some(crate::ir::DataType::S32);
    let is_int32 = matches!(inst.dtype, Some(crate::ir::DataType::U32 | crate::ir::DataType::S32));
    let is_bit_or_int32 = matches!(
      inst.dtype,
      Some(crate::ir::DataType::U32 | crate::ir::DataType::S32 | crate::ir::DataType::B32)
    );
    let val = if inst.operands.len() >= 2 && is_bit_or_int32 {
      let a = eval_op(&inst.operands[1], sc, &st.env, is_signed);
      let b = inst
        .operands
        .get(2)
        .map_or(IntRange::Unknown, |o| eval_op(o, sc, &st.env, is_signed));
      let c = inst
        .operands
        .get(3)
        .map_or(IntRange::Unknown, |o| eval_op(o, sc, &st.env, is_signed));
      match inst.opcode {
        "mov" => match a {
          IntRange::Bounded(a0, a1) => checked_i32_range(i128::from(a0), i128::from(a1), is_signed),
          other => other,
        },
        "add" if is_int32 => match (a, b) {
          (IntRange::Bounded(a0, a1), IntRange::Bounded(b0, b1)) => {
            checked_i32_range(i128::from(a0) + i128::from(b0), i128::from(a1) + i128::from(b1), is_signed)
          }
          _ => IntRange::Unknown,
        },
        "sub" if is_int32 => match (a, b) {
          (IntRange::Bounded(a0, a1), IntRange::Bounded(b0, b1)) => {
            checked_i32_range(i128::from(a0) - i128::from(b1), i128::from(a1) - i128::from(b0), is_signed)
          }
          _ => IntRange::Unknown,
        },
        "shr" if inst.dtype == Some(crate::ir::DataType::U32) || inst.dtype == Some(crate::ir::DataType::B32) => {
          match (a, b) {
            (IntRange::Bounded(a0, a1), IntRange::Bounded(k0, k1)) if a0 >= 0 && k0 == k1 && (0..32).contains(&k0) => {
              IntRange::Bounded(a0 >> k0, a1 >> k0)
            }
            _ => IntRange::Unknown,
          }
        }
        "shl" => match (a, b) {
          (IntRange::Bounded(a0, a1), IntRange::Bounded(k0, k1)) if a0 >= 0 && k0 == k1 && (0..=16).contains(&k0) => {
            let mul = 1i128 << k0;
            checked_i32_range(i128::from(a0) * mul, i128::from(a1) * mul, is_signed)
          }
          _ => IntRange::Unknown,
        },
        "and" => match (a, b) {
          (IntRange::Bounded(a0, a1), IntRange::Bounded(m0, m1)) if m0 == m1 => {
            let m = i64::from(m0 as u32);
            if a0 == a1 {
              let v = i64::from(a0 as u32) & m;
              IntRange::Bounded(v, v)
            } else if a0 >= 0 && a1 <= m && m.checked_add(1).is_some_and(|v| (m & v) == 0) {
              IntRange::Bounded(a0, a1)
            } else if a0 >= 0 {
              IntRange::Bounded(0, a1.min(m))
            } else {
              IntRange::Bounded(0, m)
            }
          }
          (IntRange::Unknown, IntRange::Bounded(m0, m1)) if m0 == m1 => IntRange::Bounded(0, i64::from(m0 as u32)),
          _ => IntRange::Unknown,
        },
        "or" => match (a, b) {
          (IntRange::Bounded(a0, a1), IntRange::Bounded(b0, b1)) if a0 >= 0 && b0 >= 0 => {
            let hi = a1.saturating_add(b1).min(bit_cover_i64(a0, a1) | bit_cover_i64(b0, b1));
            IntRange::Bounded(a0.max(b0), hi)
          }
          _ => IntRange::Unknown,
        },
        "rem" if inst.dtype == Some(crate::ir::DataType::U32) => match (a, b) {
          (IntRange::Bounded(a0, a1), IntRange::Bounded(d0, d1)) if d0 == d1 => {
            let d = i64::from(d0 as u32);
            if d == 0 {
              IntRange::Unknown
            } else if a0 == a1 {
              let v = i64::from(a0 as u32) % d;
              IntRange::Bounded(v, v)
            } else if a0 >= 0 && a1 < d {
              IntRange::Bounded(a0, a1)
            } else if a0 >= 0 {
              IntRange::Bounded(0, a1.min(d - 1))
            } else {
              IntRange::Bounded(0, d - 1)
            }
          }
          (IntRange::Unknown, IntRange::Bounded(d0, d1)) if d0 == d1 => {
            let d = i64::from(d0 as u32);
            if d == 0 { IntRange::Unknown } else { IntRange::Bounded(0, d - 1) }
          }
          _ => IntRange::Unknown,
        },
        "mul" if is_int32 && inst.has_exact_mod("lo") => match (a, b) {
          (IntRange::Bounded(a0, a1), IntRange::Bounded(b0, b1)) if a0 >= 0 && b0 >= 0 => {
            checked_i32_range(i128::from(a0) * i128::from(b0), i128::from(a1) * i128::from(b1), is_signed)
          }
          _ => IntRange::Unknown,
        },
        "mad" if is_int32 && inst.has_exact_mod("lo") => match (a, b, c) {
          (IntRange::Bounded(a0, a1), IntRange::Bounded(b0, b1), IntRange::Bounded(c0, c1))
            if a0 >= 0 && b0 >= 0 =>
          {
            checked_i32_range(
              i128::from(a0) * i128::from(b0) + i128::from(c0),
              i128::from(a1) * i128::from(b1) + i128::from(c1),
              is_signed,
            )
          }
          _ => IntRange::Unknown,
        },
        "selp" => {
          let mut a_ref = a;
          let mut b_ref = b;
          let pred_info = match inst.operands.get(3) {
            Some(Operand::Reg(p)) => Some((*p, false)),
            Some(Operand::NegReg(p)) => Some((*p, true)),
            _ => None,
          };
          if let Some((pred_name, pred_neg)) = pred_info {
            if let Some(pid) = lookup_scalar(pred_name, sc) {
              let a_id = match inst.operands.get(1) {
                Some(Operand::Reg(r)) => lookup_scalar(r, sc),
                _ => None,
              };
              let b_id = match inst.operands.get(2) {
                Some(Operand::Reg(r)) => lookup_scalar(r, sc),
                _ => None,
              };
              for &g in &st.guards {
                if g.pred_id != pid {
                  continue;
                }
                let cmp_a = if pred_neg { g.cmp.invert() } else { g.cmp };
                if a_id == Some(g.reg_id) {
                  a_ref = cmp_a.refine(a_ref, g.imm, g.is_unsigned);
                }
                if b_id == Some(g.reg_id) {
                  b_ref = cmp_a.invert().refine(b_ref, g.imm, g.is_unsigned);
                }
              }
            }
          }
          match a_ref.join(b_ref) {
            IntRange::Top => IntRange::Unknown,
            other => other,
          }
        }
        _ => IntRange::Unknown,
      }
    } else {
      IntRange::Unknown
    };
    if inst.predicate.is_some() {
      st.env[did] = st.env[did].join(val);
    } else {
      st.env[did] = val;
    }
    st.guards.retain(|g| g.pred_id != did && g.reg_id != did);
    for g in new_guards {
      st.guards.insert(g);
    }
  };

  let mut reachable = vec![false; nb];
  for &bid in &kernel.rpo {
    reachable[bid] = true;
  }

  let edge_refined = |p: usize, bid: usize, p_out: &BarState| -> BarState {
    let mut st = p_out.clone();
    let pblk = &kernel.blocks[p];
    if !pblk.inst_range.is_empty() {
      let last_idx = pblk.inst_range.end - 1;
      let last = &kernel.instructions[last_idx];
      if let Some(pred) = &last.predicate {
        if let Some(pid) = lookup_scalar(pred.reg, kernel.inst_scopes[last_idx]) {
          let pred_holds_opt = if pblk.succs.len() == 2 && pblk.succs[0] != pblk.succs[1] && last.opcode == "bra" {
            Some(if bid == pblk.succs[0] { !pred.negated } else { pred.negated })
          } else if pblk.succs.len() == 1
            && pblk.succs[0] == bid
            && matches!(last.opcode, "ret" | "exit" | "trap")
          {
            Some(pred.negated)
          } else {
            None
          };
          if let Some(pred_holds_on_edge) = pred_holds_opt {
            for &g in &p_out.guards {
              if g.pred_id != pid {
                continue;
              }
              let edge_cmp = if pred_holds_on_edge { g.cmp } else { g.cmp.invert() };
              st.env[g.reg_id] = edge_cmp.refine(st.env[g.reg_id], g.imm, g.is_unsigned);
            }
          }
        }
      }
    }
    st
  };

  let join_preds = |bid: usize, blk_out: &[Option<BarState>]| -> BarState {
    if bid == 0 || kernel.blocks[bid].preds.is_empty() {
      return unknown_state();
    }
    let mut acc: Option<BarState> = None;
    for &p in &kernel.blocks[bid].preds {
      if !reachable[p] {
        continue;
      }
      let Some(p_out) = &blk_out[p] else {
        continue;
      };
      let incoming = edge_refined(p, bid, p_out);
      match &mut acc {
        None => acc = Some(incoming),
        Some(cur) => {
          for (a, b) in cur.env.iter_mut().zip(incoming.env.iter()) {
            *a = a.join(*b);
          }
          cur.guards.retain(|g| incoming.guards.contains(g));
        }
      }
    }
    let mut st = acc.unwrap_or_else(unknown_state);
    for v in &mut st.env {
      if *v == IntRange::Top {
        *v = IntRange::Unknown;
      }
    }
    st
  };

  let mut blk_out: Vec<Option<BarState>> = vec![None; nb];
  let mut widened_out = vec![vec![false; num_regs]; nb];
  let mut iter = 0usize;
  loop {
    let mut changed = false;
    for &bid in &kernel.rpo {
      let mut st = join_preds(bid, &blk_out);
      for idx in kernel.blocks[bid].inst_range.clone() {
        step(idx, &mut st);
      }
      for (dst, &w) in st.env.iter_mut().zip(widened_out[bid].iter()) {
        if w {
          *dst = IntRange::Unknown;
        }
      }
      if iter >= 4 {
        if let Some(prev) = &blk_out[bid] {
          for ((dst, &p_val), w) in st.env.iter_mut().zip(prev.env.iter()).zip(widened_out[bid].iter_mut()) {
            if *dst != p_val {
              *w = true;
              *dst = IntRange::Unknown;
            }
          }
          st.guards.retain(|g| prev.guards.contains(g));
        }
      }
      if blk_out[bid].as_ref() != Some(&st) {
        blk_out[bid] = Some(st);
        changed = true;
      }
    }
    if !changed {
      break;
    }
    iter += 1;
  }

  for &bid in &kernel.rpo {
    let mut st = join_preds(bid, &blk_out);
    for idx in kernel.blocks[bid].inst_range.clone() {
      let inst = &kernel.instructions[idx];
      let sc = kernel.inst_scopes[idx];
      if matches!(inst.opcode, "bar" | "barrier")
        && !inst.has_exact_mod("warp")
        && !inst.has_exact_mod("cluster")
        && (inst.has_mod("sync") || inst.has_mod("arrive"))
      {
        if let Some(op @ Operand::Reg(rname)) = inst.operands.first() {
          let mut rv = eval_op(op, sc, &st.env, false);
          if let Some(pred) = &inst.predicate {
            if let (Some(op_id), Some(pid)) = (lookup_scalar(rname, sc), lookup_scalar(pred.reg, sc)) {
              for &g in &st.guards {
                if g.pred_id == pid && g.reg_id == op_id {
                  let eff_cmp = if pred.negated { g.cmp.invert() } else { g.cmp };
                  rv = eff_cmp.refine(rv, g.imm, g.is_unsigned);
                }
              }
            }
          }
          if let IntRange::Bounded(lo, hi) = rv {
            out[idx] = Some((lo, hi));
          }
        }
      }
      step(idx, &mut st);
    }
  }
  out
}

impl Rule for NamedBarrierInvalidRule {
  fn id(&self) -> &str {
    "named-barrier-invalid"
  }
  fn summary(&self) -> &str {
    "Rejects invalid named bar.sync/bar.arrive barrier IDs (static or dynamic > 15, or partial-CTA aliasing barrier 0) or invalid thread counts"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    let is_cta_named_bar = |inst: &Instruction<'_>| {
      matches!(inst.opcode, "bar" | "barrier")
        && !inst.has_exact_mod("warp")
        && !inst.has_exact_mod("cluster")
        && (inst.has_mod("sync") || inst.has_mod("arrive"))
    };
    let cta_threads = kernel.directives.threads_per_cta().map(i64::from);
    let mut bar_indices: Vec<usize> = Vec::new();
    let mut has_dyn_bar = false;
    let mut has_full_bar0 = false;
    for (idx, inst) in kernel.instructions.iter().enumerate() {
      if !is_cta_named_bar(inst) {
        continue;
      }
      bar_indices.push(idx);
      if matches!(inst.operands.first(), Some(Operand::Reg(_))) {
        has_dyn_bar = true;
      } else if inst.operands.first().and_then(Operand::as_i64) == Some(0)
        && (inst.operands.len() <= 1 || inst.operands.get(1).and_then(Operand::as_i64) == cta_threads)
      {
        has_full_bar0 = true;
      }
    }
    if bar_indices.is_empty() {
      return Vec::new();
    }
    let dyn_ranges = if has_dyn_bar { eval_named_barrier_ranges(kernel) } else { Vec::new() };

    for idx in bar_indices {
      let inst = &kernel.instructions[idx];
      if let Some(id) = inst.operands.first().and_then(Operand::as_i64) {
        if !(0..=15).contains(&id) {
          return vec![Finding::at_inst(
            self.id(),
            Severity::Reject,
            kernel,
            inst,
            1,
            format!(
              "Named barrier ID {} is out of the PTX ISA 0..=15 range (only 16 CTA barriers exist per SM CTA).",
              id
            ),
            "Use a valid named barrier ID in 0..=15.",
          )];
        }
      } else if let Some(Some((lo, hi))) = dyn_ranges.get(idx) {
        if *lo < 0 || *hi >= 16 {
          return vec![Finding::at_inst(
            self.id(),
            Severity::Reject,
            kernel,
            inst,
            1,
            format!(
              "Dynamic named barrier ID range [{}..={}] can exceed the PTX ISA 0..=15 barrier limit.",
              lo, hi
            ),
            "Bound the dynamic barrier ID register strictly within 1..=15 (e.g. warpgroup_id + 1).",
          )];
        }
        let is_partial = matches!(
          (inst.operands.get(1).and_then(Operand::as_i64), cta_threads),
          (Some(cnt), Some(cta)) if cnt > 0 && cnt < cta
        );
        if is_partial && has_full_bar0 && *lo <= 0 && *hi >= 0 {
          return vec![Finding::at_inst(
            self.id(),
            Severity::Reject,
            kernel,
            inst,
            1,
            format!(
              "Partial-CTA dynamic barrier ID range [{}..={}] includes barrier 0, which aliases full-CTA `bar.sync 0` used in the same kernel and risks deadlock.",
              lo, hi
            ),
            "Offset dynamic warpgroup barrier IDs by +1 (`add.u32 %r_bar, %r_wg, 1;`) so partial barriers stay in 1..=15 and never collide with `bar.sync 0`.",
          )];
        }
      }
      if let Some(cnt) = inst.operands.get(1).and_then(Operand::as_i64) {
        if cnt <= 0 || cnt % 32 != 0 {
          return vec![Finding::at_inst(
            self.id(),
            Severity::Reject,
            kernel,
            inst,
            1,
            format!(
              "Named barrier thread count {} must be a positive multiple of 32 (warp size); invalid counts trigger illegal instruction or deadlock.",
              cnt
            ),
            "Pass a warp-aligned thread count (e.g. 32, 64, 128, 256) matching the participating warps.",
          )];
        }
        if let Some(cta) = cta_threads {
          if cnt > cta {
            return vec![Finding::at_inst(
              self.id(),
              Severity::Reject,
              kernel,
              inst,
              1,
              format!(
                "Named barrier waits for {} threads, exceeding declared CTA size ({} threads) and causing guaranteed GPU deadlock.",
                cnt, cta
              ),
              format!("Reduce the barrier arrival count to <= {} (or increase .reqntid/.maxntid).", cta),
            )];
          }
        }
      }
    }
    Vec::new()
  }
}

/// Detects loop-live-in memory address registers clobbered inside a loop by unrelated non-pointer arithmetic.
pub struct LoopPtrRegClobberRule;

impl Rule for LoopPtrRegClobberRule {
  fn id(&self) -> &str {
    "loop-ptr-reg-clobber"
  }
  fn summary(&self) -> &str {
    "Rejects overwriting a loop-live-in memory pointer register with unrelated bit/FP arithmetic that reaches the loop backedge"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    if kernel.loops.is_empty() || kernel.scoped_regs.num_regs == 0 {
      return Vec::new();
    }
    let lookup = |r: &str, sc: usize| -> Option<usize> { kernel.scoped_regs.lookup(r, sc) };

    // Only registers actually used as `Operand::Mem { base: Some(b) }` inside at least one loop
    // can ever trigger this rule; compacting to `0..num_ptrs` shrinks bitsets to 1-2 `u64` words.
    let num_regs = kernel.scoped_regs.num_regs;
    let mut ptr_to_compact = vec![u32::MAX; num_regs];
    let mut num_ptrs = 0usize;
    for (idx, inst) in kernel.instructions.iter().enumerate() {
      if inst.loop_depth == 0
        || !matches!(inst.opcode, "ld" | "st" | "ldmatrix" | "stmatrix" | "cp" | "atom" | "red")
      {
        continue;
      }
      let sc = kernel.inst_scopes[idx];
      for op in &inst.operands {
        if let Operand::Mem(m) = op {
          if let Some(b) = m.base {
            if let Some(id) = lookup(b, sc) {
              if ptr_to_compact[id] == u32::MAX {
                ptr_to_compact[id] = num_ptrs as u32;
                num_ptrs += 1;
              }
            }
          }
        }
      }
    }
    if num_ptrs == 0 {
      return Vec::new();
    }
    let words = num_ptrs.div_ceil(64);
    let nb = kernel.blocks.len();

    let mut entry_ptr_bits = vec![0u64; words];
    for &r in &kernel.entry_defined_regs {
      if let Some(id) = lookup(r, 0) {
        let pid = ptr_to_compact[id];
        if pid != u32::MAX {
          let pid = pid as usize;
          entry_ptr_bits[pid / 64] |= 1u64 << (pid % 64);
        }
      }
    }

    let is_uncond_non_ptr_op = |inst: &Instruction<'_>| -> bool {
      matches!(
        inst.opcode,
        "ldmatrix" | "shfl" | "prmt" | "rcp" | "sin" | "cos" | "ex2" | "sqrt" | "abs" | "neg" | "fma"
      ) || (matches!(inst.opcode, "add" | "sub" | "mul" | "mad" | "min" | "max")
        && inst.dtype.is_some_and(crate::ir::DataType::is_float))
    };
    let is_int_clobber_op = |inst: &Instruction<'_>| -> bool {
      if matches!(inst.opcode, "lop3" | "cvt" | "mul" | "shr") {
        return true;
      }
      if inst.opcode == "and" {
        // Exempt power-of-2 ring-buffer wrap masks (`and %ptr, %tmp, 2^k - 1`).
        let is_ring_mask = inst
          .operands
          .get(2)
          .and_then(Operand::as_i64)
          .is_some_and(|c| c > 0 && c.checked_add(1).is_some_and(|c1| (c & c1) == 0));
        return !is_ring_mask;
      }
      false
    };

    // One linear pass over all blocks: compute per-block def/kill/use-before-kill bitsets AND
    // precompute per-block candidate clobbers so nested loops never re-scan instructions.
    let mut blk_def = vec![0u64; nb * words];
    let mut blk_kill = vec![0u64; nb * words];
    let mut blk_use_before_kill = vec![0u64; nb * words];
    let mut blk_cand_offs = Vec::with_capacity(nb + 1);
    let mut blk_cand_data: Vec<(u32, u32, usize, &str)> = Vec::new();
    blk_cand_offs.push(0u32);
    for (bid, b) in kernel.blocks.iter().enumerate() {
      let row = bid * words;
      let in_any_loop = b.loop_depth > 0;
      for idx in b.inst_range.clone() {
        let inst = &kernel.instructions[idx];
        let sc = kernel.inst_scopes[idx];
        if matches!(inst.opcode, "ld" | "st" | "ldmatrix" | "stmatrix" | "cp" | "atom" | "red") {
          for op in &inst.operands {
            if let Operand::Mem(m) = op {
              if let Some(breg) = m.base {
                if let Some(id) = lookup(breg, sc) {
                  let pid = ptr_to_compact[id];
                  if pid != u32::MAX {
                    let pid = pid as usize;
                    let (w, bit) = (pid / 64, 1u64 << (pid % 64));
                    if (blk_kill[row + w] & bit) == 0 {
                      blk_use_before_kill[row + w] |= bit;
                    }
                  }
                }
              }
            }
          }
        }
        let unpred = inst.predicate.is_none();
        let uncond_non_ptr = in_any_loop && is_uncond_non_ptr_op(inst);
        let int_clobber = in_any_loop && !uncond_non_ptr && is_int_clobber_op(inst);
        let sr = &kernel.scoped_regs;
        for &packed in sr.inst_defs(idx) {
          let did = (packed >> 1) as usize;
          let pid_u32 = ptr_to_compact[did];
          if pid_u32 != u32::MAX {
            let pid = pid_u32 as usize;
            let (w, bit) = (pid / 64, 1u64 << (pid % 64));
            blk_def[row + w] |= bit;
            if unpred {
              blk_kill[row + w] |= bit;
            }
            if uncond_non_ptr {
              blk_cand_data.push((pid_u32, did as u32, idx, sr.id_names[did].1));
            } else if int_clobber {
              let did32 = did as u32;
              let self_ref = sr.inst_pred_id[idx] == did32 || sr.inst_uses(idx).contains(&did32);
              if !self_ref {
                blk_cand_data.push((pid_u32, did as u32, idx, sr.id_names[did].1));
              }
            }
          }
        }
      }
      blk_cand_offs.push(blk_cand_data.len() as u32);
    }

    let mut pre_def = vec![0u64; words];
    let mut blk_to_local = vec![usize::MAX; nb];
    let mut loop_blks: Vec<usize> = Vec::new();
    let mut reach_use: Vec<u64> = Vec::new();
    let mut reach_latch_in: Vec<u64> = Vec::new();
    let mut reach_latch_out: Vec<u64> = Vec::new();
    let mut tmp = vec![0u64; words];
    let mut pre_seen_gen = vec![0u32; nb];
    let mut cur_gen = 0u32;
    let mut pre_stack: Vec<usize> = Vec::new();
    let mut cand_clobbers: Vec<(usize, usize, usize, &str)> = Vec::new();
    let tail_mask = if num_ptrs.is_multiple_of(64) { !0u64 } else { (1u64 << (num_ptrs % 64)) - 1 };

    for lp in &kernel.loops {
      if lp.is_mbarrier_spin {
        continue;
      }
      loop_blks.clear();
      for &bid in &lp.body {
        blk_to_local[bid] = loop_blks.len();
        loop_blks.push(bid);
      }
      let nl = loop_blks.len();

      let found_clobber: Option<(usize, &str)> = 'check_loop: {
        if !loop_blks.iter().any(|&bid| blk_cand_offs[bid] < blk_cand_offs[bid + 1]) {
          break 'check_loop None;
        }

        // Walk blocks outside `lp.body` that reach `lp.header` using reusable generation stamp.
        pre_def.copy_from_slice(&entry_ptr_bits);
        cur_gen += 1;
        pre_stack.clear();
        for &p in &kernel.blocks[lp.header].preds {
          if blk_to_local[p] == usize::MAX && pre_seen_gen[p] != cur_gen {
            pre_seen_gen[p] = cur_gen;
            pre_stack.push(p);
          }
        }
        while let Some(u) = pre_stack.pop() {
          let row = u * words;
          for w in 0..words {
            pre_def[w] |= blk_def[row + w];
          }
          for &p in &kernel.blocks[u].preds {
            if blk_to_local[p] == usize::MAX && pre_seen_gen[p] != cur_gen {
              pre_seen_gen[p] = cur_gen;
              pre_stack.push(p);
            }
          }
        }

        cand_clobbers.clear();
        for &bid in &loop_blks {
          let cs = blk_cand_offs[bid] as usize;
          let ce = blk_cand_offs[bid + 1] as usize;
          for &(pid_u32, did_u32, idx, d) in &blk_cand_data[cs..ce] {
            let pid = pid_u32 as usize;
            if (pre_def[pid / 64] & (1u64 << (pid % 64))) != 0 {
              cand_clobbers.push((pid, did_u32 as usize, idx, d));
            }
          }
        }
        if cand_clobbers.is_empty() {
          break 'check_loop None;
        }

        // Backward bitset pass 1: pointer regs reaching a `Mem.base` use from `b` entry unkilled.
        reach_use.clear();
        reach_use.resize(nl * words, 0);
        for (li, &bid) in loop_blks.iter().enumerate() {
          let brow = bid * words;
          reach_use[li * words..(li + 1) * words].copy_from_slice(&blk_use_before_kill[brow..brow + words]);
        }
        let mut changed = true;
        let mut iters = 0usize;
        while changed && iters < nl.saturating_mul(2).max(16) {
          changed = false;
          iters += 1;
          for (li, &bid) in loop_blks.iter().enumerate().rev() {
            tmp.fill(0);
            for &s in &kernel.blocks[bid].succs {
              let sl = blk_to_local[s];
              if s != lp.header && sl != usize::MAX {
                let srow = sl * words;
                for w in 0..words {
                  tmp[w] |= reach_use[srow + w];
                }
              }
            }
            let brow = bid * words;
            let lrow = li * words;
            for w in 0..words {
              let v = blk_use_before_kill[brow + w] | (tmp[w] & !blk_kill[brow + w]);
              if v != reach_use[lrow + w] {
                reach_use[lrow + w] = v;
                changed = true;
              }
            }
          }
        }
        let hdr_row = blk_to_local[lp.header] * words;
        if !cand_clobbers
          .iter()
          .any(|&(pid, _, _, _)| (reach_use[hdr_row + pid / 64] & (1u64 << (pid % 64))) != 0)
        {
          break 'check_loop None;
        }

        // Backward bitset pass 2: pointer regs reaching `lp.header` backedge unkilled from end/entry of `b`.
        reach_latch_in.clear();
        reach_latch_in.resize(nl * words, 0);
        reach_latch_out.clear();
        reach_latch_out.resize(nl * words, 0);
        let mut changed2 = true;
        let mut iters2 = 0usize;
        while changed2 && iters2 < nl.saturating_mul(2).max(16) {
          changed2 = false;
          iters2 += 1;
          for (li, &bid) in loop_blks.iter().enumerate().rev() {
            tmp.fill(0);
            for &s in &kernel.blocks[bid].succs {
              if s == lp.header {
                tmp.fill(!0u64);
                tmp[words - 1] = tail_mask;
                break;
              }
              let sl = blk_to_local[s];
              if sl != usize::MAX {
                let srow = sl * words;
                for w in 0..words {
                  tmp[w] |= reach_latch_in[srow + w];
                }
              }
            }
            let brow = bid * words;
            let lrow = li * words;
            for w in 0..words {
              let out_v = tmp[w];
              let in_v = out_v & !blk_kill[brow + w];
              if out_v != reach_latch_out[lrow + w] || in_v != reach_latch_in[lrow + w] {
                reach_latch_out[lrow + w] = out_v;
                reach_latch_in[lrow + w] = in_v;
                changed2 = true;
              }
            }
          }
        }

        for &(pid, reg_id, clobber_idx, reg_name) in &cand_clobbers {
          let (w, bit) = (pid / 64, 1u64 << (pid % 64));
          if (reach_use[hdr_row + w] & bit) == 0 {
            continue;
          }
          let cb = kernel.instructions[clobber_idx].block_id;
          let cb_row = blk_to_local[cb] * words;
          if (reach_latch_out[cb_row + w] & bit) == 0 {
            continue;
          }
          let killed_in_tail = ((clobber_idx + 1)..kernel.blocks[cb].inst_range.end).any(|idx| {
            let i = &kernel.instructions[idx];
            if i.predicate.is_some() {
              return false;
            }
            let sc = kernel.inst_scopes[idx];
            let mut hit = false;
            i.for_each_dst_reg(|d| {
              if lookup(d, sc) == Some(reg_id) {
                hit = true;
              }
            });
            hit
          });
          if !killed_in_tail {
            break 'check_loop Some((clobber_idx, reg_name));
          }
        }
        None
      };

      for &bid in &loop_blks {
        blk_to_local[bid] = usize::MAX;
      }

      if let Some((clobber_idx, reg_name)) = found_clobber {
        let inst = &kernel.instructions[clobber_idx];
        return vec![Finding::at_inst(
          self.id(),
          Severity::Reject,
          kernel,
          inst,
          1,
          format!(
            "Register '{}' is live-in to the loop as a memory pointer but is overwritten by unrelated '{}' and reaches the loop backedge un-restored (next iteration will dereference a corrupted address).",
            reg_name, inst.raw_opcode
          ),
          format!("Use a separate scratch register instead of clobbering loop pointer '{}'.", reg_name),
        )];
      }
    }
    Vec::new()
  }
}

/// Checks Blackwell 256-bit global vector loads/stores (`.v8.b32`/`.v4.b64`/`.v2.b128`):
/// rejects `< sm_100` targets, PTX `< 8.8`, and provably `< 32`-byte aligned addresses/offsets/strides.
pub struct Gmem256LegalityRule;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum AlignTag {
  /// Congruence-only (`x ≡ rem (mod mod_p)`), no CTA-uniformity or stride guarantee.
  Plain,
  /// Provably CTA-uniform (independent of thread/lane).
  Uniform,
  /// Provably varies across threads/lanes with step `s < 32` (`s` in `{1,2,4,8,16}`).
  LaneStep(u8),
  /// Provably steps across iterations of loop `hdr` with step `s < 32` (`s` in `{1,2,4,8,16}`).
  LoopStep(u8, u32),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum AlignVal {
  Bottom,
  /// `x ≡ rem (mod mod_p)` (`mod_p` in `{1,2,4,8,16,32}`, `rem < mod_p`), plus optional tag and
  /// `has_ptr` (true iff alignment relies on the speculative 32B assumption on a `.param .u64`/`.b64`).
  Val { mod_p: u8, rem: u8, tag: AlignTag, has_ptr: bool },
}

impl AlignVal {
  const TOP: Self = Self::Val { mod_p: 1, rem: 0, tag: AlignTag::Plain, has_ptr: false };

  #[inline]
  const fn const_rem(rem: u8) -> Self {
    Self::Val { mod_p: 32, rem: rem & 31, tag: AlignTag::Uniform, has_ptr: false }
  }

  #[inline]
  const fn uniform_any() -> Self {
    Self::Val { mod_p: 1, rem: 0, tag: AlignTag::Uniform, has_ptr: false }
  }

  #[inline]
  const fn ptr_aligned() -> Self {
    Self::Val { mod_p: 32, rem: 0, tag: AlignTag::Uniform, has_ptr: true }
  }

  #[inline]
  const fn lane_unit() -> Self {
    Self::Val { mod_p: 1, rem: 0, tag: AlignTag::LaneStep(1), has_ptr: false }
  }

  #[inline]
  const fn strip_ptr(self) -> Self {
    match self {
      Self::Val { tag: AlignTag::Uniform, has_ptr: true, .. } => Self::uniform_any(),
      Self::Val { has_ptr: true, .. } => Self::TOP,
      v => v,
    }
  }

  #[inline]
  fn join_coset(s1: u8, r1: u8, s2: u8, r2: u8) -> (u8, u8) {
    let s = 1u8 << ((s1 | s2 | r1.abs_diff(r2)).trailing_zeros().min(5));
    (s, r1 & (s - 1))
  }

  fn join(self, other: Self, backedge_hdr: Option<u32>, reg_mod32_invariant: bool) -> Self {
    use AlignTag::*;
    match (self, other) {
      (Self::Bottom, x) | (x, Self::Bottom) => x,
      (
        Self::Val { mod_p: p1, rem: r1, tag: t1, has_ptr: h1 },
        Self::Val { mod_p: p2, rem: r2, tag: t2, has_ptr: h2 },
      ) => {
        let (mod_p, rem) = Self::join_coset(p1, r1, p2, r2);
        let tag = if let Some(hdr) = backedge_hdr {
          match (t1, t2) {
            _ if p1 == 32 && p2 == 32 && r1 != r2 => LoopStep(mod_p, hdr),
            (_, LoopStep(s, h)) if p1 == 32 && h == hdr => LoopStep(s.min(mod_p), hdr),
            (LoopStep(s, h), _) if p2 == 32 && h == hdr => LoopStep(s.min(mod_p), hdr),
            (LoopStep(s1, h1), LoopStep(s2, h2)) if h1 == h2 && (h1 == hdr || reg_mod32_invariant) => {
              LoopStep(s1.min(s2), h1)
            }
            (LaneStep(s1), LaneStep(s2)) if reg_mod32_invariant => LaneStep(s1.min(s2)),
            (Uniform, Uniform) if reg_mod32_invariant || (p1 == 32 && p2 == 32 && r1 == r2 && !h1 && !h2) => Uniform,
            _ => Plain,
          }
        } else {
          // Non-backedge merges (selp, predicated defs, forward CFG diamonds) may depend on lane/iter
          // predicates, so only preserve sound congruence `(mod_p, rem)` with `Plain` tag.
          Plain
        };
        Self::Val { mod_p, rem, tag, has_ptr: h1 || h2 }
      }
    }
  }

  fn neg(self) -> Self {
    match self.strip_ptr() {
      Self::Bottom => Self::Bottom,
      Self::Val { mod_p, rem, tag, has_ptr } => {
        Self::Val { mod_p, rem: (mod_p - rem) & (mod_p - 1), tag, has_ptr }
      }
    }
  }

  fn add(self, other: Self) -> Self {
    use AlignTag::*;
    let (
      Self::Val { mod_p: p1, rem: r1, tag: t1, has_ptr: h1 },
      Self::Val { mod_p: p2, rem: r2, tag: t2, has_ptr: h2 },
    ) = (self, other)
    else {
      return Self::TOP;
    };
    if h1 && h2 {
      return Self::Val {
        mod_p: 1,
        rem: 0,
        tag: if t1 == Uniform && t2 == Uniform { Uniform } else { Plain },
        has_ptr: false,
      };
    }
    let mod_p = p1.min(p2);
    let rem = (r1 + r2) & (mod_p - 1);
    let tag = match (t1, t2) {
      (Uniform, Uniform) => Uniform,
      (LaneStep(s), Uniform) | (Uniform, LaneStep(s)) => LaneStep(s),
      (LaneStep(s), Plain) if p2 == 32 && !h2 => LaneStep(s),
      (Plain, LaneStep(s)) if p1 == 32 && !h1 => LaneStep(s),
      (LoopStep(s, h), Uniform) if p2 == 32 => LoopStep(s, h),
      (Uniform, LoopStep(s, h)) if p1 == 32 => LoopStep(s, h),
      (LoopStep(s, h), Plain) if p2 == 32 && !h2 => LoopStep(s, h),
      (Plain, LoopStep(s, h)) if p1 == 32 && !h1 => LoopStep(s, h),
      _ => Plain,
    };
    Self::Val { mod_p, rem, tag, has_ptr: h1 || h2 }
  }

  fn sub(self, other: Self) -> Self {
    self.add(other.neg())
  }

  fn mul(self, other: Self) -> Self {
    use AlignTag::*;
    let (
      Self::Val { mod_p: p1, rem: r1, tag: t1, .. },
      Self::Val { mod_p: p2, rem: r2, tag: t2, .. },
    ) = (self.strip_ptr(), other.strip_ptr())
    else {
      return Self::TOP;
    };
    let g = (u16::from(p1) * u16::from(p2))
      | (u16::from(p1) * u16::from(r2))
      | (u16::from(p2) * u16::from(r1));
    let mod_p = 1u8 << g.trailing_zeros().min(5);
    let rem = ((u16::from(r1) * u16::from(r2)) as u8) & (mod_p - 1);
    let tag = match (t1, t2) {
      (Uniform, Uniform) => Uniform,
      (LaneStep(s), _) if p2 == 32 => {
        let prod = u16::from(s) * u16::from(r2);
        if prod % 32 == 0 { Plain } else { LaneStep(1u8 << (prod as u8).trailing_zeros()) }
      }
      (_, LaneStep(s)) if p1 == 32 => {
        let prod = u16::from(s) * u16::from(r1);
        if prod % 32 == 0 { Plain } else { LaneStep(1u8 << (prod as u8).trailing_zeros()) }
      }
      (LoopStep(s, h), _) if p2 == 32 => {
        let prod = u16::from(s) * u16::from(r2);
        if prod % 32 == 0 { Plain } else { LoopStep(1u8 << (prod as u8).trailing_zeros(), h) }
      }
      (_, LoopStep(s, h)) if p1 == 32 => {
        let prod = u16::from(s) * u16::from(r1);
        if prod % 32 == 0 { Plain } else { LoopStep(1u8 << (prod as u8).trailing_zeros(), h) }
      }
      _ => Plain,
    };
    Self::Val { mod_p, rem, tag, has_ptr: false }
  }

  fn and_const(self, mask: i64) -> Self {
    use AlignTag::*;
    let m = (mask & 31) as u8;
    if m == 0 {
      return Self::const_rem(0);
    }
    let Self::Val { mod_p, rem, tag, .. } = self.strip_ptr() else {
      return Self::TOP;
    };
    let (np, nr) = if (m & !(mod_p - 1)) == 0 {
      (32, rem & m)
    } else {
      let np = mod_p.max(1u8 << m.trailing_zeros());
      (np, (rem & m) & (np - 1))
    };
    let ntag = if tag == Uniform { Uniform } else { Plain };
    Self::Val { mod_p: np, rem: nr, tag: ntag, has_ptr: false }
  }
}

fn is_gmem_256_op(inst: &Instruction<'_>) -> bool {
  matches!(inst.opcode, "ld" | "st") && inst.state_space == StateSpace::Global && inst.transfer_bits() >= 256
}

impl Rule for Gmem256LegalityRule {
  fn id(&self) -> &str {
    "gmem-256b-legality"
  }
  fn summary(&self) -> &str {
    "Rejects 256-bit global ld/st (.v8/.v4.b64/.v2.b128) on < sm_100 or PTX < 8.8 and provably < 32B-aligned addresses"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }
  fn is_memory_or_pipeline(&self) -> bool {
    true
  }

  fn check(&self, kernel: &KernelIr<'_>, ctx: &ArchContext) -> Vec<Finding> {
    let wide_ops: Vec<&Instruction<'_>> = kernel
      .instructions
      .iter()
      .filter(|i| is_gmem_256_op(i))
      .collect();
    if wide_ops.is_empty() {
      return Vec::new();
    }

    // 1. Arch & PTX version legality: 256-bit global loads/stores require sm_100+ and PTX 8.8+.
    let bad_sm = ctx.arch.sm < 100;
    let bad_ver = ctx.ptx_version.is_some_and(|v| v < (8, 8));
    if bad_sm || bad_ver {
      let first = wide_ops[0];
      let reason = match (bad_sm, ctx.ptx_version.filter(|_| bad_ver)) {
        (true, Some((maj, min))) => format!(
          "target is {} (< sm_100) and PTX header is .version {}.{} (< 8.8)",
          ctx.arch.label(),
          maj,
          min
        ),
        (true, None) => format!("target is {} (< sm_100)", ctx.arch.label()),
        (false, Some((maj, min))) => format!("PTX header is .version {}.{} (< 8.8)", maj, min),
        (false, None) => unreachable!(),
      };
      return vec![Finding::at_inst(
        self.id(),
        Severity::Reject,
        kernel,
        first,
        wide_ops.len(),
        format!(
          "256-bit global vector memory op ({}) requires Blackwell (sm_100+) and PTX >= 8.8, but {reason}; ptxas rejects this instruction.",
          first.raw_opcode
        ),
        "Target sm_100+/sm_120+ with `.version 8.8` (or newer) for 256-bit .v8/.v4.b64 global ops, or split into 128-bit .v4.b32 accesses on pre-Blackwell GPUs.",
      )];
    }

    // 2. Static 32-byte alignment forward RPO dataflow over mod-32 cosets.
    let sr = &kernel.scoped_regs;
    let num_regs = sr.num_regs;
    let nb = kernel.blocks.len();
    let req_dims = kernel.directives.reqntid;
    let bound_dims = kernel.directives.reqntid.or(kernel.directives.maxntid);

    let eval_op = |op: &Operand<'_>, state: &[AlignVal], sc: usize| -> AlignVal {
      if let Some(v) = op.as_i64() {
        return AlignVal::const_rem(v.rem_euclid(32) as u8);
      }
      let Operand::Reg(r) = op else {
        return AlignVal::TOP;
      };
      match *r {
        "%laneid" => return AlignVal::lane_unit(),
        "%tid.x" => {
          return if bound_dims.is_some_and(|d| d[0] == 1) {
            AlignVal::const_rem(0)
          } else {
            AlignVal::lane_unit()
          };
        }
        "%tid.y" => {
          return if bound_dims.is_some_and(|d| d[1] == 1) {
            AlignVal::const_rem(0)
          } else if req_dims.is_some_and(|d| d[1] > 1) {
            AlignVal::lane_unit()
          } else {
            AlignVal::TOP
          };
        }
        "%tid.z" => {
          return if bound_dims.is_some_and(|d| d[2] == 1) {
            AlignVal::const_rem(0)
          } else if req_dims.is_some_and(|d| d[2] > 1) {
            AlignVal::lane_unit()
          } else {
            AlignVal::TOP
          };
        }
        "%ntid.x" => {
          return req_dims.map_or(AlignVal::uniform_any(), |d| AlignVal::const_rem((d[0] % 32) as u8));
        }
        "%ntid.y" => {
          return req_dims.map_or(AlignVal::uniform_any(), |d| AlignVal::const_rem((d[1] % 32) as u8));
        }
        "%ntid.z" => {
          return req_dims.map_or(AlignVal::uniform_any(), |d| AlignVal::const_rem((d[2] % 32) as u8));
        }
        "%ctaid.x" | "%ctaid.y" | "%ctaid.z" | "%nctaid.x" | "%nctaid.y" | "%nctaid.z" | "%nwarpid"
        | "%gridid" => return AlignVal::uniform_any(),
        _ => {}
      }
      sr.lookup(r, sc).map_or(AlignVal::TOP, |id| match state[id] {
        AlignVal::Bottom => AlignVal::TOP,
        v => v,
      })
    };

    fn mem_sym(raw: &str) -> &str {
      raw
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .trim()
        .split(['+', '-', ' ', '\t'])
        .next()
        .unwrap_or("")
    }
    let mut local_params: Vec<&str> = kernel.local_param_names.clone();
    for inst in &kernel.instructions {
      if inst.opcode == "st" && inst.state_space == StateSpace::Param {
        if let Some(Operand::Mem(m)) = inst.operands.first() {
          local_params.push(mem_sym(m.raw));
        }
      }
    }

    let step_inst = |idx: usize, state: &mut [AlignVal]| {
      let defs = sr.inst_defs(idx);
      if defs.is_empty() {
        return;
      }
      let inst = &kernel.instructions[idx];
      let sc = kernel.inst_scopes[idx];
      let is_int_op = !inst.dtype.is_some_and(crate::ir::DataType::is_float);
      let computed = if defs.len() == 1 && (defs[0] & 1) == 0 {
        match inst.opcode {
          "ld" if inst.state_space == StateSpace::Param => {
            let is_entry_param = kernel.is_entry
              && matches!(
                inst.operands.get(1),
                Some(Operand::Mem(m))
                  if m.base.is_none()
                    && m.extra_regs.is_none()
                    && !local_params.contains(&mem_sym(m.raw))
              );
            if !is_entry_param {
              AlignVal::TOP
            } else if matches!(inst.dtype, Some(crate::ir::DataType::U64 | crate::ir::DataType::B64))
              && inst.transfer_bits() == 64
            {
              AlignVal::ptr_aligned()
            } else {
              AlignVal::uniform_any()
            }
          }
          "mov" if inst.operands.len() == 2 => eval_op(&inst.operands[1], state, sc),
          "cvta" if inst.operands.len() >= 2 && inst.has_mod("global") => eval_op(&inst.operands[1], state, sc),
          "cvt"
            if inst.operands.len() >= 2
              && is_int_op
              && !inst.has_exact_mod("sat")
              && inst.dtype.is_none_or(|d| d.bit_width() >= 8)
              && !inst.modifiers().any(|m| crate::ir::DataType::parse(m).is_some_and(crate::ir::DataType::is_float)) =>
          {
            let v = eval_op(&inst.operands[1], state, sc);
            if inst.dtype.is_some_and(|d| d.bit_width() < 64) { v.strip_ptr() } else { v }
          }
          "add" if is_int_op && !inst.has_exact_mod("sat") && inst.operands.len() >= 3 => {
            eval_op(&inst.operands[1], state, sc).add(eval_op(&inst.operands[2], state, sc))
          }
          "sub" if is_int_op && !inst.has_exact_mod("sat") && inst.operands.len() >= 3 => {
            eval_op(&inst.operands[1], state, sc).sub(eval_op(&inst.operands[2], state, sc))
          }
          "neg" if is_int_op && inst.operands.len() >= 2 => eval_op(&inst.operands[1], state, sc).neg(),
          "mul" if is_int_op && !inst.has_exact_mod("hi") && inst.operands.len() >= 3 => {
            eval_op(&inst.operands[1], state, sc).mul(eval_op(&inst.operands[2], state, sc))
          }
          "mad" if is_int_op && !inst.has_exact_mod("hi") && !inst.has_exact_mod("sat") && inst.operands.len() >= 4 => {
            let prod = eval_op(&inst.operands[1], state, sc).mul(eval_op(&inst.operands[2], state, sc));
            prod.add(eval_op(&inst.operands[3], state, sc))
          }
          "shl" if inst.operands.len() >= 3 => {
            if let Some(sh) = inst.operands[2].as_i64().filter(|&k| k >= 0) {
              let factor = if sh >= 5 { 0u8 } else { 1u8 << (sh as u8) };
              eval_op(&inst.operands[1], state, sc).mul(AlignVal::const_rem(factor))
            } else {
              AlignVal::TOP
            }
          }
          "and" if inst.operands.len() >= 3 => {
            let a = eval_op(&inst.operands[1], state, sc);
            let b = eval_op(&inst.operands[2], state, sc);
            if let Some(m) = inst.operands[2].as_i64() {
              a.and_const(m)
            } else if let Some(m) = inst.operands[1].as_i64() {
              b.and_const(m)
            } else {
              AlignVal::TOP
            }
          }
          "or" | "xor" if inst.operands.len() >= 3 => {
            let a = eval_op(&inst.operands[1], state, sc);
            let b = eval_op(&inst.operands[2], state, sc);
            match (a, b) {
              (_, AlignVal::Val { mod_p: 32, rem: 0, has_ptr: false, .. }) => a,
              (AlignVal::Val { mod_p: 32, rem: 0, has_ptr: false, .. }, _) => b,
              (
                AlignVal::Val { mod_p: 32, rem: r1, tag: t1, has_ptr: false },
                AlignVal::Val { mod_p: 32, rem: r2, tag: t2, has_ptr: false },
              ) => AlignVal::Val {
                mod_p: 32,
                rem: if inst.opcode == "or" { r1 | r2 } else { r1 ^ r2 } & 31,
                tag: if t1 == AlignTag::Uniform && t2 == AlignTag::Uniform {
                  AlignTag::Uniform
                } else {
                  AlignTag::Plain
                },
                has_ptr: false,
              },
              _ => AlignVal::TOP,
            }
          }
          "selp" if inst.operands.len() >= 3 => {
            eval_op(&inst.operands[1], state, sc).join(eval_op(&inst.operands[2], state, sc), None, false)
          }
          _ => AlignVal::TOP,
        }
      } else {
        AlignVal::TOP
      };
      for &packed in defs {
        let id = (packed >> 1) as usize;
        state[id] = if inst.predicate.is_some() { state[id].join(computed, None, false) } else { computed };
      }
    };

    let is_full_kernel = !kernel.is_entry
      || !kernel.entry_defined_regs.is_empty()
      || kernel.instructions.iter().any(|i| i.opcode == "ld" && i.state_space == StateSpace::Param);
    let mut entry_seed = vec![AlignVal::Bottom; num_regs];
    if !is_full_kernel {
      for (id, &bits) in sr.id_decl_bits.iter().enumerate() {
        entry_seed[id] = if bits == 64 { AlignVal::ptr_aligned() } else { AlignVal::uniform_any() };
      }
    }

    let mut rpo_pos = vec![usize::MAX; nb];
    for (pos, &bid) in kernel.rpo.iter().enumerate() {
      rpo_pos[bid] = pos;
    }

    // Track per-loop registers whose value mod 32 may change inside the loop body, so lane/outer-loop
    // stride tags only survive a backedge when the register is mod-32 invariant across that loop.
    let mut loop_idx_by_hdr = vec![usize::MAX; nb];
    let mut loop_mod32_mut = vec![false; kernel.loops.len() * num_regs];
    for (li, lp) in kernel.loops.iter().enumerate() {
      loop_idx_by_hdr[lp.header] = li;
      let row = li * num_regs;
      for &b in &lp.body {
        for idx in kernel.blocks[b].inst_range.clone() {
          let defs = sr.inst_defs(idx);
          if defs.is_empty() {
            continue;
          }
          let inst = &kernel.instructions[idx];
          let sc = kernel.inst_scopes[idx];
          for &packed in defs {
            let id = (packed >> 1) as usize;
            let is_mod32_noop = defs.len() == 1
              && (packed & 1) == 0
              && !inst.has_exact_mod("sat")
              && !inst.dtype.is_some_and(crate::ir::DataType::is_float)
              && match inst.opcode {
                "mov" if inst.operands.len() == 2 => {
                  matches!(inst.operands[1], Operand::Reg(r) if sr.lookup(r, sc) == Some(id))
                }
                "add" if inst.operands.len() >= 3 => {
                  (matches!(inst.operands[1], Operand::Reg(r) if sr.lookup(r, sc) == Some(id))
                    && inst.operands[2].as_i64().is_some_and(|v| v.rem_euclid(32) == 0))
                    || (matches!(inst.operands[2], Operand::Reg(r) if sr.lookup(r, sc) == Some(id))
                      && inst.operands[1].as_i64().is_some_and(|v| v.rem_euclid(32) == 0))
                }
                "sub" if inst.operands.len() >= 3 => {
                  matches!(inst.operands[1], Operand::Reg(r) if sr.lookup(r, sc) == Some(id))
                    && inst.operands[2].as_i64().is_some_and(|v| v.rem_euclid(32) == 0)
                }
                _ => false,
              };
            if !is_mod32_noop {
              loop_mod32_mut[row + id] = true;
            }
          }
        }
      }
    }

    let merge_preds = |bid: usize, out_state: &[AlignVal], cur: &mut [AlignVal]| {
      if bid == 0 {
        cur.copy_from_slice(&entry_seed);
      } else {
        cur.fill(AlignVal::Bottom);
      }
      let bid_pos = rpo_pos[bid];
      let li = loop_idx_by_hdr[bid];
      // Join forward/non-body predecessors first, then loop-body backedges so loop-step detection is order-independent.
      for pass_backedge in [false, true] {
        let backedge_hdr = pass_backedge.then_some(bid as u32);
        for &p in &kernel.blocks[bid].preds {
          if rpo_pos[p] == usize::MAX {
            continue;
          }
          let is_be = li != usize::MAX && rpo_pos[p] >= bid_pos && kernel.loops[li].body.contains(&p);
          if is_be != pass_backedge {
            continue;
          }
          let prow = p * num_regs;
          for id in 0..num_regs {
            let inv = pass_backedge && !loop_mod32_mut[li * num_regs + id];
            cur[id] = cur[id].join(out_state[prow + id], backedge_hdr, inv);
          }
        }
      }
    };

    let mut out_state = vec![AlignVal::Bottom; nb * num_regs];
    let mut cur = vec![AlignVal::Bottom; num_regs];
    let mut dirty = vec![true; nb];
    let max_iters = nb.saturating_mul(4).max(32);
    for _ in 0..max_iters {
      let mut any_changed = false;
      for &bid in &kernel.rpo {
        if !dirty[bid] {
          continue;
        }
        dirty[bid] = false;
        merge_preds(bid, &out_state, &mut cur);
        for idx in kernel.blocks[bid].inst_range.clone() {
          step_inst(idx, &mut cur);
        }
        let row = bid * num_regs;
        if cur[..] != out_state[row..row + num_regs] {
          out_state[row..row + num_regs].copy_from_slice(&cur);
          any_changed = true;
          for &s in &kernel.blocks[bid].succs {
            dirty[s] = true;
          }
        }
      }
      if !any_changed {
        break;
      }
    }

    let mut first_bad: Option<(&Instruction<'_>, String)> = None;
    let mut bad_count = 0usize;
    for &bid in &kernel.rpo {
      merge_preds(bid, &out_state, &mut cur);
      for idx in kernel.blocks[bid].inst_range.clone() {
        let inst = &kernel.instructions[idx];
        let sc = kernel.inst_scopes[idx];
        if is_gmem_256_op(inst) {
          let mem_idx = usize::from(inst.opcode == "ld");
          if let Some(Operand::Mem(m)) = inst.operands.get(mem_idx) {
            let base_reg = match (m.base, m.extra_regs.as_deref()) {
              (Some(b), None) => Some(b),
              (None, Some([r])) => Some(*r),
              _ => None,
            };
            let base_val = base_reg.map_or(AlignVal::TOP, |r| eval_op(&Operand::Reg(r), &cur, sc));
            let imm_off = m.offset.unwrap_or(0);
            let imm_rem = imm_off.rem_euclid(32) as u8;
            let total = base_val.add(AlignVal::const_rem(imm_rem));
            let diag: Option<String> = match total {
              AlignVal::Val { mod_p: 32, rem, .. } if rem != 0 => Some(format!(
                "256-bit global op ({}) requires 32-byte alignment, but address '{}' is provably offset by +{} (mod 32) bytes and will fault with misaligned address at runtime.",
                inst.raw_opcode, m.raw, rem
              )),
              AlignVal::Val { mod_p, rem, .. } if rem != 0 => Some(format!(
                "256-bit global op ({}) requires 32-byte alignment, but address '{}' is provably misaligned (+{} mod {}B) and can never be 32-byte aligned.",
                inst.raw_opcode, m.raw, rem, mod_p
              )),
              AlignVal::Val { tag: AlignTag::LaneStep(s), .. } => Some(format!(
                "256-bit global op ({}) requires 32-byte alignment, but address '{}' varies with a provably {}-byte stride/step (< 32B) across lanes or loop iterations and will fault with misaligned address.",
                inst.raw_opcode, m.raw, s
              )),
              AlignVal::Val { tag: AlignTag::LoopStep(s, hdr), .. }
                if kernel.loops.iter().any(|lp| lp.header == hdr as usize && lp.body.contains(&bid)) =>
              {
                Some(format!(
                  "256-bit global op ({}) requires 32-byte alignment, but address '{}' varies with a provably {}-byte stride/step (< 32B) across lanes or loop iterations and will fault with misaligned address.",
                  inst.raw_opcode, m.raw, s
                ))
              }
              _ => None,
            };
            if let Some(why) = diag {
              bad_count += 1;
              if first_bad.is_none() {
                first_bad = Some((inst, why));
              }
            }
          }
        }
        step_inst(idx, &mut cur);
      }
    }
    if let Some((inst, why)) = first_bad {
      return vec![Finding::at_inst(
        self.id(),
        Severity::Reject,
        kernel,
        inst,
        bad_count,
        why,
        "Ensure base pointer, immediate offsets, lane shifts (`shl ..., 5`), and loop pointer increments (`add.u64 ..., 32`) are multiples of 32 bytes for 256-bit global loads/stores.",
      )];
    }
    Vec::new()
  }
}
