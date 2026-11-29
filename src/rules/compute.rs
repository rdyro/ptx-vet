use crate::ir::{DataType, Instruction, KernelIr};
use crate::rules::pipeline::is_in_outer_loop_only;
use crate::rules::{ArchContext, Finding, Rule, RuleTier, Severity};

pub struct AccidentalFp64Rule;

impl Rule for AccidentalFp64Rule {
  fn id(&self) -> &str {
    "accidental-fp64"
  }
  fn summary(&self) -> &str {
    "Rejects any .f64 arithmetic, comparison, or conversion instruction (disabled under --profile scientific)"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }
  fn tier(&self) -> RuleTier {
    RuleTier::Ml
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    let fp64_ops: Vec<&Instruction<'_>> = kernel
      .instructions
      .iter()
      .filter(|i| {
        !matches!(i.opcode, "mov" | "ld" | "st")
          && (i.dtype == Some(DataType::F64) || i.has_exact_mod("f64"))
      })
      .collect();

    if let Some(&fallback) = fp64_ops.first() {
      let only_prologue_cvt = fp64_ops.iter().all(|i| i.opcode == "cvt" && i.loop_depth == 0);
      let first = if only_prologue_cvt {
        fallback
      } else {
        fp64_ops.iter().copied().find(|i| !(i.opcode == "cvt" && i.loop_depth == 0)).unwrap_or(fallback)
      };
      return vec![Finding {
        rule_id: self.id().into(),
        severity: if only_prologue_cvt { Severity::Warn } else { Severity::Reject },
        kernel: kernel.name.to_string(),
        line: first.line,
        loop_depth: first.loop_depth,
        instruction: first.format_short(),
        count: fp64_ops.len(),
        why_slow: "FP64 instructions run at 1/64th throughput on consumer GPUs (Ada/Blackwell GeForce) and cut datacenter throughput and register capacity by 2x-32x.".into(),
        mgpu_fix: "Disable jax_enable_x64 or cast Python float literals and constants explicitly to jnp.float32 / jnp.bfloat16 (or pass --profile scientific if FP64 is intentional).".into(),
      }];
    }
    Vec::new()
  }
}

pub struct IntDivRemInLoopRule;

impl Rule for IntDivRemInLoopRule {
  fn id(&self) -> &str {
    "int-divrem-in-loop"
  }
  fn summary(&self) -> &str {
    "Rejects integer div/rem inside loops (~20-40 SASS instructions per op)"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    let bad: Vec<&Instruction<'_>> = kernel
      .instructions
      .iter()
      .filter(|i| {
        i.loop_depth >= 1
          && matches!(i.opcode, "div" | "rem")
          && i.dtype.is_some_and(DataType::is_int)
      })
      .collect();

    if let Some(&fallback) = bad.first() {
      let all_outer = bad.iter().all(|i| is_in_outer_loop_only(kernel, i));
      let first = if all_outer {
        fallback
      } else {
        bad.iter().copied().find(|i| !is_in_outer_loop_only(kernel, i)).unwrap_or(fallback)
      };
      return vec![Finding {
        rule_id: self.id().into(),
        severity: if all_outer { Severity::Warn } else { Severity::Reject },
        kernel: kernel.name.to_string(),
        line: first.line,
        loop_depth: first.loop_depth,
        instruction: first.format_short(),
        count: bad.len(),
        why_slow: "GPUs have no native integer division hardware; ptxas expands each div/rem into ~20-40 SASS instructions (reciprocal + Newton-Raphson + fixup), destroying inner-loop IPC.".into(),
        mgpu_fix: "Use power-of-2 tile sizes and strides so LLVM lowers / and % to bit shifts/masks, or precompute loop-invariant stride increments outside the loop.".into(),
      }];
    }
    Vec::new()
  }
}

pub struct UnapproxFp32InLoopRule;

impl Rule for UnapproxFp32InLoopRule {
  fn id(&self) -> &str {
    "unapprox-fp32-in-loop"
  }
  fn summary(&self) -> &str {
    "Flags exact IEEE div.rn.f32 / sqrt.rn.f32 or non-.ftz transcendentals in hot loops (disabled under --profile scientific)"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }
  fn tier(&self) -> RuleTier {
    RuleTier::Ml
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    let exact: Vec<&Instruction<'_>> = kernel
      .instructions
      .iter()
      .filter(|i| {
        i.loop_depth >= 1
          && i.dtype == Some(DataType::F32)
          && matches!(i.opcode, "div" | "sqrt" | "rcp")
          && !i.has_exact_mod("approx")
          && !(i.opcode == "div" && i.has_exact_mod("full"))
      })
      .collect();

    if let Some(&fallback) = exact.first() {
      let all_outer = exact.iter().all(|i| is_in_outer_loop_only(kernel, i));
      let first = if all_outer {
        fallback
      } else {
        exact.iter().copied().find(|i| !is_in_outer_loop_only(kernel, i)).unwrap_or(fallback)
      };
      return vec![Finding {
        rule_id: self.id().into(),
        severity: if all_outer { Severity::Warn } else { Severity::Reject },
        kernel: kernel.name.to_string(),
        line: first.line,
        loop_depth: first.loop_depth,
        instruction: first.format_short(),
        count: exact.len(),
        why_slow: "Exact IEEE div/sqrt/rcp.f32 expands into slow multi-cycle Newton-Raphson sequences (~15-25 cycles) instead of single-issue SFU .approx.ftz instructions.".into(),
        mgpu_fix: "Pass compiler_params=plgpu.CompilerParams(approx_math=True) or use fast reciprocal/rsqrt/exp2 formulations (or pass --profile scientific if IEEE-754 exact rounding is required).".into(),
      }];
    }

    let no_ftz: Vec<&Instruction<'_>> = kernel
      .instructions
      .iter()
      .filter(|i| {
        i.loop_depth >= 1
          && i.dtype == Some(DataType::F32)
          && matches!(i.opcode, "div" | "sqrt" | "ex2" | "lg2" | "sin" | "cos" | "rcp")
          && !i.has_exact_mod("ftz")
      })
      .collect();

    if let Some(first) = no_ftz.first() {
      return vec![Finding {
        rule_id: self.id().into(),
        severity: Severity::Warn,
        kernel: kernel.name.to_string(),
        line: first.line,
        loop_depth: first.loop_depth,
        instruction: first.format_short(),
        count: no_ftz.len(),
        why_slow: "SFU transcendental in loop omits .ftz (flush-to-zero), adding subnormal-handling overhead on the fast path.".into(),
        mgpu_fix: "Enable approx_math=True in plgpu.CompilerParams so NVPTX emits .approx.ftz.f32 instructions.".into(),
      }];
    }
    Vec::new()
  }
}

fn parse_pos_normal_f32(op: &crate::ir::Operand<'_>, is_bit_dtype: bool) -> Option<f32> {
  match op {
    crate::ir::Operand::Imm(raw) => {
      let s = raw.trim();
      let v = if let Some(hex) = s.strip_prefix("0f").or_else(|| s.strip_prefix("0F")) {
        let bits = u32::from_str_radix(hex, 16).ok()?;
        f32::from_bits(bits)
      } else if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        let hex = hex.trim_end_matches(['u', 'U']);
        let bits = u32::from_str_radix(hex, 16).ok()?;
        f32::from_bits(bits)
      } else if is_bit_dtype {
        let dec = s.trim_end_matches(['u', 'U']);
        let bits = dec.parse::<u32>().ok()?;
        f32::from_bits(bits)
      } else {
        s.parse::<f32>().ok()?
      };
      if v.is_normal() && v > 0.0 {
        return Some(v);
      }
    }
    crate::ir::Operand::ConstInt(ci) if is_bit_dtype => {
      let val = &ci.0;
      if let Ok(bits) = u32::try_from(*val) {
        let v = f32::from_bits(bits);
        if v.is_normal() && v > 0.0 {
          return Some(v);
        }
      }
    }
    _ => {}
  }
  None
}

/// Warns on `rsqrt.approx.ftz.f32` whose input lacks a compile-time positive normal FP32 floor
/// (e.g. RMSNorm/LayerNorm with a runtime `%eps` register: subnormal `eps` flushes to 0 -> NaN).
pub struct FtzNormRsqrtRule;

impl Rule for FtzNormRsqrtRule {
  fn id(&self) -> &str {
    "ftz-norm-rsqrt"
  }
  fn summary(&self) -> &str {
    "Warns on rsqrt.approx.ftz.f32 without a compile-time normal FP32 floor (subnormal eps flushes to 0 -> NaN)"
  }
  fn default_severity(&self) -> Severity {
    Severity::Warn
  }
  fn tier(&self) -> RuleTier {
    RuleTier::Ml
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    let nb = kernel.blocks.len();
    let num_regs = kernel.scoped_regs.num_regs;
    if nb == 0
      || !kernel
        .instructions
        .iter()
        .any(|i| i.opcode == "rsqrt" && i.dtype == Some(DataType::F32) && i.has_exact_mod("ftz"))
    {
      return Vec::new();
    }
    let lookup = |r: &str, sc: usize| kernel.scoped_regs.lookup(r, sc);
    let lookup_scalar = |r: &str, sc: usize| {
      if crate::cfg::has_vec_lane_suffix(r) {
        None
      } else {
        kernel.scoped_regs.lookup(r, sc)
      }
    };

    #[derive(Clone, PartialEq, Eq)]
    struct FtzState {
      ge_flt_min: Vec<bool>,
      pred_guards: std::collections::HashSet<(usize, usize, bool)>,
    }
    let empty_state = || FtzState {
      ge_flt_min: vec![false; num_regs],
      pred_guards: std::collections::HashSet::new(),
    };

    let step = |idx: usize, st: &mut FtzState| {
      let inst = &kernel.instructions[idx];
      let sc = kernel.inst_scopes[idx];
      let is_floored_op = |op: &crate::ir::Operand<'_>, is_bit: bool, st: &FtzState| -> bool {
        parse_pos_normal_f32(op, is_bit).is_some()
          || matches!(op, crate::ir::Operand::Reg(r) if lookup_scalar(r, sc).is_some_and(|id| st.ge_flt_min[id]))
      };

      let mut new_floored: Option<usize> = None;
      let mut new_pred_guards: Vec<(usize, usize, bool)> = Vec::new();

      if inst.opcode == "mov" && matches!(inst.dtype, Some(DataType::F32 | DataType::B32)) {
        if let (Some(crate::ir::Operand::Reg(dst)), Some(src)) =
          (inst.operands.first(), inst.operands.get(1))
        {
          let is_bit = inst.dtype == Some(DataType::B32);
          if is_floored_op(src, is_bit, st) {
            new_floored = lookup_scalar(dst, sc);
          }
        }
      } else if inst.opcode == "selp" && matches!(inst.dtype, Some(DataType::F32 | DataType::B32)) {
        if let Some(crate::ir::Operand::Reg(dst)) = inst.operands.first() {
          let is_bit = inst.dtype == Some(DataType::B32);
          let both_safe = inst
            .operands
            .get(1..=2)
            .is_some_and(|ops| ops.iter().all(|o| is_floored_op(o, is_bit, st)));
          let guarded_clamp = if let (Some(a), Some(b), pred_info) = (
            inst.operands.get(1),
            inst.operands.get(2),
            match inst.operands.get(3) {
              Some(crate::ir::Operand::Reg(p)) => Some((*p, false)),
              Some(crate::ir::Operand::NegReg(p)) => Some((*p, true)),
              _ => None,
            },
          ) {
            pred_info
              .and_then(|(pred, pred_neg)| lookup_scalar(pred, sc).map(|pid| (pid, pred_neg)))
              .is_some_and(|(pid, pred_neg)| {
                st.pred_guards.iter().any(|&(g_pid, guarded_id, true_means_ge)| {
                  if g_pid != pid {
                    return false;
                  }
                  if true_means_ge ^ pred_neg {
                    matches!(a, crate::ir::Operand::Reg(r) if lookup_scalar(r, sc) == Some(guarded_id))
                      && is_floored_op(b, is_bit, st)
                  } else {
                    matches!(b, crate::ir::Operand::Reg(r) if lookup_scalar(r, sc) == Some(guarded_id))
                      && is_floored_op(a, is_bit, st)
                  }
                })
              })
          } else {
            false
          };
          if both_safe || guarded_clamp {
            new_floored = lookup_scalar(dst, sc);
          }
        }
      } else if inst.dtype == Some(DataType::F32) {
        if let Some(crate::ir::Operand::Reg(dst)) = inst.operands.first() {
          let floor_safe = match inst.opcode {
            "fma" | "mad" => inst.operands.get(3).is_some_and(|o| is_floored_op(o, false, st)),
            "add" | "max" => inst
              .operands
              .get(1..=2)
              .is_some_and(|ops| ops.iter().any(|o| is_floored_op(o, false, st))),
            _ => false,
          };
          if floor_safe {
            new_floored = lookup_scalar(dst, sc);
          }
        }
        if inst.predicate.is_none()
          && inst.opcode == "setp"
          && inst.operands.len() == 3
          && !inst.has_exact_mod("and")
          && !inst.has_exact_mod("or")
          && !inst.has_exact_mod("xor")
        {
          let is_gt = inst.has_exact_mod("gt") || inst.has_exact_mod("ge");
          let is_lt = inst.has_exact_mod("lt") || inst.has_exact_mod("le");
          let mut guard_infos: Vec<(usize, bool)> = Vec::new();
          if let (Some(op1), Some(op2)) = (inst.operands.get(1), inst.operands.get(2)) {
            if let (crate::ir::Operand::Reg(x), true) = (op1, is_floored_op(op2, false, st)) {
              if let Some(xid) = lookup_scalar(x, sc) {
                if is_gt {
                  guard_infos.push((xid, true));
                } else if is_lt {
                  guard_infos.push((xid, false));
                }
              }
            }
            if let (true, crate::ir::Operand::Reg(x)) = (is_floored_op(op1, false, st), op2) {
              if let Some(xid) = lookup_scalar(x, sc) {
                if is_lt {
                  guard_infos.push((xid, true));
                } else if is_gt {
                  guard_infos.push((xid, false));
                }
              }
            }
          }
          for (guarded_id, true_means_ge) in guard_infos {
            match inst.operands.first() {
              Some(crate::ir::Operand::Reg(p)) => {
                if let Some(pid) = lookup_scalar(p, sc) {
                  new_pred_guards.push((pid, guarded_id, true_means_ge));
                }
              }
              Some(crate::ir::Operand::RegPair(pair)) => {
                let (p, q) = &**pair;
                let p_opt = if *p == "_" { None } else { lookup_scalar(p, sc) };
                let q_opt = if *q == "_" { None } else { lookup_scalar(q, sc) };
                if !(p_opt.is_some() && p_opt == q_opt) {
                  if let Some(pid) = p_opt {
                    new_pred_guards.push((pid, guarded_id, true_means_ge));
                  }
                  if let Some(qid) = q_opt {
                    new_pred_guards.push((qid, guarded_id, !true_means_ge));
                  }
                }
              }
              _ => {}
            }
          }
        }
      }

      if inst.predicate.is_none() {
        inst.for_each_dst_reg(|d| {
          if let Some(id) = lookup(d, sc) {
            st.ge_flt_min[id] = false;
            st.pred_guards.retain(|&(p, g, _)| p != id && g != id);
          }
        });
        if let Some(id) = new_floored {
          st.ge_flt_min[id] = true;
        }
        for g in new_pred_guards {
          st.pred_guards.insert(g);
        }
      } else {
        inst.for_each_dst_reg(|d| {
          if let Some(id) = lookup(d, sc) {
            st.ge_flt_min[id] &= new_floored == Some(id);
            st.pred_guards.retain(|&(p, g, _)| p != id && g != id);
          }
        });
      }
    };

    let mut reachable = vec![false; nb];
    for &bid in &kernel.rpo {
      reachable[bid] = true;
    }

    let edge_refined = |p: usize, bid: usize, p_out: &FtzState| -> FtzState {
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
              // Early exit did not trigger -> fallthrough means `pred` evaluated false.
              Some(pred.negated)
            } else {
              None
            };
            if let Some(pred_holds_on_edge) = pred_holds_opt {
              for &(g_pid, guarded_id, true_means_ge) in &p_out.pred_guards {
                if g_pid == pid && pred_holds_on_edge == true_means_ge {
                  st.ge_flt_min[guarded_id] = true;
                }
              }
            }
          }
        }
      }
      st
    };

    let join_preds = |bid: usize, blk_out: &[Option<FtzState>]| -> FtzState {
      if bid == 0 || kernel.blocks[bid].preds.is_empty() {
        return empty_state();
      }
      let mut acc: Option<FtzState> = None;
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
            for (a, b) in cur.ge_flt_min.iter_mut().zip(incoming.ge_flt_min.iter()) {
              *a &= *b;
            }
            cur.pred_guards.retain(|g| incoming.pred_guards.contains(g));
          }
        }
      }
      acc.unwrap_or_else(empty_state)
    };

    let mut blk_out: Vec<Option<FtzState>> = vec![None; nb];
    let mut widened_in = vec![false; nb];
    let mut iter = 0usize;
    loop {
      let mut changed = false;
      for &bid in &kernel.rpo {
        let mut st = if widened_in[bid] {
          empty_state()
        } else {
          join_preds(bid, &blk_out)
        };
        for idx in kernel.blocks[bid].inst_range.clone() {
          step(idx, &mut st);
        }
        if blk_out[bid].as_ref() != Some(&st) {
          if iter >= 16 && !widened_in[bid] {
            widened_in[bid] = true;
            st = empty_state();
            for idx in kernel.blocks[bid].inst_range.clone() {
              step(idx, &mut st);
            }
          }
          if blk_out[bid].as_ref() != Some(&st) {
            blk_out[bid] = Some(st);
            changed = true;
          }
        }
      }
      if !changed {
        break;
      }
      iter += 1;
    }

    let mut hits: Vec<&Instruction<'_>> = Vec::new();
    for &bid in &kernel.rpo {
      let mut st = if widened_in[bid] {
        empty_state()
      } else {
        join_preds(bid, &blk_out)
      };
      for idx in kernel.blocks[bid].inst_range.clone() {
        let inst = &kernel.instructions[idx];
        let sc = kernel.inst_scopes[idx];
        if inst.opcode == "rsqrt" && inst.dtype == Some(DataType::F32) && inst.has_exact_mod("ftz") {
          if let Some(src_op) = inst.operands.get(1) {
            let direct_safe = parse_pos_normal_f32(src_op, false).is_some()
              || matches!(src_op, crate::ir::Operand::Reg(r) if lookup_scalar(r, sc).is_some_and(|id| st.ge_flt_min[id]));
            let pred_safe = !direct_safe
              && inst.predicate.as_ref().is_some_and(|pred| {
                matches!(src_op, crate::ir::Operand::Reg(r) if {
                  lookup_scalar(r, sc).zip(lookup_scalar(pred.reg, sc)).is_some_and(|(rid, pid)| {
                    st.pred_guards.contains(&(pid, rid, !pred.negated))
                  })
                })
              });
            if !direct_safe && !pred_safe {
              hits.push(inst);
            }
          }
        }
        step(idx, &mut st);
      }
    }
    if let Some(&first) = hits.first() {
      return vec![Finding {
        rule_id: self.id().into(),
        severity: Severity::Warn,
        kernel: kernel.name.to_string(),
        line: first.line,
        loop_depth: first.loop_depth,
        instruction: first.format_short(),
        count: hits.len(),
        why_slow: "rsqrt.approx.ftz.f32 flushes subnormal inputs (< 1.175e-38, such as tiny runtime eps on zero rows) to 0.0, producing +inf and NaN downstream (0 * inf = NaN).".into(),
        mgpu_fix: "Drop `.ftz` (`rsqrt.approx.f32`) on norm denominators or clamp the input with a positive normal FP32 constant floor (`>= 1.175e-38`, e.g. `1e-6`).".into(),
      }];
    }
    Vec::new()
  }
}
