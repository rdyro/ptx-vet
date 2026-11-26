use std::collections::HashMap;

use crate::ir::{Instruction, KernelIr, StateSpace};
use crate::rules::{ArchContext, Finding, Rule, Severity};

pub struct LocalMemSpillRule;

impl Rule for LocalMemSpillRule {
  fn id(&self) -> &'static str {
    "local-mem-spill"
  }
  fn summary(&self) -> &'static str {
    "Rejects .local allocations and ld.local/st.local register spills"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    let local_bytes: u64 = kernel.local_decls.iter().fold(0u64, |acc, d| acc.saturating_add(d.bytes));
    let local_ops: Vec<&Instruction<'_>> = kernel
      .instructions
      .iter()
      .filter(|i| matches!(i.opcode, "ld" | "st") && i.state_space == StateSpace::Local)
      .collect();

    if kernel.local_decls.is_empty() && local_ops.is_empty() {
      return Vec::new();
    }

    let (line, loop_depth, snippet) = if let Some(first) = local_ops.first() {
      (first.line, first.loop_depth, first.format_short())
    } else {
      let decl = &kernel.local_decls[0];
      (decl.line, 0, format!(".local {} ({} bytes)", decl.name, decl.bytes))
    };

    let vregs = kernel.regs.virtual_32bit_slots();
    vec![Finding {
      rule_id: self.id(),
      severity: Severity::Reject,
      kernel: kernel.name.to_string(),
      line,
      loop_depth,
      instruction: snippet,
      count: local_ops.len().max(kernel.local_decls.len()),
      why_slow: format!(
        "Local memory spill detected ({} bytes declared, {} ld/st.local ops, {} virtual 32-bit regs: {} b32, {} b64). \
         Local memory traffic goes through L1/L2/DRAM at hundreds of cycles latency and destroys register-bound throughput.",
        local_bytes, local_ops.len(), vregs, kernel.regs.b32, kernel.regs.b64
      ),
      mgpu_fix: "Shrink per-thread register tiles or accumulator shape, reduce max_concurrent_steps, or keep staged tensors in SMEM/TMEM instead of live register arrays.".into(),
    }]
  }
}

pub struct NarrowSmemStoreRule;

impl Rule for NarrowSmemStoreRule {
  fn id(&self) -> &'static str {
    "narrow-smem-store"
  }
  fn summary(&self) -> &'static str {
    "Flags narrow scalar st.shared stores in loops instead of stmatrix or vectorized stores"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }

  fn check(&self, kernel: &KernelIr<'_>, ctx: &ArchContext) -> Vec<Finding> {
    let is_narrow = |i: &&Instruction<'_>| {
      i.opcode == "st"
        && i.state_space == StateSpace::Shared
        && !i.has_mod("async")
        && i.transfer_bits() <= 32
    };

    let in_loop: Vec<&Instruction<'_>> =
      kernel.instructions.iter().filter(|i| i.loop_depth >= 1 && is_narrow(i)).collect();
    if in_loop.len() >= 2 {
      let first = in_loop[0];
      let target_hint = if ctx.arch.has_stmatrix() {
        "stmatrix.sync.aligned or st.shared.v4.b32"
      } else {
        "st.shared.v4.b32 / st.shared.v2.b32"
      };
      return vec![Finding {
        rule_id: self.id(),
        severity: Severity::Reject,
        kernel: kernel.name.to_string(),
        line: first.line,
        loop_depth: first.loop_depth,
        instruction: first.format_short(),
        count: in_loop.len(),
        why_slow: format!(
          "Narrow {}-bit shared-memory store inside loop wastes 4x LSU issue slots and frequently triggers SMEM bank conflicts instead of {}.",
          first.transfer_bits(), target_hint
        ),
        mgpu_fix: "Attach plgpu.TilingTransform + plgpu.SwizzleTransform to the SMEM ref and match producer register fragment layout so Mosaic lowers to stmatrix or 128-bit st.shared.v4.".into(),
      }];
    }

    if !kernel.caps.has_stmatrix {
      let unrolled: Vec<&Instruction<'_>> = kernel.instructions.iter().filter(is_narrow).collect();
      if unrolled.len() >= 8 {
        let first = unrolled[0];
        return vec![Finding {
          rule_id: self.id(),
          severity: Severity::Warn,
          kernel: kernel.name.to_string(),
          line: first.line,
          loop_depth: 0,
          instruction: first.format_short(),
          count: unrolled.len(),
          why_slow: format!(
            "{} unrolled {}-bit narrow st.shared instructions detected without stmatrix, leaving 4x shared store bandwidth unused.",
            unrolled.len(), first.transfer_bits()
          ),
          mgpu_fix: "Ensure SMEM layout and tile alignment allow 128-bit vectorized stores or stmatrix.".into(),
        }];
      }
    }
    Vec::new()
  }
}

pub struct NarrowGmemInLoopRule;

impl Rule for NarrowGmemInLoopRule {
  fn id(&self) -> &'static str {
    "narrow-gmem-in-loop"
  }
  fn summary(&self) -> &'static str {
    "Rejects unvectorized scalar ld.global/st.global inside loops"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    let scalar_loop: Vec<&Instruction<'_>> = kernel
      .instructions
      .iter()
      .filter(|i| {
        i.loop_depth >= 1
          && matches!(i.opcode, "ld" | "st")
          && i.state_space == StateSpace::Global
          && i.transfer_bits() <= 32
      })
      .collect();

    if scalar_loop.len() >= 2
      || (scalar_loop.len() == 1 && !kernel.caps.has_tma && !kernel.caps.has_cp_async)
    {
      let first = scalar_loop[0];
      return vec![Finding {
        rule_id: self.id(),
        severity: Severity::Reject,
        kernel: kernel.name.to_string(),
        line: first.line,
        loop_depth: first.loop_depth,
        instruction: first.format_short(),
        count: scalar_loop.len(),
        why_slow: format!(
          "Unvectorized {}-bit global memory access inside loop multiplies LSU instruction issue by 4x and risks 32B sector waste if misaligned.",
          first.transfer_bits()
        ),
        mgpu_fix: "Keep inner slice dimension contiguous and 16-byte aligned for ld/st.global.v4.b32, or stage tiles via plgpu.copy_gmem_to_smem (TMA).".into(),
      }];
    }

    if !kernel.caps.has_tma {
      let b64_loop: Vec<&Instruction<'_>> = kernel
        .instructions
        .iter()
        .filter(|i| {
          i.loop_depth >= 1
            && matches!(i.opcode, "ld" | "st")
            && i.state_space == StateSpace::Global
            && i.transfer_bits() == 64
        })
        .collect();
      if b64_loop.len() >= 4 {
        let first = b64_loop[0];
        return vec![Finding {
          rule_id: self.id(),
          severity: Severity::Warn,
          kernel: kernel.name.to_string(),
          line: first.line,
          loop_depth: first.loop_depth,
          instruction: first.format_short(),
          count: b64_loop.len(),
          why_slow: "64-bit global loads/stores inside loop leave half of the 128-bit vectorized memory issue width on the table.".into(),
          mgpu_fix: "Align tile minor dimension to 16 bytes for .v4.b32 vectorization or switch to TMA via plgpu.copy_gmem_to_smem.".into(),
        }];
      }
    }

    Vec::new()
  }
}

pub struct ManualGmemToSmemRule;

impl Rule for ManualGmemToSmemRule {
  fn id(&self) -> &'static str {
    "manual-gmem-to-smem-staging"
  }
  fn summary(&self) -> &'static str {
    "Rejects ld.global -> reg -> st.shared staging chains instead of cp.async or TMA"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }

  fn check(&self, kernel: &KernelIr<'_>, ctx: &ArchContext) -> Vec<Finding> {
    if !ctx.arch.has_cp_async() {
      return Vec::new();
    }

    // Forward dataflow across basic blocks (catches predicated OOB-guarded ld.global -> $L_store: st.shared).
    let mut out_states: Vec<HashMap<&str, usize>> = vec![HashMap::new(); kernel.blocks.len()];
    let mut hits: Vec<(usize, u32, String)> = Vec::new();

    for block in &kernel.blocks {
      let mut gmem_regs: HashMap<&str, usize> = HashMap::new();
      for &p in &block.preds {
        if p < block.id {
          for (&r, &l) in &out_states[p] {
            gmem_regs.entry(r).or_insert(l);
          }
        }
      }

      for inst in &kernel.instructions[block.inst_range.clone()] {
        if inst.opcode == "ld" && inst.state_space == StateSpace::Global {
          for r in inst.dst_regs() {
            gmem_regs.insert(r, inst.line);
          }
          continue;
        }
        if inst.opcode == "mov" {
          if let (Some(dst), Some(src)) = (inst.operands.first(), inst.operands.get(1)) {
            let src_line = src.regs().into_iter().find_map(|r| gmem_regs.get(r).copied());
            if let Some(l) = src_line {
              for r in dst.regs() {
                gmem_regs.insert(r, l);
              }
              continue;
            }
          }
        }
        if inst.opcode == "st" && inst.state_space == StateSpace::Shared {
          if let Some(val_op) = inst.operands.get(1) {
            if val_op.regs().into_iter().any(|r| gmem_regs.contains_key(r)) {
              hits.push((inst.line, inst.loop_depth, inst.format_short()));
            }
          }
          continue;
        }
        for r in inst.dst_regs() {
          gmem_regs.remove(r);
        }
      }
      out_states[block.id] = gmem_regs;
    }

    let in_loop_hits: Vec<_> = hits.iter().filter(|h| h.1 >= 1).collect();
    if !in_loop_hits.is_empty() || hits.len() >= 4 {
      let first = in_loop_hits.first().copied().unwrap_or(&hits[0]);
      let async_hw = if ctx.arch.has_tma() {
        "TMA (cp.async.bulk.tensor) or cp.async.cg.shared.global"
      } else {
        "cp.async.cg.shared.global"
      };
      return vec![Finding {
        rule_id: self.id(),
        severity: Severity::Reject,
        kernel: kernel.name.to_string(),
        line: first.0,
        loop_depth: first.1,
        instruction: first.2.clone(),
        count: if in_loop_hits.is_empty() { hits.len() } else { in_loop_hits.len() },
        why_slow: format!(
          "Manual ld.global -> reg -> st.shared staging routes tile bytes through the register file, doubling register pressure and preventing async overlap via {}.",
          async_hw
        ),
        mgpu_fix: "Replace manual smem[...] = gmem[...] copies with plgpu.copy_gmem_to_smem + plgpu.Barrier so Mosaic emits hardware TMA/cp.async transfers.".into(),
      }];
    }
    Vec::new()
  }
}

pub struct CpAsyncL1PollutionRule;

impl Rule for CpAsyncL1PollutionRule {
  fn id(&self) -> &'static str {
    "cp-async-l1-pollution"
  }
  fn summary(&self) -> &'static str {
    "Flags cp.async.ca on 16-byte global-to-shared copies that should use .cg to bypass L1"
  }
  fn default_severity(&self) -> Severity {
    Severity::Warn
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    let bad: Vec<&Instruction<'_>> = kernel
      .instructions
      .iter()
      .filter(|i| {
        i.is_cp_async()
          && i.has_exact_mod("ca")
          && i.operands.get(2).and_then(|o| o.as_i64()) == Some(16)
      })
      .collect();

    if bad.is_empty() {
      return Vec::new();
    }
    let in_loop: Vec<&Instruction<'_>> = bad.iter().copied().filter(|i| i.loop_depth >= 1).collect();
    let (sev, first, count) = if let Some(&hit) = in_loop.first() {
      (Severity::Reject, hit, in_loop.len())
    } else {
      (Severity::Warn, bad[0], bad.len())
    };
    vec![Finding {
      rule_id: self.id(),
      severity: sev,
      kernel: kernel.name.to_string(),
      line: first.line,
      loop_depth: first.loop_depth,
      instruction: first.format_short(),
      count,
      why_slow: "cp.async.ca on 16-byte tiles caches streaming SMEM loads into L1, thrashing L1 capacity and reducing usable cache bandwidth; .cg bypasses L1 directly to L2.".into(),
      mgpu_fix: "Ensure 16-byte tile alignment and emit cp.async.cg.shared.global (or use TMA plgpu.copy_gmem_to_smem on sm_90+).".into(),
    }]
  }
}

pub struct SerializingAtomicsRule;

impl Rule for SerializingAtomicsRule {
  fn id(&self) -> &'static str {
    "serializing-atomics-in-loop"
  }
  fn summary(&self) -> &'static str {
    "Rejects global or shared atomics executed inside inner loops"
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
          && ((i.opcode == "atom"
            && matches!(i.state_space, StateSpace::Global | StateSpace::Shared | StateSpace::Generic))
            || (i.opcode == "red" && (i.has_mod("acq_rel") || i.has_mod("sys"))))
      })
      .collect();

    if let Some(first) = bad.first() {
      return vec![Finding {
        rule_id: self.id(),
        severity: Severity::Reject,
        kernel: kernel.name.to_string(),
        line: first.line,
        loop_depth: first.loop_depth,
        instruction: first.format_short(),
        count: bad.len(),
        why_slow: "Atomics inside a loop serialize contending threads on L2/SMEM banks and stall memory pipelines every iteration.".into(),
        mgpu_fix: "Accumulate partial results in registers inside the loop, warp/CTA reduce once, and emit a single atomic or store in the epilogue.".into(),
      }];
    }
    Vec::new()
  }
}

pub struct GenericAddrSpaceRule;

impl Rule for GenericAddrSpaceRule {
  fn id(&self) -> &'static str {
    "generic-addr-space-in-loop"
  }
  fn summary(&self) -> &'static str {
    "Flags generic-address-space ld/st inside loops lacking explicit .global/.shared qualifier"
  }
  fn default_severity(&self) -> Severity {
    Severity::Warn
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    let bad: Vec<&Instruction<'_>> = kernel
      .instructions
      .iter()
      .filter(|i| {
        i.loop_depth >= 1
          && matches!(i.opcode, "ld" | "st")
          && i.state_space == StateSpace::Generic
          && !i.has_mod("async")
      })
      .collect();

    if let Some(first) = bad.first() {
      let sev = if bad.len() >= 4 { Severity::Reject } else { Severity::Warn };
      return vec![Finding {
        rule_id: self.id(),
        severity: sev,
        kernel: kernel.name.to_string(),
        line: first.line,
        loop_depth: first.loop_depth,
        instruction: first.format_short(),
        count: bad.len(),
        why_slow: "Generic-address-space ld/st requires dynamic aperture checks (global vs shared vs local) and blocks ptxas alias analysis and vectorization.".into(),
        mgpu_fix: "Preserve explicit plgpu.SMEM / plgpu.GMEM memory spaces on refs rather than erasing pointer address spaces across helper boundaries.".into(),
      }];
    }
    Vec::new()
  }
}
