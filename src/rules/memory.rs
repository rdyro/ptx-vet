use crate::ir::{Instruction, KernelIr, StateSpace};
use crate::rules::pipeline::{innermost_compute_loop, is_in_outer_loop_only};
use crate::rules::{ArchContext, Finding, Rule, RuleTier, Severity};

fn effective_smem_bytes(kernel: &KernelIr<'_>) -> u64 {
  kernel
    .shared_bytes
    .max(kernel.shared_decls.iter().fold(0u64, |acc, d| acc.saturating_add(d.bytes)))
}

fn is_small_reduction_meta(kernel: &KernelIr<'_>, count: usize) -> bool {
  let eff_smem = effective_smem_bytes(kernel);
  !kernel.caps.has_any_tensor_core()
    && eff_smem > 0
    && eff_smem <= 8192
    && count <= 2
    && kernel.instructions.iter().any(|i| i.opcode == "shfl" && i.has_mod("sync"))
}

pub struct LocalMemSpillRule;

impl Rule for LocalMemSpillRule {
  fn id(&self) -> &str {
    "local-mem-spill"
  }
  fn summary(&self) -> &str {
    "Rejects .local allocations and ld.local/st.local register spills"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }
  fn is_memory_or_pipeline(&self) -> bool {
    true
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
    let likely_stack_arr = local_bytes > 0 && local_bytes <= 32 && kernel.max_live_32bit_regs < 200;
    let why_slow = if likely_stack_arr {
      format!(
        "Local memory access detected ({} bytes declared, {} ld/st.local ops, {} peak live / {} virtual 32-bit regs; likely a dynamically indexed stack array rather than a register spill). \
         Local memory traffic goes through L1/L2/DRAM at hundreds of cycles latency.",
        local_bytes, local_ops.len(), kernel.max_live_32bit_regs, vregs
      )
    } else {
      format!(
        "Local memory spill detected ({} bytes declared, {} ld/st.local ops, {} peak live / {} virtual 32-bit regs). \
         Local memory traffic goes through L1/L2/DRAM at hundreds of cycles latency and destroys register-bound throughput.",
        local_bytes, local_ops.len(), kernel.max_live_32bit_regs, vregs
      )
    };
    let mgpu_fix = if likely_stack_arr {
      "Replace dynamically indexed local arrays with compile-time unrolled indices, selp/register muxing, or SMEM staging."
    } else {
      "Shrink per-thread register tiles or accumulator shape, reduce max_concurrent_steps, or keep staged tensors in SMEM/TMEM instead of live register arrays."
    };
    vec![Finding {
      rule_id: self.id().into(),
      severity: Severity::Reject,
      kernel: kernel.name.to_string(),
      line,
      loop_depth,
      instruction: snippet,
      count: local_ops.len().max(kernel.local_decls.len()),
      why_slow,
      mgpu_fix: mgpu_fix.into(),
    }]
  }
}

pub struct NarrowSmemStoreRule;

impl Rule for NarrowSmemStoreRule {
  fn id(&self) -> &str {
    "narrow-smem-store"
  }
  fn summary(&self) -> &str {
    "Flags narrow scalar st.shared stores in loops instead of stmatrix or vectorized stores"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }
  fn is_memory_or_pipeline(&self) -> bool {
    true
  }

  fn check(&self, kernel: &KernelIr<'_>, ctx: &ArchContext) -> Vec<Finding> {
    let is_narrow = |i: &&Instruction<'_>| {
      i.opcode == "st"
        && i.state_space == StateSpace::Shared
        && !i.has_mod("async")
        && !i.has_mod("bulk")
        && !i.has_mod("release")
        && !i.has_mod("relaxed")
        && !i.has_mod("volatile")
        && i.transfer_bits() <= 32
    };

    let loop_threshold = if kernel.caps.has_stmatrix { 4 } else { 2 };
    let target_hint = if ctx.arch.has_stmatrix() {
      "stmatrix.sync.aligned or st.shared.v4.b32"
    } else {
      "st.shared.v4.b32 / st.shared.v2.b32"
    };

    let mut best_warn: Option<(&Instruction<'_>, usize, bool)> = None;
    for lp in &kernel.loops {
      if lp.is_mbarrier_spin {
        continue;
      }
      let is_outer = lp.has_nested_compute;
      let mut unpred_narrow: Vec<&Instruction<'_>> = Vec::new();
      for &bid in &lp.body {
        if kernel.blocks[bid].loop_depth != lp.depth {
          continue;
        }
        for inst in &kernel.instructions[kernel.blocks[bid].inst_range.clone()] {
          if is_narrow(&inst) && inst.predicate.is_none() {
            unpred_narrow.push(inst);
          }
        }
      }
      let thresh = if is_outer { 4 } else { loop_threshold };
      if unpred_narrow.len() >= thresh {
        let first = unpred_narrow[0];
        let is_small_meta = is_small_reduction_meta(kernel, unpred_narrow.len());
        if !is_outer && !is_small_meta {
          return vec![Finding {
            rule_id: self.id().into(),
            severity: Severity::Reject,
            kernel: kernel.name.to_string(),
            line: first.line,
            loop_depth: first.loop_depth,
            instruction: first.format_short(),
            count: unpred_narrow.len(),
            why_slow: format!(
              "Narrow {}-bit shared-memory store inside loop wastes 4x LSU issue slots and frequently triggers SMEM bank conflicts instead of {}.",
              first.transfer_bits(), target_hint
            ),
            mgpu_fix: "Attach plgpu.TilingTransform + plgpu.SwizzleTransform to the SMEM ref and match producer register fragment layout so Mosaic lowers to stmatrix or 128-bit st.shared.v4.".into(),
          }];
        }
        if best_warn.is_none() {
          best_warn = Some((first, unpred_narrow.len(), is_outer));
        }
      }
    }

    if let Some((first, count, is_outer)) = best_warn {
      let loc = if is_outer { "outer loop" } else { "loop" };
      return vec![Finding {
        rule_id: self.id().into(),
        severity: Severity::Warn,
        kernel: kernel.name.to_string(),
        line: first.line,
        loop_depth: first.loop_depth,
        instruction: first.format_short(),
        count,
        why_slow: format!(
          "Narrow {}-bit shared-memory store inside {loc} wastes 4x LSU issue slots and frequently triggers SMEM bank conflicts instead of {}.",
          first.transfer_bits(), target_hint
        ),
        mgpu_fix: "Attach plgpu.TilingTransform + plgpu.SwizzleTransform to the SMEM ref and match producer register fragment layout so Mosaic lowers to stmatrix or 128-bit st.shared.v4.".into(),
      }];
    }

    if !kernel.caps.has_stmatrix {
      let unrolled: Vec<&Instruction<'_>> =
        kernel.instructions.iter().filter(|i| is_narrow(i) && i.predicate.is_none()).collect();
      if unrolled.len() >= 8 {
        let first = unrolled[0];
        return vec![Finding {
          rule_id: self.id().into(),
          severity: Severity::Warn,
          kernel: kernel.name.to_string(),
          line: first.line,
          loop_depth: first.loop_depth,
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
  fn id(&self) -> &str {
    "narrow-gmem-in-loop"
  }
  fn summary(&self) -> &str {
    "Rejects unvectorized scalar ld.global/st.global inside loops"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }
  fn is_memory_or_pipeline(&self) -> bool {
    true
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    let is_excluded = |i: &Instruction<'_>| {
      i.has_mod("acquire")
        || i.has_mod("release")
        || i.has_mod("relaxed")
        || i.has_mod("volatile")
        || i.has_mod("bulk")
    };

    let has_vec128_gmem_loop = kernel.instructions.iter().any(|i| {
      i.loop_depth >= 1
        && matches!(i.opcode, "ld" | "st")
        && i.state_space == StateSpace::Global
        && i.transfer_bits() >= 128
        && !is_excluded(i)
    });

    let mut best_warn: Option<(&Instruction<'_>, usize)> = None;
    for lp in &kernel.loops {
      if lp.is_mbarrier_spin {
        continue;
      }
      let is_outer = lp.has_nested_compute;
      let mut scalar: Vec<&Instruction<'_>> = Vec::new();
      let mut lp_has_wide = false;
      let mut lp_inst_count = 0usize;
      for &bid in &lp.body {
        if kernel.blocks[bid].loop_depth != lp.depth {
          continue;
        }
        let range = kernel.blocks[bid].inst_range.clone();
        lp_inst_count += range.len();
        for inst in &kernel.instructions[range] {
          if matches!(inst.opcode, "ld" | "st") && inst.state_space == StateSpace::Global && !is_excluded(inst) {
            let bits = inst.transfer_bits();
            if bits >= 128 {
              lp_has_wide = true;
            } else if bits <= 32 {
              scalar.push(inst);
            }
          }
        }
      }
      if scalar.is_empty() {
        continue;
      }
      if is_outer {
        if scalar.len() >= 4 && best_warn.is_none() {
          best_warn = Some((scalar[0], scalar.len()));
        }
        continue;
      }
      // Dedicated small top-level scalar remainder tail loop (e.g. N % 16) paired with a wide vectorized main loop.
      if lp.depth == 1 && has_vec128_gmem_loop && !lp_has_wide && scalar.len() <= 3 && lp_inst_count <= 24 {
        continue;
      }
      // Single guarded scalar fallback or per-row metadata flag inside a loop already dominated by 128-bit+ global ops.
      if lp_has_wide && scalar.len() == 1 {
        continue;
      }
      if has_vec128_gmem_loop && scalar.len() <= 2 {
        if best_warn.is_none() {
          best_warn = Some((scalar[0], scalar.len()));
        }
        continue;
      }
      if scalar.len() >= 2 || (scalar.len() == 1 && !kernel.caps.has_tma && !kernel.caps.has_cp_async) {
        let first = scalar[0];
        let is_small_meta =
          is_small_reduction_meta(kernel, scalar.len()) && scalar.iter().all(|i| i.transfer_bits() == 32);
        if is_small_meta {
          if best_warn.is_none() {
            best_warn = Some((first, scalar.len()));
          }
          continue;
        }
        return vec![Finding {
          rule_id: self.id().into(),
          severity: Severity::Reject,
          kernel: kernel.name.to_string(),
          line: first.line,
          loop_depth: first.loop_depth,
          instruction: first.format_short(),
          count: scalar.len(),
          why_slow: format!(
            "Unvectorized {}-bit global memory access inside loop multiplies LSU instruction issue by 4x and risks 32B sector waste if misaligned.",
            first.transfer_bits()
          ),
          mgpu_fix: "Keep inner slice dimension contiguous and 16-byte aligned for ld/st.global.v4.b32, or stage tiles via plgpu.copy_gmem_to_smem (TMA).".into(),
        }];
      }
    }

    if let Some((first, count)) = best_warn {
      return vec![Finding {
        rule_id: self.id().into(),
        severity: Severity::Warn,
        kernel: kernel.name.to_string(),
        line: first.line,
        loop_depth: first.loop_depth,
        instruction: first.format_short(),
        count,
        why_slow: format!(
          "Unvectorized {}-bit global memory access inside an outer or tail loop (kernel also has wide/nested loops).",
          first.transfer_bits()
        ),
        mgpu_fix: "Vectorize inner slices to 128-bit .v4.b32 where aligned, or ignore if this is a bounded scalar tail/metadata loop.".into(),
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
            && !is_excluded(i)
        })
        .collect();
      if b64_loop.len() >= 4 {
        let first = b64_loop[0];
        return vec![Finding {
          rule_id: self.id().into(),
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
  fn id(&self) -> &str {
    "manual-gmem-to-smem-staging"
  }
  fn summary(&self) -> &str {
    "Rejects ld.global -> reg -> st.shared staging chains instead of cp.async or TMA"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }
  fn min_sm(&self) -> u32 {
    80
  }
  fn is_memory_or_pipeline(&self) -> bool {
    true
  }

  fn check(&self, kernel: &KernelIr<'_>, ctx: &ArchContext) -> Vec<Finding> {
    if !ctx.arch.has_cp_async() || kernel.scoped_regs.num_regs == 0 {
      return Vec::new();
    }
    let has_gmem_ld = kernel
      .instructions
      .iter()
      .any(|i| i.opcode == "ld" && i.state_space == StateSpace::Global);
    let has_smem_st = kernel
      .instructions
      .iter()
      .any(|i| (i.opcode == "st" && i.state_space == StateSpace::Shared) || i.opcode == "stmatrix");
    if !has_gmem_ld || !has_smem_st {
      return Vec::new();
    }

    let num_regs = kernel.scoped_regs.num_regs;
    let words = num_regs.div_ceil(64);
    let nb = kernel.blocks.len();

    // Pre-encode per-instruction transfers once (zero HashMap lookups during fixed-point).
    #[derive(Clone, Copy)]
    enum StepKind {
      Noop,
      SetDst,
      Copy { clear_if_clean: bool },
      ClearDst,
    }
    #[derive(Clone, Copy)]
    struct EncInst {
      kind: StepKind,
      src_start: u32,
      src_end: u32,
      dst_start: u32,
      dst_end: u32,
    }
    let mut enc: Vec<EncInst> = Vec::with_capacity(kernel.instructions.len());
    let mut src_pool: Vec<u32> = Vec::new();
    let mut dst_pool: Vec<u32> = Vec::new();
    for (idx, inst) in kernel.instructions.iter().enumerate() {
      let sc = kernel.inst_scopes[idx];
      let src_start = src_pool.len() as u32;
      let dst_start = dst_pool.len() as u32;
      let kind = if inst.opcode == "ld" && inst.state_space == StateSpace::Global {
        inst.for_each_dst_reg(|r| {
          if let Some(id) = kernel.scoped_regs.lookup(r, sc) {
            dst_pool.push(id as u32);
          }
        });
        StepKind::SetDst
      } else if inst.opcode == "mov" {
        if let (Some(dst), Some(src)) = (inst.operands.first(), inst.operands.get(1)) {
          src.for_each_reg(|r| {
            if let Some(id) = kernel.scoped_regs.lookup(r, sc) {
              src_pool.push(id as u32);
            }
          });
          dst.for_each_reg(|r| {
            if let Some(id) = kernel.scoped_regs.lookup(r, sc) {
              dst_pool.push(id as u32);
            }
          });
        }
        StepKind::Copy { clear_if_clean: inst.predicate.is_none() }
      } else if inst.opcode == "selp" {
        for oi in [1usize, 2usize] {
          if let Some(op) = inst.operands.get(oi) {
            op.for_each_reg(|r| {
              if let Some(id) = kernel.scoped_regs.lookup(r, sc) {
                src_pool.push(id as u32);
              }
            });
          }
        }
        inst.for_each_dst_reg(|r| {
          if let Some(id) = kernel.scoped_regs.lookup(r, sc) {
            dst_pool.push(id as u32);
          }
        });
        StepKind::Copy { clear_if_clean: inst.predicate.is_none() }
      } else if inst.predicate.is_none() {
        inst.for_each_dst_reg(|r| {
          if let Some(id) = kernel.scoped_regs.lookup(r, sc) {
            dst_pool.push(id as u32);
          }
        });
        if dst_pool.len() as u32 > dst_start {
          StepKind::ClearDst
        } else {
          StepKind::Noop
        }
      } else {
        StepKind::Noop
      };
      enc.push(EncInst {
        kind,
        src_start,
        src_end: src_pool.len() as u32,
        dst_start,
        dst_end: dst_pool.len() as u32,
      });
    }

    let step_enc = |e: &EncInst, tainted: &mut [u64]| match e.kind {
      StepKind::Noop => {}
      StepKind::SetDst => {
        for &d in &dst_pool[e.dst_start as usize..e.dst_end as usize] {
          let id = d as usize;
          tainted[id / 64] |= 1u64 << (id % 64);
        }
      }
      StepKind::ClearDst => {
        for &d in &dst_pool[e.dst_start as usize..e.dst_end as usize] {
          let id = d as usize;
          tainted[id / 64] &= !(1u64 << (id % 64));
        }
      }
      StepKind::Copy { clear_if_clean } => {
        let src_taint = src_pool[e.src_start as usize..e.src_end as usize]
          .iter()
          .any(|&s| (tainted[(s as usize) / 64] & (1u64 << ((s as usize) % 64))) != 0);
        if src_taint {
          for &d in &dst_pool[e.dst_start as usize..e.dst_end as usize] {
            let id = d as usize;
            tainted[id / 64] |= 1u64 << (id % 64);
          }
        } else if clear_if_clean {
          for &d in &dst_pool[e.dst_start as usize..e.dst_end as usize] {
            let id = d as usize;
            tainted[id / 64] &= !(1u64 << (id % 64));
          }
        }
      }
    };

    let mut out_bits = vec![0u64; nb * words];
    let mut cur = vec![0u64; words];
    let mut dirty = vec![true; nb];
    let max_iters = nb.saturating_mul(2).max(32);
    let mut iter = 0usize;
    while iter < max_iters {
      let mut any_changed = false;
      iter += 1;
      for &bid in &kernel.rpo {
        if !dirty[bid] {
          continue;
        }
        dirty[bid] = false;
        cur.fill(0);
        for &p in &kernel.blocks[bid].preds {
          let prow = p * words;
          for w in 0..words {
            cur[w] |= out_bits[prow + w];
          }
        }
        for e in &enc[kernel.blocks[bid].inst_range.clone()] {
          step_enc(e, &mut cur);
        }
        let row = bid * words;
        let mut blk_changed = false;
        for w in 0..words {
          if cur[w] != out_bits[row + w] {
            out_bits[row + w] = cur[w];
            blk_changed = true;
          }
        }
        if blk_changed {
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

    let mut hits: Vec<&Instruction<'_>> = Vec::new();
    for &bid in &kernel.rpo {
      cur.fill(0);
      for &p in &kernel.blocks[bid].preds {
        let prow = p * words;
        for w in 0..words {
          cur[w] |= out_bits[prow + w];
        }
      }
      for idx in kernel.blocks[bid].inst_range.clone() {
        let inst = &kernel.instructions[idx];
        let sc = kernel.inst_scopes[idx];
        let is_smem_sink =
          (inst.opcode == "st" && inst.state_space == StateSpace::Shared) || inst.opcode == "stmatrix";
        if is_smem_sink {
          if let Some(val_op) = inst.operands.get(1) {
            let mut hit = false;
            val_op.for_each_reg(|r| {
              if let Some(id) = kernel.scoped_regs.lookup(r, sc) {
                if (cur[id / 64] & (1u64 << (id % 64))) != 0 {
                  hit = true;
                }
              }
            });
            if hit {
              hits.push(inst);
            }
          }
        } else {
          step_enc(&enc[idx], &mut cur);
        }
      }
    }

    let in_loop_hits: Vec<&Instruction<'_>> = hits.iter().copied().filter(|h| h.loop_depth >= 1).collect();
    let prologue_hits: Vec<&Instruction<'_>> = hits.iter().copied().filter(|h| h.loop_depth == 0).collect();
    // Allow a single predicated narrow (<=64-bit) GMEM->SMEM broadcast (e.g. tile_id / seqlen)
    // in an outer persistent loop when the kernel already uses TMA or cp.async for tiles.
    let only_outer_scalar_broadcast = in_loop_hits.len() == 1
      && (kernel.caps.has_tma || kernel.caps.has_cp_async)
      && in_loop_hits[0].predicate.is_some()
      && in_loop_hits[0].transfer_bits() <= 64
      && is_in_outer_loop_only(kernel, in_loop_hits[0]);
    let offenders = if !in_loop_hits.is_empty() && !only_outer_scalar_broadcast {
      Some(&in_loop_hits)
    } else if prologue_hits.len() >= 4 {
      Some(&prologue_hits)
    } else {
      None
    };
    if let Some(offenders) = offenders {
      let first = offenders[0];
      let is_small_meta =
        is_small_reduction_meta(kernel, offenders.len()) && offenders.iter().all(|h| h.transfer_bits() <= 32);
      let sev = if is_small_meta { Severity::Warn } else { Severity::Reject };
      let async_hw = if ctx.arch.has_tma() {
        "TMA (cp.async.bulk.tensor) or cp.async.cg.shared.global"
      } else {
        "cp.async.cg.shared.global"
      };
      return vec![Finding {
        rule_id: self.id().into(),
        severity: sev,
        kernel: kernel.name.to_string(),
        line: first.line,
        loop_depth: first.loop_depth,
        instruction: first.format_short(),
        count: offenders.len(),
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
  fn id(&self) -> &str {
    "cp-async-l1-pollution"
  }
  fn summary(&self) -> &str {
    "Flags cp.async.ca on 16-byte global-to-shared copies that should use .cg to bypass L1"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }
  fn min_sm(&self) -> u32 {
    80
  }
  fn is_memory_or_pipeline(&self) -> bool {
    true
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
      rule_id: self.id().into(),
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
  fn id(&self) -> &str {
    "serializing-atomics-in-loop"
  }
  fn summary(&self) -> &str {
    "Rejects global or shared atomics executed inside inner loops"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }
  fn is_memory_or_pipeline(&self) -> bool {
    true
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    let is_mem_atomic = |i: &&Instruction<'_>| {
      i.loop_depth >= 1
        && matches!(i.opcode, "atom" | "red")
        && !(i.opcode == "red" && i.has_mod("async"))
        && matches!(i.state_space, StateSpace::Global | StateSpace::Shared | StateSpace::Generic)
    };
    let bad: Vec<&Instruction<'_>> = kernel.instructions.iter().filter(is_mem_atomic).collect();

    if let Some(first) = bad.first() {
      let is_leader_branched = |inst: &&Instruction<'_>, lp: &crate::ir::NaturalLoop| {
        let preds = &kernel.blocks[inst.block_id].preds;
        inst.predicate.is_some()
          || (inst.block_id != lp.header
            && !preds.is_empty()
            && preds.iter().all(|&p| {
              lp.body.contains(&p)
                && kernel.blocks[p].loop_depth == lp.depth
                && kernel.blocks[p].succs.iter().filter(|s| lp.body.contains(s)).count() >= 2
            }))
      };
      // Downgrade tile-scheduler atomics (predicated OR conditionally branched), Split-K epilogue
      // reductions in outer loops, and single-leader fire-and-forget inter-SM barrier arrivals
      // (`if (tid == 0) red.release.gpu.global.add.s32`).
      let is_downgradable_atomic = |inst: &&Instruction<'_>| {
        let Some(lp) = innermost_compute_loop(kernel, inst.block_id) else {
          return false;
        };
        if lp.has_nested_compute && (inst.opcode == "red" || is_leader_branched(inst, lp)) {
          return true;
        }
        inst.opcode == "red"
          && inst.state_space == StateSpace::Global
          && (inst.has_exact_mod("release") || inst.has_exact_mod("acq_rel"))
          && (inst.has_exact_mod("gpu") || inst.has_exact_mod("sys") || inst.has_exact_mod("cluster"))
          && inst.dtype.is_some_and(crate::ir::DataType::is_int)
          && is_leader_branched(inst, lp)
      };
      let all_relaxed_red = bad.iter().all(|i| {
        i.opcode == "red"
          && !i.has_mod("acq_rel")
          && !i.has_mod("release")
          && !i.has_mod("acquire")
          && !i.has_mod("sys")
      });
      let sev = if bad.iter().all(is_downgradable_atomic) || (all_relaxed_red && bad.len() < 4) {
        Severity::Warn
      } else {
        Severity::Reject
      };
      let first = if sev == Severity::Reject {
        bad.iter().copied().find(|i| !is_downgradable_atomic(i)).unwrap_or(first)
      } else {
        first
      };
      return vec![Finding {
        rule_id: self.id().into(),
        severity: sev,
        kernel: kernel.name.to_string(),
        line: first.line,
        loop_depth: first.loop_depth,
        instruction: first.format_short(),
        count: bad.len(),
        why_slow: "Atomics or global/shared reductions inside a loop serialize contending threads on L2/SMEM banks and stall memory pipelines every iteration.".into(),
        mgpu_fix: "Accumulate partial results in registers inside the loop, warp/CTA reduce once, and emit a single plgpu.atomic_add or store in the epilogue.".into(),
      }];
    }
    Vec::new()
  }
}

pub struct GenericAddrSpaceRule;

impl Rule for GenericAddrSpaceRule {
  fn id(&self) -> &str {
    "generic-addr-space-in-loop"
  }
  fn summary(&self) -> &str {
    "Flags generic-address-space ld/st inside loops lacking explicit .global/.shared qualifier"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }
  fn is_memory_or_pipeline(&self) -> bool {
    true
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
        rule_id: self.id().into(),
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

pub struct MissingTmaOnHopperPlusRule;

impl Rule for MissingTmaOnHopperPlusRule {
  fn id(&self) -> &str {
    "missing-tma-on-hopper-plus"
  }
  fn summary(&self) -> &str {
    "Opt-in (strict): flags Tensor Core kernels on sm_90+ streaming from GMEM without TMA"
  }
  fn default_severity(&self) -> Severity {
    Severity::Warn
  }
  fn tier(&self) -> RuleTier {
    RuleTier::Strict
  }
  fn min_sm(&self) -> u32 {
    90
  }

  fn check(&self, kernel: &KernelIr<'_>, ctx: &ArchContext) -> Vec<Finding> {
    if !ctx.arch.has_tma() || !kernel.caps.has_any_tensor_core() || kernel.caps.has_tma_gmem_to_smem {
      return Vec::new();
    }
    let loop_gmem: Vec<&Instruction<'_>> = kernel
      .instructions
      .iter()
      .filter(|i| {
        i.loop_depth >= 1
          && (i.is_cp_async() || (i.opcode == "ld" && i.state_space == StateSpace::Global))
      })
      .collect();
    if let Some(first) = loop_gmem.first() {
      return vec![Finding {
        rule_id: self.id().into(),
        severity: Severity::Warn,
        kernel: kernel.name.to_string(),
        line: first.line,
        loop_depth: first.loop_depth,
        instruction: first.format_short(),
        count: loop_gmem.len(),
        why_slow: format!(
          "Tensor Core kernel targeting {} ({}) streams global tiles inside loops without TMA (cp.async.bulk.tensor), burning thread address-gen and issue slots.",
          ctx.arch.label(),
          ctx.arch.gen().as_str()
        ),
        mgpu_fix: "Stage matrix tiles via plgpu.copy_gmem_to_smem or plgpu.emit_pipeline to offload address generation, bounds checks, and swizzling to hardware TMA.".into(),
      }];
    }
    Vec::new()
  }
}

/// Warns when wide 256-bit (`.v8`) or dense streaming global loads inside a loop omit L1-bypass/evict hints.
pub struct StreamingGmemL1PolicyRule;

impl Rule for StreamingGmemL1PolicyRule {
  fn id(&self) -> &str {
    "streaming-gmem-l1-policy"
  }
  fn summary(&self) -> &str {
    "Warns when wide 256-bit (.v8) or dense TC streaming ld.global loops lack L1 bypass/evict hints (.L1::no_allocate/.cs/.cg)"
  }
  fn default_severity(&self) -> Severity {
    Severity::Warn
  }
  fn tier(&self) -> RuleTier {
    RuleTier::Core
  }
  fn min_sm(&self) -> u32 {
    80
  }
  fn is_memory_or_pipeline(&self) -> bool {
    true
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    let eff_smem = effective_smem_bytes(kernel);
    if !kernel.caps.has_any_tensor_core() && eff_smem < 16384 {
      return Vec::new();
    }
    let has_streaming_hint = |i: &Instruction<'_>| {
      i.has_exact_mod("cs")
        || i.has_exact_mod("lu")
        || i.has_exact_mod("cg")
        || i.has_mod("L1::no_allocate")
        || i.has_mod("L1::evict_first")
    };

    for lp in &kernel.loops {
      if lp.is_mbarrier_spin || lp.has_nested_compute {
        continue;
      }
      let mut wide_no_hint: Vec<&Instruction<'_>> = Vec::new();
      let mut v8_no_hint: Vec<&Instruction<'_>> = Vec::new();
      let mut any_hinted = false;
      for &bid in &lp.body {
        if kernel.blocks[bid].loop_depth != lp.depth {
          continue;
        }
        for inst in &kernel.instructions[kernel.blocks[bid].inst_range.clone()] {
          if inst.opcode == "ld" && inst.state_space == StateSpace::Global && inst.transfer_bits() >= 128 {
            if has_streaming_hint(inst) {
              any_hinted = true;
            } else if kernel.caps.has_any_tensor_core() || eff_smem >= 16384 {
              wide_no_hint.push(inst);
              if inst.transfer_bits() >= 256 {
                v8_no_hint.push(inst);
              }
            }
          }
        }
      }
      if any_hinted {
        continue;
      }
      let offenders = if !v8_no_hint.is_empty() {
        Some(&v8_no_hint)
      } else if kernel.caps.has_any_tensor_core() && wide_no_hint.len() >= 4 {
        Some(&wide_no_hint)
      } else {
        None
      };
      if let Some(off) = offenders {
        let first = off[0];
        return vec![Finding {
          rule_id: self.id().into(),
          severity: Severity::Warn,
          kernel: kernel.name.to_string(),
          line: first.line,
          loop_depth: first.loop_depth,
          instruction: first.format_short(),
          count: off.len(),
          why_slow: format!(
            "Streaming {}-bit global load inside loop allocates into L1 by default; on large non-reused streams (e.g. long-context KV caches) L1 allocation thrashes cache capacity and costs bandwidth.",
            first.transfer_bits()
          ),
          mgpu_fix: "Add .L1::no_allocate (optionally .L2::256B) or .cs/.cg on streaming global loads (or use cp.async.cg / TMA) when data is not reused in L1.".into(),
        }];
      }
    }
    Vec::new()
  }
}
