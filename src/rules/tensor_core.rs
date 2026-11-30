use std::collections::{BTreeSet, HashSet, VecDeque};

use crate::ir::{BasicBlock, DataType, GpuGen, Instruction, KernelIr, Operand, StateSpace};
use crate::rules::pipeline::is_in_outer_loop_only;
use crate::rules::{ArchContext, Finding, Rule, RuleTier, Severity};

pub struct ScalarSmemForMmaRule;

impl Rule for ScalarSmemForMmaRule {
  fn id(&self) -> &str {
    "scalar-smem-for-mma"
  }
  fn summary(&self) -> &str {
    "Rejects scalar ld.shared in Tensor Core kernels instead of ldmatrix or WGMMA descriptors"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    if !kernel.caps.has_any_tensor_core() {
      return Vec::new();
    }

    let is_narrow_smem_ld = |i: &&Instruction<'_>| {
      i.opcode == "ld"
        && i.state_space == StateSpace::Shared
        && i.transfer_bits() <= 32
        && !i.has_mod("volatile")
        && !i.has_mod("acquire")
        && !i.has_mod("relaxed")
    };

    let has_wide_smem_ld = kernel
      .instructions
      .iter()
      .any(|i| i.opcode == "ld" && i.state_space == StateSpace::Shared && i.transfer_bits() >= 128);
    let uses_fast_feed =
      kernel.caps.has_ldmatrix || kernel.caps.has_wgmma || kernel.caps.has_tcgen05 || has_wide_smem_ld;

    // Evaluate per-loop so independent loops or persistent outer metadata loads do not sum globally.
    let mut best_warn: Option<(&Instruction<'_>, usize, String, String)> = None;
    for lp in &kernel.loops {
      if lp.is_mbarrier_spin {
        continue;
      }
      if uses_fast_feed && lp.has_nested_compute {
        continue;
      }
      let mut lp_narrow: Vec<&Instruction<'_>> = Vec::new();
      let mut lp_b8: Vec<&Instruction<'_>> = Vec::new();
      let mut lp_scalar_b16: Vec<&Instruction<'_>> = Vec::new();
      let mut lp_mma_sync = 0usize;
      let mut has_subbyte_cvt = false;
      let mut has_bit_unpack = false;
      let mut has_lop3 = false;
      let mut has_packed_fp16_sub = false;
      let mut has_packed_fp16_fma = false;
      for &bid in &lp.body {
        if kernel.blocks[bid].loop_depth != lp.depth {
          continue;
        }
        for inst in &kernel.instructions[kernel.blocks[bid].inst_range.clone()] {
          if is_narrow_smem_ld(&inst) {
            lp_narrow.push(inst);
            let bits = inst.transfer_bits();
            if bits == 8 {
              lp_b8.push(inst);
            } else if bits == 16 && inst.vec_width == 1 {
              lp_scalar_b16.push(inst);
            }
          } else if inst.opcode == "mma" {
            lp_mma_sync += 1;
          } else if inst.opcode == "cvt" {
            // Check conversion direction (`cvt.<rnd>.<dst>.<src>`): only weight-dequantizing
            // sub-byte/narrow-int -> FP16/BF16/F32 conversions qualify, never output quantization.
            let dst = inst.dtype;
            let src = inst.modifiers().rev().find_map(DataType::parse);
            let is_fp_dst = matches!(
              dst,
              Some(DataType::F16 | DataType::F16x2 | DataType::Bf16 | DataType::Bf16x2 | DataType::F32)
            );
            let is_fp16_dst =
              matches!(dst, Some(DataType::F16 | DataType::F16x2 | DataType::Bf16 | DataType::Bf16x2));
            let is_dequant_src = matches!(
              src,
              Some(
                DataType::E2m1
                  | DataType::E2m1x2
                  | DataType::E2m1x4
                  | DataType::E2m3
                  | DataType::E2m3x2
                  | DataType::E2m3x4
                  | DataType::E3m2
                  | DataType::E3m2x2
                  | DataType::E3m2x4
                  | DataType::E4m3
                  | DataType::E4m3x2
                  | DataType::E4m3x4
                  | DataType::E5m2
                  | DataType::E5m2x2
                  | DataType::E5m2x4
                  | DataType::S2f6x2
                  | DataType::S8
                  | DataType::U8
              )
            );
            let is_u16_dequant = is_fp16_dst && matches!(src, Some(DataType::S16 | DataType::U16));
            has_subbyte_cvt |= (is_fp_dst && is_dequant_src) || is_u16_dequant;
          } else if inst.opcode == "lop3" {
            has_bit_unpack = true;
            has_lop3 = true;
          } else if inst.opcode == "prmt" {
            has_bit_unpack = true;
          } else if matches!(inst.opcode, "xor" | "or")
            && inst.operands.iter().any(|o| o.as_i64().is_some_and(|v| v >= 0x4000_0000))
          {
            // Magic-number packed FP16/BF16 exponent bit-injection (e.g. 0x64086408 / 0x43084308).
            has_bit_unpack = true;
          } else if inst.opcode == "sub"
            && matches!(inst.dtype, Some(DataType::F16x2 | DataType::Bf16x2))
          {
            has_packed_fp16_sub = true;
          } else if inst.opcode == "fma"
            && matches!(inst.dtype, Some(DataType::F16x2 | DataType::Bf16x2))
          {
            has_packed_fp16_fma = true;
          }
        }
      }

      // Warp-level mma.sync kernels on sm_80/89/120 have no SMEM descriptors, so sub-byte/8-bit
      // dequantizing GEMMs legitimately load packed weights via vectorized v2.b8 / b32 (2-8 weights
      // per load) and per-group scales via b16, while 1-byte scalar ld.shared.b8 is always slow.
      let is_quant_mma_dequant = uses_fast_feed
        && lp_mma_sync > 0
        && !kernel.caps.has_wgmma
        && !kernel.caps.has_tcgen05
        && (has_subbyte_cvt
          || (has_bit_unpack && has_packed_fp16_sub)
          || (has_lop3 && has_packed_fp16_fma));

      if is_quant_mma_dequant {
        if lp_b8.len() >= 4 {
          let first = lp_b8[0];
          return vec![Finding {
            rule_id: self.id().into(),
            severity: Severity::Reject,
            kernel: kernel.name.to_string(),
            line: first.line,
            loop_depth: first.loop_depth,
            instruction: first.format_short(),
            count: lp_b8.len(),
            why_slow: "Quantized Tensor Core loop issues 8-bit scalar ld.shared.b8 weight loads, wasting 75% of each 32-bit SMEM bank port and multiplying LSU issue count by 2x-4x.".into(),
            mgpu_fix: "Coalesce packed 4-bit/8-bit SMEM weight reads to >=16-bit/32-bit vector loads (ld.shared.v2.b8 / ld.shared.b32) via lane-aligned column/k-pair layouts or swizzled byte tiles.".into(),
          }];
        }
        if lp_scalar_b16.len() >= 16 && lp_scalar_b16.len() > lp_mma_sync.saturating_mul(2) && best_warn.is_none() {
          best_warn = Some((
            lp_scalar_b16[0],
            lp_scalar_b16.len(),
            format!(
              "Quantized Tensor Core loop issues {} scalar 16-bit ld.shared.b16 loads for {} mma.sync ops (>2x ratio), increasing LSU pressure vs vectorized v2.b16/b32 loads.",
              lp_scalar_b16.len(), lp_mma_sync
            ),
            "Vectorize SMEM weight/scale loads to 32-bit (ld.shared.b32 / v2.b16) or widen tile reuse per load.".into(),
          ));
        }
        continue;
      }

      let thresh = if uses_fast_feed { 6 } else { 2 };
      if lp_narrow.len() >= thresh {
        let first = lp_narrow[0];
        return vec![Finding {
          rule_id: self.id().into(),
          severity: Severity::Reject,
          kernel: kernel.name.to_string(),
          line: first.line,
          loop_depth: first.loop_depth,
          instruction: first.format_short(),
          count: lp_narrow.len(),
          why_slow: format!(
            "Tensor Core kernel issues narrow {}-bit ld.shared loads instead of warp-cooperative ldmatrix.sync.aligned, WGMMA SMEM descriptors, or ld.shared.v4.b32, burning 4x-8x LSU slots and inviting bank conflicts.",
            first.transfer_bits()
          ),
          mgpu_fix: "Add plgpu.TilingTransform + plgpu.SwizzleTransform to SMEM operand allocations so Mosaic feeds MMA directly via ldmatrix or swizzled SMEM descriptors.".into(),
        }];
      }
    }

    let outside_loop: Vec<&Instruction<'_>> =
      kernel.instructions.iter().filter(|i| i.loop_depth == 0 && is_narrow_smem_ld(i)).collect();
    if !uses_fast_feed && outside_loop.len() >= 4 {
      let first = outside_loop[0];
      return vec![Finding {
        rule_id: self.id().into(),
        severity: Severity::Reject,
        kernel: kernel.name.to_string(),
        line: first.line,
        loop_depth: first.loop_depth,
        instruction: first.format_short(),
        count: outside_loop.len(),
        why_slow: format!(
          "Tensor Core kernel issues {} narrow {}-bit ld.shared loads instead of warp-cooperative ldmatrix.sync.aligned, WGMMA SMEM descriptors, or ld.shared.v4.b32.",
          outside_loop.len(),
          first.transfer_bits()
        ),
        mgpu_fix: "Add plgpu.TilingTransform + plgpu.SwizzleTransform to SMEM operand allocations so Mosaic feeds MMA directly via ldmatrix or swizzled SMEM descriptors.".into(),
      }];
    }
    if let Some((first, count, why_slow, mgpu_fix)) = best_warn {
      return vec![Finding {
        rule_id: self.id().into(),
        severity: Severity::Warn,
        kernel: kernel.name.to_string(),
        line: first.line,
        loop_depth: first.loop_depth,
        instruction: first.format_short(),
        count,
        why_slow,
        mgpu_fix,
      }];
    }
    if uses_fast_feed && outside_loop.len() >= 8 {
      let first = outside_loop[0];
      return vec![Finding {
        rule_id: self.id().into(),
        severity: Severity::Warn,
        kernel: kernel.name.to_string(),
        line: first.line,
        loop_depth: first.loop_depth,
        instruction: first.format_short(),
        count: outside_loop.len(),
        why_slow: format!(
          "Tensor Core kernel issues {} narrow {}-bit ld.shared loads instead of warp-cooperative ldmatrix.sync.aligned, WGMMA SMEM descriptors, or ld.shared.v4.b32.",
          outside_loop.len(),
          first.transfer_bits()
        ),
        mgpu_fix: "Add plgpu.TilingTransform + plgpu.SwizzleTransform to SMEM operand allocations so Mosaic feeds MMA directly via ldmatrix or swizzled SMEM descriptors.".into(),
      }];
    }
    Vec::new()
  }
}

pub struct HotLoopLayoutRelayoutRule;

impl Rule for HotLoopLayoutRelayoutRule {
  fn id(&self) -> &str {
    "hot-loop-layout-relayout"
  }
  fn summary(&self) -> &str {
    "Rejects dynamic-lane shfl.sync.idx or flags dense prmt.b32 floods inside loops (silent layout relayout)"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    let dynamic_shfl_idx: Vec<&Instruction<'_>> = kernel
      .instructions
      .iter()
      .filter(|i| {
        i.loop_depth >= 1
          && i.opcode == "shfl"
          && i.has_exact_mod("idx")
          && i.operands.get(2).and_then(|o| o.as_i64()).is_none()
      })
      .collect();

    let inner_dynamic: Vec<&Instruction<'_>> = dynamic_shfl_idx
      .iter()
      .copied()
      .filter(|i| !is_in_outer_loop_only(kernel, i))
      .collect();
    if dynamic_shfl_idx.len() >= 2 || (!inner_dynamic.is_empty() && kernel.caps.has_any_tensor_core()) {
      let sev = if inner_dynamic.is_empty() { Severity::Warn } else { Severity::Reject };
      let first = inner_dynamic.first().copied().unwrap_or(dynamic_shfl_idx[0]);
      return vec![Finding {
        rule_id: self.id().into(),
        severity: sev,
        kernel: kernel.name.to_string(),
        line: first.line,
        loop_depth: first.loop_depth,
        instruction: first.format_short(),
        count: dynamic_shfl_idx.len(),
        why_slow: "In-loop dynamic shfl.sync.idx cross-lane permutations indicate an implicit register-layout conversion between producer and consumer, stalling the inner loop on warp shuffle bandwidth.".into(),
        mgpu_fix: "Align fragment layouts explicitly (e.g. plgpu.Layout.WGMMA / WGMMA_ROW) or pass through swizzled SMEM; inspect MOSAIC_GPU_DUMP_CONSTRAINT_SYSTEM=1.".into(),
      }];
    }

    // Scope prmt floods per loop and emit Warn when no dynamic shfl.idx is present,
    // exempting recognized INT4/INT8/FP8 magic-bias dequantization loops.
    let is_magic_dequant_imm = |v: i64| -> bool {
      let u = v as u64 & 0xFFFF_FFFF;
      matches!(
        u,
        0x4B00
          | 0x6400
          | 0x4300
          | 0x4B00_0000
          | 0x6400_6400
          | 0x4300_4300
          | 0x6408_6408
          | 0x4308_4308
          | 0xE480_E480
          | 0xC308_C308
          | 0x8080_8080
      )
    };
    let kernel_has_magic_dequant = kernel.instructions.iter().any(|i| {
      if i.opcode == "prmt" {
        i.operands
          .get(1..=2)
          .is_some_and(|ops| ops.iter().any(|o| o.as_i64().is_some_and(is_magic_dequant_imm)))
      } else {
        matches!(i.opcode, "mov" | "lop3" | "or" | "xor" | "sub" | "add")
          && i.operands.iter().skip(1).any(|o| o.as_i64().is_some_and(is_magic_dequant_imm))
      }
    });
    for lp in &kernel.loops {
      let mut prmts: Vec<&Instruction<'_>> = Vec::new();
      let mut has_lop3_or_bfe = false;
      let mut has_packed_fp_arith = false;
      let mut has_magic_in_loop = false;
      for &bid in &lp.body {
        if kernel.blocks[bid].loop_depth != lp.depth {
          continue;
        }
        for inst in &kernel.instructions[kernel.blocks[bid].inst_range.clone()] {
          if inst.opcode == "prmt" {
            prmts.push(inst);
            // Check only data operands (1..=2), never the byte-selector immediate (operand 3).
            if inst
              .operands
              .get(1..=2)
              .is_some_and(|ops| ops.iter().any(|o| o.as_i64().is_some_and(is_magic_dequant_imm)))
            {
              has_magic_in_loop = true;
            }
          } else if matches!(inst.opcode, "lop3" | "bfe") {
            has_lop3_or_bfe = true;
          } else if matches!(inst.opcode, "sub" | "add" | "fma")
            && matches!(inst.dtype, Some(DataType::F16x2 | DataType::Bf16x2))
          {
            has_packed_fp_arith = true;
          } else if inst.opcode == "sub"
            && inst.dtype == Some(DataType::F32)
            && inst.operands.iter().any(|o| match o {
              Operand::Imm(s) => s.eq_ignore_ascii_case("0f4b000000") || s.eq_ignore_ascii_case("0f4b000080"),
              _ => false,
            })
          {
            has_magic_in_loop = true;
          }
        }
      }
      let is_dequant_loop =
        has_magic_in_loop || (has_packed_fp_arith && (has_lop3_or_bfe || kernel_has_magic_dequant));
      if prmts.len() >= 4 && !is_dequant_loop {
        let first = prmts[0];
        return vec![Finding {
          rule_id: self.id().into(),
          severity: Severity::Warn,
          kernel: kernel.name.to_string(),
          line: first.line,
          loop_depth: first.loop_depth,
          instruction: first.format_short(),
          count: prmts.len(),
          why_slow: format!(
            "{} prmt byte-permute instructions inside one loop signal register packing/unpacking or incompatible sub-word layouts.",
            prmts.len()
          ),
          mgpu_fix: "Keep packed fp16/bf16/fp8 layouts aligned to native MMA operand layouts (or suppress if intentional INT4/FP8 dequantization).".into(),
        }];
      }
    }
    Vec::new()
  }
}

pub struct F32FmaLoopMissedTcRule;

impl Rule for F32FmaLoopMissedTcRule {
  fn id(&self) -> &str {
    "f32-fma-loop-missed-tc"
  }
  fn summary(&self) -> &str {
    "Rejects dense inner-loop floating-point FMA accumulation that missed Tensor Cores"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }
  fn tier(&self) -> RuleTier {
    RuleTier::Ml
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    if kernel.caps.has_any_tensor_core() {
      return Vec::new();
    }

    let is_reg_reg_fp_fma = |inst: &Instruction<'_>| -> Option<(usize, bool)> {
      if !matches!(inst.opcode, "fma" | "mad") {
        return None;
      }
      let (weight, is_16bit) = match inst.dtype {
        Some(DataType::F32) => (1, false),
        Some(DataType::F16 | DataType::Bf16) => (1, true),
        Some(DataType::F32x2) => (2, false),
        Some(DataType::F16x2 | DataType::Bf16x2) => (2, true),
        _ => return None,
      };
      let op_has_reg = |op: &Operand<'_>| {
        let mut found = false;
        op.for_each_reg(|_| found = true);
        found
      };
      let mul_a_is_reg = inst.operands.get(1).is_some_and(op_has_reg);
      let mul_b_is_reg = inst.operands.get(2).is_some_and(op_has_reg);
      if mul_a_is_reg && mul_b_is_reg { Some((weight, is_16bit)) } else { None }
    };

    let mut fma_defs = vec![false; kernel.scoped_regs.num_regs];
    let mut fma_def_list: Vec<usize> = Vec::new();
    for lp in &kernel.loops {
      if lp.is_mbarrier_spin {
        continue;
      }
      // Pass 1: collect all FMA destinations (scoped!) and propagate across `mov` aliases,
      // and detect narrow FP16/BF16/FP8/FP6/FP4/INT8 unpack converts so packed 128-bit loads count actual lanes.
      for &id in &fma_def_list {
        fma_defs[id] = false;
      }
      fma_def_list.clear();
      let mut loop_insts: Vec<(usize, &Instruction<'_>)> = Vec::new();
      let mut min_elem_bits = 32u32;
      let mut bit_unpacked_16 = false;
      let mut has_prmt = false;
      let mut has_lop3 = false;
      let mut has_shr4 = false;
      for &bid in &lp.body {
        if kernel.blocks[bid].loop_depth != lp.depth {
          continue;
        }
        for idx in kernel.blocks[bid].inst_range.clone() {
          let inst = &kernel.instructions[idx];
          let sc = kernel.inst_scopes[idx];
          loop_insts.push((idx, inst));
          if let Some((_, packed16)) = is_reg_reg_fp_fma(inst) {
            if packed16 {
              min_elem_bits = min_elem_bits.min(16);
            }
            inst.for_each_dst_reg(|d| {
              if let Some(id) = kernel.scoped_regs.lookup(d, sc) {
                if !fma_defs[id] {
                  fma_defs[id] = true;
                  fma_def_list.push(id);
                }
              }
            });
          } else if inst.opcode == "cvt" {
            for m in inst.modifiers() {
              if let Some(dt) = DataType::parse(m) {
                let b = match dt {
                  DataType::E2m1 | DataType::E2m1x2 | DataType::E2m1x4 => 4,
                  DataType::E2m3 | DataType::E2m3x2 | DataType::E2m3x4 | DataType::E3m2 | DataType::E3m2x2 | DataType::E3m2x4 | DataType::S2f6x2 => 6,
                  DataType::E4m3 | DataType::E4m3x2 | DataType::E4m3x4 | DataType::E5m2 | DataType::E5m2x2 | DataType::E5m2x4 | DataType::S8 | DataType::U8 => 8,
                  DataType::F16 | DataType::F16x2 | DataType::Bf16 | DataType::Bf16x2 => 16,
                  _ => 32,
                };
                min_elem_bits = min_elem_bits.min(b);
              }
            }
          } else if (inst.opcode == "shl"
            && matches!(inst.dtype, Some(DataType::B32 | DataType::U32 | DataType::S32))
            && inst.operands.get(2).and_then(Operand::as_i64) == Some(16))
            || (inst.opcode == "and"
              && matches!(inst.dtype, Some(DataType::B32 | DataType::U32 | DataType::S32))
              && inst
                .operands
                .get(2)
                .and_then(Operand::as_i64)
                .is_some_and(|m| m == 0xFFFF_0000 || m == -65536))
          {
            bit_unpacked_16 = true;
          } else if inst.opcode == "prmt" {
            bit_unpacked_16 = true;
            has_prmt = true;
          } else if inst.opcode == "lop3" {
            has_lop3 = true;
          } else if inst.opcode == "shr"
            && matches!(inst.dtype, Some(DataType::B32 | DataType::U32 | DataType::S32))
            && inst.operands.get(2).and_then(Operand::as_i64) == Some(4)
          {
            has_shr4 = true;
          }
        }
      }
      let mut has_gmem_lop3_to_fp = false;
      if !has_prmt && has_lop3 && has_shr4 {
        let num_regs = kernel.scoped_regs.num_regs;
        let mut gmem_bits = vec![false; num_regs];
        let mut lop3_bits = vec![false; num_regs];
        for &(idx, inst) in &loop_insts {
          if inst.opcode == "ld" && inst.state_space == StateSpace::Global {
            for &packed in kernel.scoped_regs.inst_defs(idx) {
              gmem_bits[(packed >> 1) as usize] = true;
            }
          }
        }
        for &(idx, inst) in &loop_insts {
          let is_shr4 = inst.opcode == "shr"
            && matches!(inst.dtype, Some(DataType::B32 | DataType::U32 | DataType::S32))
            && inst.operands.get(2).and_then(Operand::as_i64) == Some(4);
          if is_shr4 && kernel.scoped_regs.inst_uses(idx).iter().any(|&u| gmem_bits[u as usize]) {
            for &packed in kernel.scoped_regs.inst_defs(idx) {
              gmem_bits[(packed >> 1) as usize] = true;
            }
          }
        }
        for &(idx, inst) in &loop_insts {
          if inst.opcode == "lop3"
            && kernel.scoped_regs.inst_uses(idx).iter().any(|&u| gmem_bits[u as usize])
          {
            for &packed in kernel.scoped_regs.inst_defs(idx) {
              lop3_bits[(packed >> 1) as usize] = true;
            }
          }
        }
        for &(idx, inst) in &loop_insts {
          if inst.dtype.is_some_and(DataType::is_float)
            && kernel.scoped_regs.inst_uses(idx).iter().any(|&u| lop3_bits[u as usize])
          {
            has_gmem_lop3_to_fp = true;
            break;
          }
        }
      }
      let bit_unpacked_4 = (has_prmt && (has_lop3 || has_shr4)) || has_gmem_lop3_to_fp;
      if fma_def_list.is_empty() {
        continue;
      }
      for &(idx, inst) in &loop_insts {
        if inst.opcode == "mov" {
          let sc = kernel.inst_scopes[idx];
          if let (Some(dst), Some(src)) = (inst.operands.first(), inst.operands.get(1)) {
            let mut src_hit = false;
            src.for_each_reg(|r| {
              if let Some(id) = kernel.scoped_regs.lookup(r, sc) {
                if fma_defs[id] {
                  src_hit = true;
                }
              }
            });
            if src_hit {
              dst.for_each_reg(|d| {
                if let Some(id) = kernel.scoped_regs.lookup(d, sc) {
                  if !fma_defs[id] {
                    fma_defs[id] = true;
                    fma_def_list.push(id);
                  }
                }
              });
            }
          }
        }
      }

      // Pass 2: count weighted FMAs, accumulating FMAs (addend produced by an FMA/phi-mov), and loaded FP lanes.
      let mut first_fma: Option<&Instruction<'_>> = None;
      let mut fma_ops = 0usize;
      let mut accum_fmas = 0usize;
      let mut load_lanes = 0usize;
      let mut has_async_load = false;
      let mut has_warp_shfl = false;
      let mut has_online_exp = false;

      for &(idx, inst) in &loop_insts {
        if let Some((weight, _)) = is_reg_reg_fp_fma(inst) {
          let sc = kernel.inst_scopes[idx];
          if first_fma.is_none() {
            first_fma = Some(inst);
          }
          fma_ops += weight;
          let mut addend_hit = false;
          if let Some(op3) = inst.operands.get(3) {
            op3.for_each_reg(|a| {
              if let Some(id) = kernel.scoped_regs.lookup(a, sc) {
                if fma_defs[id] {
                  addend_hit = true;
                }
              }
            });
          }
          if addend_hit {
            accum_fmas += weight;
          }
        } else if inst.opcode == "ld" && matches!(inst.state_space, StateSpace::Global | StateSpace::Shared) {
          let elem_bits = if let Some(d) = inst.dtype.filter(|d| d.is_float()) {
            d.bit_width().max(4)
          } else {
            let eff_min = if bit_unpacked_4 && inst.state_space == StateSpace::Global {
              min_elem_bits.min(4)
            } else if bit_unpacked_16 {
              min_elem_bits.min(16)
            } else {
              min_elem_bits
            };
            inst.dtype.map_or(eff_min, |d| d.bit_width().min(eff_min).max(4))
          };
          load_lanes += inst.transfer_bits().div_ceil(elem_bits) as usize;
        } else if inst.is_tma_gmem_to_smem() || inst.is_cp_async() {
          has_async_load = true;
        } else if inst.opcode == "shfl" {
          has_warp_shfl = true;
        } else if inst.opcode == "ex2" {
          has_online_exp = true;
        }
      }

      // Skip low-GQA bs=1 online-softmax FlashDecoding loops (shfl dot-product + ex2 online softmax,
      // <= 4 accumulating FMA/loaded-element, where m16n8k16 Tensor Cores would waste >=75% of M lanes).
      if has_warp_shfl && has_online_exp && load_lanes > 0 && accum_fmas <= load_lanes.saturating_mul(4) {
        continue;
      }

      // Require actual contraction reuse (> 1 accumulating FMA per loaded element) so 1D bandwidth-bound
      // RMSNorm / LayerNorm / dot-product / Hadamard / dequantizing GEMV loops (where non-accumulating
      // dequant FMAs like `fma.rn.f16x2 %t, %t, %scale, %bias` inflate total `fma_ops`) never false-trigger.
      let reuse_gt_one = if load_lanes > 0 { accum_fmas > load_lanes } else { !has_async_load };
      let high_intensity = accum_fmas >= 1 && reuse_gt_one && accum_fmas > load_lanes.saturating_mul(2);
      if reuse_gt_one
        && ((fma_ops >= 16 && accum_fmas >= 2) || (fma_ops >= 8 && (accum_fmas >= 4 || high_intensity)))
      {
        let first = first_fma.unwrap();
        return vec![Finding {
          rule_id: self.id().into(),
          severity: Severity::Reject,
          kernel: kernel.name.to_string(),
          line: first.line,
          loop_depth: first.loop_depth,
          instruction: first.format_short(),
          count: fma_ops,
          why_slow: format!(
            "Inner loop executes {} floating-point FMA lanes ({} accumulating) with zero Tensor Core instructions, forfeiting 8x-32x matrix throughput.",
            fma_ops, accum_fmas
          ),
          mgpu_fix: "Lower contractions via plgpu.wgmma (Hopper), plgpu.tcgen05_mma (Blackwell DC), plgpu.mma (Ampere/Ada/RTX 50), or tiled jnp.dot.".into(),
        }];
      }
    }
    Vec::new()
  }
}

pub struct WgmmaSyncHazardRule;

impl Rule for WgmmaSyncHazardRule {
  fn id(&self) -> &str {
    "wgmma-sync-hazard"
  }
  fn summary(&self) -> &str {
    "Detects missing/unordered wgmma fence/commit/wait or back-to-back over-fenced wgmma.fence per MMA"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }
  fn min_sm(&self) -> u32 {
    90
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    if !kernel.caps.has_wgmma {
      return Vec::new();
    }

    let mut mma_count = 0usize;
    let mut fence_count = 0usize;
    let mut commit_count = 0usize;
    let mut wait_count = 0usize;
    let mut first_mma: Option<&Instruction<'_>> = None;
    for inst in &kernel.instructions {
      if inst.opcode != "wgmma" {
        continue;
      }
      if inst.has_mod("mma_async") {
        mma_count += 1;
        if first_mma.is_none() {
          first_mma = Some(inst);
        }
      } else if inst.has_mod("fence") {
        fence_count += 1;
      } else if inst.has_mod("commit_group") {
        commit_count += 1;
      } else if inst.has_mod("wait_group") {
        wait_count += 1;
      }
    }

    let mut out = Vec::new();
    let Some(first_mma) = first_mma else {
      return out;
    };

    // CFG reachability check 1: can any wgmma.mma_async be reached from entry without a preceding wgmma.fence?
    let mut unfenced_mma: Option<&Instruction<'_>> = None;
    if !kernel.blocks.is_empty() {
      let mut seen = BTreeSet::new();
      let mut q = VecDeque::new();
      seen.insert(0usize);
      q.push_back(0usize);
      while let Some(bid) = q.pop_front() {
        let mut fenced = false;
        for inst in &kernel.instructions[kernel.blocks[bid].inst_range.clone()] {
          if inst.opcode == "wgmma" && inst.has_mod("fence") {
            fenced = true;
            break;
          }
          if inst.opcode == "wgmma" && inst.has_mod("mma_async") {
            unfenced_mma = Some(inst);
            break;
          }
        }
        if unfenced_mma.is_some() {
          break;
        }
        if !fenced {
          for &s in &kernel.blocks[bid].succs {
            if seen.insert(s) {
              q.push_back(s);
            }
          }
        }
      }
    }

    // CFG forward dataflow check 2: bit 0 = uncommitted MMA, bit 1 = in-flight committed group.
    let wgmma_out = forward_mask_dataflow(kernel, &|mut s, inst| {
      if inst.opcode == "wgmma" && inst.has_mod("mma_async") {
        s |= 1;
      } else if inst.opcode == "wgmma" && inst.has_mod("commit_group") {
        if s & 1 != 0 {
          s = (s & !1) | 2;
        }
      } else if inst.opcode == "wgmma"
        && inst.has_mod("wait_group")
        && inst.operands.first().and_then(|o| o.as_i64()) == Some(0)
      {
        s &= !2;
      }
      s
    });
    let undrained_exit =
      kernel.blocks.iter().any(|b| is_exit_block(kernel, b) && wgmma_out[b.id] != 0);

    if unfenced_mma.is_some() || undrained_exit {
      let offender = unfenced_mma.unwrap_or(first_mma);
      out.push(Finding {
        rule_id: self.id().into(),
        severity: Severity::Reject,
        kernel: kernel.name.to_string(),
        line: offender.line,
        loop_depth: offender.loop_depth,
        instruction: offender.format_short(),
        count: mma_count,
        why_slow: format!(
          "wgmma.mma_async has invalid/missing synchronization along a CFG path ({} fence, {} commit_group, {} wait_group); every wgmma group requires a preceding fence and trailing commit_group + wait_group 0 before exit.",
          fence_count, commit_count, wait_count
        ),
        mgpu_fix: "Bracket plgpu.wgmma with wgmma.fence before the async group and plgpu.wgmma_wait(0) after commit_group before reading results or returning.".into(),
      });
      return out;
    }

    // CFG forward dataflow check 3: in-flight wgmma accumulator / RS operand-A / sparse metadata hazards.
    // Lattice per register: 0=ready, 1..=15=committed (depth = 16 - s), 16=uncommitted.
    // Monotone join is `max`; `wait_group N` clears committed `s` iff `(16 - s) > N` (never uncommitted 16).
    let sr = &kernel.scoped_regs;
    let num_regs = sr.num_regs;
    let nb = kernel.blocks.len();
    if num_regs > 0 && nb > 0 {
      let step_wgmma_regs = |idx: usize, acc: &mut [u8], rs_a: &mut [u8]| {
        let inst = &kernel.instructions[idx];
        if inst.opcode != "wgmma" {
          return;
        }
        if inst.has_mod("mma_async") {
          for &packed in sr.inst_defs(idx) {
            acc[(packed >> 1) as usize] = 16;
          }
          let sc = kernel.inst_scopes[idx];
          if let Some(Operand::Vec(regs)) = inst.operands.get(1) {
            for &r in regs.iter() {
              if let Some(id) = sr.lookup(r, sc) {
                rs_a[id] = 16;
              }
            }
          }
          // Sparse `wgmma.mma_async.sp` reads metadata operand `e` at operand 3 asynchronously.
          if inst.has_exact_mod("sp") {
            if let Some(op_e) = inst.operands.get(3) {
              op_e.for_each_reg(|r| {
                if let Some(id) = sr.lookup(r, sc) {
                  rs_a[id] = 16;
                }
              });
            }
          }
        } else if inst.has_mod("commit_group") {
          for s in acc.iter_mut().chain(rs_a.iter_mut()) {
            *s = match *s {
              16 => 15,
              2..=15 => *s - 1,
              1 => 1,
              _ => 0,
            };
          }
        } else if inst.has_mod("wait_group") {
          let keep = inst.operands.first().and_then(Operand::as_i64).unwrap_or(0).max(0);
          for s in acc.iter_mut().chain(rs_a.iter_mut()) {
            if (1..=15).contains(s) && i64::from(16 - *s) > keep {
              *s = 0;
            }
          }
        }
      };

      let mut acc_out = vec![0u8; nb * num_regs];
      let mut rsa_out = vec![0u8; nb * num_regs];
      let mut cur_acc = vec![0u8; num_regs];
      let mut cur_rsa = vec![0u8; num_regs];
      let mut dirty = vec![true; nb];
      let max_iters = nb.saturating_mul(4).max(32);
      for _ in 0..max_iters {
        let mut any_changed = false;
        for &bid in &kernel.rpo {
          if !dirty[bid] {
            continue;
          }
          dirty[bid] = false;
          cur_acc.fill(0);
          cur_rsa.fill(0);
          for &p in &kernel.blocks[bid].preds {
            let prow = p * num_regs;
            for id in 0..num_regs {
              cur_acc[id] = cur_acc[id].max(acc_out[prow + id]);
              cur_rsa[id] = cur_rsa[id].max(rsa_out[prow + id]);
            }
          }
          for idx in kernel.blocks[bid].inst_range.clone() {
            step_wgmma_regs(idx, &mut cur_acc, &mut cur_rsa);
          }
          let row = bid * num_regs;
          if cur_acc[..] != acc_out[row..row + num_regs] || cur_rsa[..] != rsa_out[row..row + num_regs] {
            acc_out[row..row + num_regs].copy_from_slice(&cur_acc);
            rsa_out[row..row + num_regs].copy_from_slice(&cur_rsa);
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

      for &bid in &kernel.rpo {
        cur_acc.fill(0);
        cur_rsa.fill(0);
        for &p in &kernel.blocks[bid].preds {
          let prow = p * num_regs;
          for id in 0..num_regs {
            cur_acc[id] = cur_acc[id].max(acc_out[prow + id]);
            cur_rsa[id] = cur_rsa[id].max(rsa_out[prow + id]);
          }
        }
        for idx in kernel.blocks[bid].inst_range.clone() {
          let inst = &kernel.instructions[idx];
          let (acc_hit, rsa_clobber) = if inst.opcode != "wgmma" {
            let ah = sr.inst_uses(idx).iter().any(|&u| cur_acc[u as usize] != 0)
              || sr.inst_defs(idx).iter().any(|&d| cur_acc[(d >> 1) as usize] != 0);
            let rc = sr.inst_defs(idx).iter().any(|&d| cur_rsa[(d >> 1) as usize] != 0);
            (ah, rc)
          } else if inst.has_mod("mma_async") {
            // Same-accumulator `d -> d` accumulation is valid, but reading an in-flight acc in operands 1+
            // (e.g. RS operand A / metadata) or writing an in-flight RS-A/metadata reg as `d` is illegal.
            let sc = kernel.inst_scopes[idx];
            let mut ah = false;
            for op in inst.operands.iter().skip(1) {
              op.for_each_reg(|r| {
                if sr.lookup(r, sc).is_some_and(|id| cur_acc[id] != 0) {
                  ah = true;
                }
              });
            }
            let rc = sr.inst_defs(idx).iter().any(|&d| cur_rsa[(d >> 1) as usize] != 0);
            (ah, rc)
          } else {
            (false, false)
          };
          if acc_hit || rsa_clobber {
            let detail = if acc_hit {
              "Instruction reads or writes a wgmma.mma_async accumulator register while the async warpgroup MMA is still in-flight (not yet drained by wgmma.wait_group), causing silent data corruption."
            } else {
              "Instruction overwrites an RS-mode wgmma.mma_async operand-A or sparse metadata register while the async warpgroup MMA is still reading it (not yet drained by wgmma.wait_group), causing silent data corruption."
            };
            out.push(Finding::at_inst(
              self.id(),
              Severity::Reject,
              kernel,
              inst,
              1,
              detail,
              "Wait for the in-flight warpgroup MMA group (`wgmma.wait_group.sync.aligned 0` or matching pipeline depth) before reading/writing accumulator or overwriting RS operand-A/metadata registers.",
            ));
            return out;
          }
          step_wgmma_regs(idx, &mut cur_acc, &mut cur_rsa);
        }
      }
    }

    for lp in &kernel.loops {
      let mut lp_mmas = 0usize;
      let mut lp_fences = 0usize;
      let mut first_fence: Option<&Instruction<'_>> = None;
      for &bid in &lp.body {
        if kernel.blocks[bid].loop_depth != lp.depth {
          continue;
        }
        for inst in &kernel.instructions[kernel.blocks[bid].inst_range.clone()] {
          if inst.opcode == "wgmma" && inst.has_mod("mma_async") {
            lp_mmas += 1;
          } else if inst.opcode == "wgmma" && inst.has_mod("fence") {
            lp_fences += 1;
            if first_fence.is_none() {
              first_fence = Some(inst);
            }
          }
        }
      }
      if lp_mmas >= 3 && lp_fences >= lp_mmas {
        if let Some(f) = first_fence {
          out.push(Finding {
            rule_id: self.id().into(),
            severity: Severity::Warn,
            kernel: kernel.name.to_string(),
            line: f.line,
            loop_depth: f.loop_depth,
            instruction: f.format_short(),
            count: lp_fences,
            why_slow: format!(
              "Inner loop issues {} wgmma.fence instructions for {} wgmma.mma_async ops; fencing every single MMA blocks back-to-back GMMA group pipelining.",
              lp_fences, lp_mmas
            ),
            mgpu_fix: "Batch multiple K-slice plgpu.wgmma ops into a single commit group before waiting, using a single fence before register-operand updates.".into(),
          });
          break;
        }
      }
    }
    out
  }
}

pub struct Tcgen05SyncHazardRule;

impl Rule for Tcgen05SyncHazardRule {
  fn id(&self) -> &str {
    "tcgen05-sync-hazard"
  }
  fn summary(&self) -> &str {
    "Detects Blackwell/Rubin tcgen05/tcgen06 MMA kernels missing commit/mbarrier or wait::ld synchronization"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }
  fn min_sm(&self) -> u32 {
    100
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    if !kernel.caps.has_tcgen05 && !kernel.caps.has_tcgen05_tmem {
      return Vec::new();
    }

    // 1. Check tcgen05/tcgen06 MMA -> commit + mbarrier wait ordering.
    let mmas: Vec<&Instruction<'_>> = kernel
      .instructions
      .iter()
      .filter(|i| matches!(i.opcode, "tcgen05" | "tcgen06") && i.has_mod("mma"))
      .collect();
    if let Some(first_mma) = mmas.first() {
      let commits: Vec<&Instruction<'_>> = kernel
        .instructions
        .iter()
        .filter(|i| matches!(i.opcode, "tcgen05" | "tcgen06") && i.has_mod("commit"))
        .collect();
      let wait_bars: HashSet<String> = kernel
        .instructions
        .iter()
        .filter(|i| i.opcode == "mbarrier" && (i.has_mod("try_wait") || i.has_mod("test_wait")))
        .filter_map(Instruction::barrier_operand_key)
        .collect();
      let has_any_wait = kernel
        .instructions
        .iter()
        .any(|i| i.opcode == "mbarrier" && (i.has_mod("try_wait") || i.has_mod("test_wait")));

      // Verify via CFG reachability that every tcgen05/tcgen06 MMA can reach a subsequent commit
      // (using existential reachability rather than must-pass because `tcgen05.commit` is routinely
      // guarded by an `elect.sync` leader-thread branch, which leaves a non-leader bypass edge).
      let every_mma_has_commit = every_gen_can_reach(
        kernel,
        |i| matches!(i.opcode, "tcgen05" | "tcgen06") && i.has_mod("mma"),
        |i| matches!(i.opcode, "tcgen05" | "tcgen06") && i.has_mod("commit"),
      );

      // Syntactic barrier comparison is only valid when commit and try_wait share the same address
      // form (both static symbols, or both 32-bit %r* regs without address-space conversion / warp
      // specialization). Real NVPTX Blackwell kernels routinely pass 64-bit [%rd*] or static
      // [__dynamic_shmem__0+N] to tcgen05.commit while passing 32-bit [%r*] to mbarrier.try_wait.
      let has_addr_conv = kernel.instructions.iter().any(|i| {
        i.opcode == "cvta" || (matches!(i.opcode, "tcgen05" | "tcgen06") && i.has_mod("alloc"))
      });
      let is_static_sym = |b: &str| !b.contains('%');
      let is_r32_reg = |b: &str| {
        b.strip_prefix('[')
          .and_then(|s| s.strip_suffix(']'))
          .is_some_and(|inner| {
            let reg = inner.split(['+', '-']).next().unwrap_or(inner);
            reg.starts_with("%r") && !reg.starts_with("%rd")
          })
      };
      let bar_matched = commits.iter().any(|c| match c.barrier_operand_key() {
        Some(b) => {
          if wait_bars.is_empty() || wait_bars.contains(&b) {
            return true;
          }
          if is_static_sym(&b) {
            wait_bars.iter().any(|w| !is_static_sym(w))
          } else if is_r32_reg(&b) && !kernel.caps.has_setmaxnreg && !has_addr_conv {
            wait_bars.iter().any(|w| !is_r32_reg(w))
          } else {
            true
          }
        }
        None => true,
      });

      if !every_mma_has_commit || commits.is_empty() || !has_any_wait || !bar_matched {
        return vec![Finding {
          rule_id: self.id().into(),
          severity: Severity::Reject,
          kernel: kernel.name.to_string(),
          line: first_mma.line,
          loop_depth: first_mma.loop_depth,
          instruction: first_mma.format_short(),
          count: mmas.len(),
          why_slow: format!(
            "Async tcgen05/tcgen06 MMA emitted without matching trailing commit ({}) and mbarrier wait; TMEM accumulator reads will race with in-flight UMMA execution.",
            commits.len()
          ),
          mgpu_fix: "Call plgpu.tcgen05_commit_arrive(bar) after plgpu.tcgen05_mma and plgpu.barrier_wait(bar) before reading TMEM.".into(),
        }];
      }
    }

    // 2. Check TMEM loads (`tcgen05.ld` / `tcgen06.ld`) have `wait::ld` synchronization.
    //    Per PTX ISA / `plgpu.async_load_tmem`, a final epilogue `tcgen05.ld` whose destination
    //    registers are consumed before exit (without releasing TMEM for overwrite) is valid;
    //    reject if no `wait::ld` exists anywhere or if an unawaited load reaches `fence::before_thread_sync`.
    let tmem_lds: Vec<&Instruction<'_>> = kernel
      .instructions
      .iter()
      .filter(|i| matches!(i.opcode, "tcgen05" | "tcgen06") && i.has_mod("ld"))
      .collect();
    if let Some(first_ld) = tmem_lds.first() {
      let has_wait_ld = kernel
        .instructions
        .iter()
        .any(|i| matches!(i.opcode, "tcgen05" | "tcgen06") && i.has_exact_mod("wait::ld"));
      let (reaches_unwaited, saw_rmw_sync) = tmem_ld_release_status(kernel);
      let ld_missing_wait = (!has_wait_ld && !saw_rmw_sync) || reaches_unwaited;
      if ld_missing_wait {
        return vec![Finding {
          rule_id: self.id().into(),
          severity: Severity::Reject,
          kernel: kernel.name.to_string(),
          line: first_ld.line,
          loop_depth: first_ld.loop_depth,
          instruction: first_ld.format_short(),
          count: tmem_lds.len(),
          why_slow: "tcgen05.ld / tcgen06.ld lacks tcgen05.wait::ld before releasing TMEM (or anywhere in kernel); concurrent TMEM reuse will race with in-flight loads.".into(),
          mgpu_fix: "Call plgpu.wait_load_tmem() after plgpu.async_load_tmem() before signaling TMEM reuse or overwriting TMEM.".into(),
        }];
      }
    }

    // 3. Check TMEM stores (`tcgen05.st` / `tcgen06.st`) are followed by exact `wait::st`.
    let tmem_sts: Vec<&Instruction<'_>> = kernel
      .instructions
      .iter()
      .filter(|i| matches!(i.opcode, "tcgen05" | "tcgen06") && i.has_mod("st"))
      .collect();
    if let Some(first_st) = tmem_sts.first() {
      let st_missing_wait = reaches_exit_without(
        kernel,
        |i| matches!(i.opcode, "tcgen05" | "tcgen06") && i.has_mod("st"),
        |i| matches!(i.opcode, "tcgen05" | "tcgen06") && i.has_exact_mod("wait::st"),
      );
      if st_missing_wait {
        return vec![Finding {
          rule_id: self.id().into(),
          severity: Severity::Reject,
          kernel: kernel.name.to_string(),
          line: first_st.line,
          loop_depth: first_st.loop_depth,
          instruction: first_st.format_short(),
          count: tmem_sts.len(),
          why_slow: "tcgen05.st / tcgen06.st reaches exit without a subsequent tcgen05.wait::st; reusing source registers or launching MMA before wait::st is an async TMEM hazard.".into(),
          mgpu_fix: "Emit tcgen05.wait::st.sync.aligned after async TMEM stores before subsequent MMA or return.".into(),
        }];
      }
    }

    // 4. CFG register live-range hazards for async `tcgen05.ld` dsts and `tcgen05.st` data srcs.
    // Monotone 3-bit state per reg: bit 0 = raw unwaited ld, bit 1 = RMW ld->st (cleared by wait::st), bit 2 = unwaited st src.
    let sr = &kernel.scoped_regs;
    let num_regs = sr.num_regs;
    let nb = kernel.blocks.len();
    if (!tmem_lds.is_empty() || !tmem_sts.is_empty()) && num_regs > 0 && nb > 0 {
      let step_tmem_regs = |idx: usize, st: &mut [u8]| {
        let inst = &kernel.instructions[idx];
        if !matches!(inst.opcode, "tcgen05" | "tcgen06") {
          return;
        }
        if inst.has_mod("ld") {
          for &packed in sr.inst_defs(idx) {
            st[(packed >> 1) as usize] |= 1;
          }
        } else if inst.has_mod("st") {
          // Only mark data payload operands (non-Mem operands 1+), never the `[taddr]` operand 0.
          let sc = kernel.inst_scopes[idx];
          for op in inst.operands.iter().skip(1) {
            if !matches!(op, Operand::Mem(_)) {
              op.for_each_reg(|r| {
                if let Some(id) = sr.lookup(r, sc) {
                  let s = st[id];
                  st[id] = if (s & 1) != 0 { (s & !1) | 2 | 4 } else { s | 4 };
                }
              });
            }
          }
        } else if inst.has_exact_mod("wait::ld") {
          for s in st.iter_mut() {
            *s &= !3;
          }
        } else if inst.has_exact_mod("wait::st") {
          for s in st.iter_mut() {
            *s &= !6;
          }
        }
      };

      let mut state_out = vec![0u8; nb * num_regs];
      let mut cur = vec![0u8; num_regs];
      let mut dirty = vec![true; nb];
      let max_iters = nb.saturating_mul(4).max(32);
      for _ in 0..max_iters {
        let mut any_changed = false;
        for &bid in &kernel.rpo {
          if !dirty[bid] {
            continue;
          }
          dirty[bid] = false;
          cur.fill(0);
          for &p in &kernel.blocks[bid].preds {
            let prow = p * num_regs;
            for id in 0..num_regs {
              cur[id] |= state_out[prow + id];
            }
          }
          for idx in kernel.blocks[bid].inst_range.clone() {
            step_tmem_regs(idx, &mut cur);
          }
          let row = bid * num_regs;
          if cur[..] != state_out[row..row + num_regs] {
            state_out[row..row + num_regs].copy_from_slice(&cur);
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

      for &bid in &kernel.rpo {
        cur.fill(0);
        for &p in &kernel.blocks[bid].preds {
          let prow = p * num_regs;
          for id in 0..num_regs {
            cur[id] |= state_out[prow + id];
          }
        }
        for idx in kernel.blocks[bid].inst_range.clone() {
          let inst = &kernel.instructions[idx];
          let is_tmem_st = matches!(inst.opcode, "tcgen05" | "tcgen06") && inst.has_mod("st");
          let ld_hit = if is_tmem_st {
            // Valid in-place RMW (`tcgen05.ld` -> `tcgen05.st` -> `wait::st`) reads payload operands 1+,
            // but `[taddr]` (operand 0) and any predicate still cannot read an unawaited `tcgen05.ld`.
            let sc = kernel.inst_scopes[idx];
            let mut hit = sr.inst_pred_id[idx] != u32::MAX && (cur[sr.inst_pred_id[idx] as usize] & 3) != 0;
            if let Some(op0) = inst.operands.first() {
              op0.for_each_reg(|r| {
                if sr.lookup(r, sc).is_some_and(|id| (cur[id] & 3) != 0) {
                  hit = true;
                }
              });
            }
            hit
          } else {
            sr.inst_uses(idx).iter().any(|&u| (cur[u as usize] & 3) != 0)
              || sr.inst_defs(idx).iter().any(|&d| (cur[(d >> 1) as usize] & 3) != 0)
          };
          let st_clobber = sr.inst_defs(idx).iter().any(|&d| (cur[(d >> 1) as usize] & 4) != 0);
          if ld_hit || st_clobber {
            let (why, fix) = if ld_hit {
              (
                "Instruction accesses a tcgen05.ld / tcgen06.ld destination register before tcgen05.wait::ld completes, racing with asynchronous TMEM load writeback.",
                "Insert `tcgen05.wait::ld.sync.aligned` (plgpu.wait_load_tmem()) before reading or overwriting TMEM-loaded registers.",
              )
            } else {
              (
                "Instruction overwrites a tcgen05.st / tcgen06.st source register before tcgen05.wait::st completes, racing with asynchronous TMEM store reads.",
                "Insert `tcgen05.wait::st.sync.aligned` before overwriting registers passed to async TMEM stores.",
              )
            };
            return vec![Finding::at_inst(self.id(), Severity::Reject, kernel, inst, 1, why, fix)];
          }
          step_tmem_regs(idx, &mut cur);
        }
      }
    }
    Vec::new()
  }
}

/// Rejects Hopper/Blackwell/Rubin single-thread async ops (`cp.async.bulk*`, `tcgen05`/`tcgen06`
/// `.mma`/`.cp`/`.commit`/`.shift`, `mbarrier.arrive.expect_tx`) issued without `elect.sync` or
/// single-lane guarding, and flags TMA mbarrier loads missing `mbarrier.*expect_tx`.
pub struct TmaTcgenSingleThreadIssueRule;

fn is_single_thread_async_op(inst: &Instruction<'_>) -> bool {
  (inst.is_tma() && !inst.has_mod("commit_group") && !inst.has_mod("wait_group") && !inst.has_mod("prefetch"))
    || (matches!(inst.opcode, "tcgen05" | "tcgen06")
      && (inst.has_mod("mma") || inst.has_mod("cp") || inst.has_mod("commit") || inst.has_mod("shift")))
    || (inst.opcode == "mbarrier" && inst.has_mod("expect_tx"))
}

impl Rule for TmaTcgenSingleThreadIssueRule {
  fn id(&self) -> &str {
    "tma-tcgen-single-thread-issue"
  }
  fn summary(&self) -> &str {
    "Rejects TMA, tcgen05/tcgen06 mma/cp/commit/shift, or mbarrier.expect_tx issued without elect.sync/lane guard or missing expect_tx"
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
    if !kernel.is_entry || kernel.blocks.is_empty() || kernel.instructions.is_empty() {
      return Vec::new();
    }
    // Gate on full compiled entry kernels (`ld.param`) so minimal synthetic PTX snippets do not false-fail.
    let has_ld_param = kernel.instructions.iter().any(|i| i.opcode == "ld" && i.state_space == StateSpace::Param);
    if !has_ld_param {
      return Vec::new();
    }
    let has_target = kernel.instructions.iter().any(is_single_thread_async_op);
    if !has_target {
      return Vec::new();
    }

    let mut out = Vec::new();
    // 1. TMA / bulk copies using `mbarrier::complete_tx::bytes` require `mbarrier.*expect_tx`.
    let tma_mbar_loads: Vec<&Instruction<'_>> = kernel
      .instructions
      .iter()
      .filter(|i| i.is_tma() && i.has_mod("mbarrier::complete_tx::bytes"))
      .collect();
    if let Some(&first_tma) = tma_mbar_loads.first() {
      let has_expect_tx = kernel
        .instructions
        .iter()
        .any(|i| i.opcode == "mbarrier" && i.has_mod("expect_tx"));
      if !has_expect_tx {
        out.push(Finding::at_inst(
          self.id(),
          Severity::Reject,
          kernel,
          first_tma,
          tma_mbar_loads.len(),
          "TMA bulk copy uses `.mbarrier::complete_tx::bytes` but the kernel has no `mbarrier.arrive.expect_tx` / `mbarrier.expect_tx`; mbarrier waits will either hang or return before data arrives.",
          "Arm the destination mbarrier with `mbarrier.arrive.expect_tx` (from the single elected leader thread) matching the TMA transfer byte count.",
        ));
      }
    }

    // 2. Every single-thread async op must be lane-guarded (direct divergent pred or divergent branch,
    //    or cooperative `mbarrier.*expect_tx` passing 0 or a lane-divergent tx_count via `selp`).
    if kernel.directives.threads_per_cta() == Some(1) {
      return out;
    }
    let div = crate::rules::correctness::compute_lane_divergence(kernel);
    let nb = kernel.blocks.len();
    if nb > 512 && !div.div_branch_blocks.is_empty() {
      return out;
    }
    let mut lane_guarded = vec![false; nb];
    if !div.div_branch_blocks.is_empty() {
      let (pdom, bwords) = crate::rules::correctness::compute_post_dominators(kernel);
      let mut visited_gen = vec![0u32; nb];
      let mut cur_gen = 0u32;
      let mut stack = Vec::new();
      for &(b, _) in &div.div_branch_blocks {
        let brow = b * bwords;
        cur_gen += 1;
        stack.clear();
        for &s in &kernel.blocks[b].succs {
          if s != b && (pdom[brow + s / 64] & (1u64 << (s % 64))) == 0 && visited_gen[s] != cur_gen {
            visited_gen[s] = cur_gen;
            stack.push(s);
          }
        }
        while let Some(c) = stack.pop() {
          lane_guarded[c] = true;
          for &ns in &kernel.blocks[c].succs {
            if ns != b && (pdom[brow + ns / 64] & (1u64 << (ns % 64))) == 0 && visited_gen[ns] != cur_gen {
              visited_gen[ns] = cur_gen;
              stack.push(ns);
            }
          }
        }
      }
    }

    let has_per_thread_async_tx = kernel
      .instructions
      .iter()
      .any(|i| matches!(i.opcode, "st" | "red") && i.has_mod("async") && i.has_mod("mbarrier::complete_tx::bytes"));
    let mut first_bad: Option<&Instruction<'_>> = None;
    let mut bad_count = 0usize;
    for &bid in &kernel.rpo {
      if lane_guarded[bid] {
        continue;
      }
      for idx in kernel.blocks[bid].inst_range.clone() {
        let inst = &kernel.instructions[idx];
        let coop_expect_tx = inst.opcode == "mbarrier"
          && inst.has_mod("expect_tx")
          && (has_per_thread_async_tx
            || div.inst_expect_tx_div[idx]
            || inst.operands.last().and_then(Operand::as_i64) == Some(0));
        if is_single_thread_async_op(inst) && !div.inst_pred_is_div[idx] && !coop_expect_tx {
          bad_count += 1;
          if first_bad.is_none() {
            first_bad = Some(inst);
          }
        }
      }
    }
    if let Some(inst) = first_bad {
      out.push(Finding::at_inst(
        self.id(),
        Severity::Reject,
        kernel,
        inst,
        bad_count,
        format!(
          "Single-thread async op '{}' is issued without `elect.sync` or single-lane guarding, causing all 32 warp lanes to submit 32x duplicate TMA/tcgen/expect_tx transactions (hanging mbarriers or corrupting accumulation).",
          inst.raw_opcode
        ),
        "Guard TMA, tcgen05/tcgen06 mma/cp/commit/shift, and mbarrier.arrive.expect_tx with `elect.sync _|%p, -1; @%p ...` (or a single-lane branch / cooperative 0-vs-bytes selp).",
      ));
    }
    out
  }
}

/// Backward CFG reachability: true if every `gen_fn` instruction can reach some `target_fn`
/// instruction (either later in the same block or in a reachable successor block).
pub(crate) fn every_gen_can_reach<'a, G, T>(kernel: &KernelIr<'a>, gen_fn: G, target_fn: T) -> bool
where
  G: Fn(&Instruction<'a>) -> bool,
  T: Fn(&Instruction<'a>) -> bool,
{
  let nb = kernel.blocks.len();
  let mut has_target = vec![false; nb];
  for b in &kernel.blocks {
    has_target[b.id] = kernel.instructions[b.inst_range.clone()].iter().any(&target_fn);
  }
  // Backward BFS: blocks from which some `target_fn` is reachable in a successor block.
  let mut can_reach_after = vec![false; nb];
  let mut q = VecDeque::new();
  for b in &kernel.blocks {
    if has_target[b.id] {
      for &p in &b.preds {
        if !can_reach_after[p] {
          can_reach_after[p] = true;
          q.push_back(p);
        }
      }
    }
  }
  while let Some(u) = q.pop_front() {
    for &p in &kernel.blocks[u].preds {
      if !can_reach_after[p] {
        can_reach_after[p] = true;
        q.push_back(p);
      }
    }
  }

  for b in &kernel.blocks {
    let mut seen_target_after = can_reach_after[b.id];
    for inst in kernel.instructions[b.inst_range.clone()].iter().rev() {
      if target_fn(inst) {
        seen_target_after = true;
      } else if gen_fn(inst) && !seen_target_after {
        return false;
      }
    }
  }
  true
}

/// True if `b` is a normal kernel exit (ends in `ret`/`exit`, or has no successors and is not a `trap`).
fn is_exit_block(kernel: &KernelIr<'_>, b: &BasicBlock<'_>) -> bool {
  let last_op = b
    .inst_range
    .end
    .checked_sub(1)
    .filter(|&i| i >= b.inst_range.start)
    .map(|i| kernel.instructions[i].opcode);
  match last_op {
    Some("ret" | "exit") => true,
    Some("trap") => false,
    _ => b.succs.is_empty(),
  }
}

/// Generic forward bitmask may-dataflow over CFG blocks (OR-join across predecessors).
fn forward_mask_dataflow<'a, F: Fn(u8, &Instruction<'a>) -> u8>(
  kernel: &KernelIr<'a>,
  step: &F,
) -> Vec<u8> {
  let nb = kernel.blocks.len();
  let mut state_out = vec![0u8; nb];
  let mut changed = true;
  let mut iters = 0usize;
  let max_iters = nb.saturating_mul(4).max(32);
  while changed && iters < max_iters {
    changed = false;
    iters += 1;
    for b in &kernel.blocks {
      let mut s = b.preds.iter().fold(0u8, |acc, &p| acc | state_out[p]);
      for inst in &kernel.instructions[b.inst_range.clone()] {
        s = step(s, inst);
      }
      if s != state_out[b.id] {
        state_out[b.id] = s;
        changed = true;
      }
    }
  }
  state_out
}

/// Forward may-dataflow for `tcgen05.ld` -> `tcgen05.fence::before_thread_sync`.
/// Returns `(reaches_unwaited, saw_rmw_sync)`: `wait::ld` always satisfies pending loads; `wait::st`
/// only satisfies an in-place read-modify-write sequence (`ld -> st -> wait::st`) and sets `saw_rmw_sync`.
fn tmem_ld_release_status(kernel: &KernelIr<'_>) -> (bool, bool) {
  // Bit 0 = unwaited ld (no st yet), bit 1 = unwaited ld followed by st.
  let step = |mut s: u8, inst: &Instruction<'_>| -> u8 {
    if !matches!(inst.opcode, "tcgen05" | "tcgen06") {
      return s;
    }
    if inst.has_mod("ld") {
      s |= 1;
    } else if inst.has_mod("st") {
      if s & 1 != 0 {
        s = (s & !1) | 2;
      }
    } else if inst.has_exact_mod("wait::ld") {
      s = 0;
    } else if inst.has_exact_mod("wait::st") {
      s &= !2;
    }
    s
  };
  let state_out = forward_mask_dataflow(kernel, &step);
  let mut reaches_unwaited = false;
  let mut saw_rmw_sync = false;
  for b in &kernel.blocks {
    let mut s = b.preds.iter().fold(0u8, |acc, &p| acc | state_out[p]);
    for inst in &kernel.instructions[b.inst_range.clone()] {
      if matches!(inst.opcode, "tcgen05" | "tcgen06") {
        if s != 0 && inst.has_exact_mod("fence::before_thread_sync") {
          reaches_unwaited = true;
        }
        if s & 2 != 0 && inst.has_exact_mod("wait::st") {
          saw_rmw_sync = true;
        }
      }
      s = step(s, inst);
    }
  }
  (reaches_unwaited, saw_rmw_sync)
}

/// Forward CFG reachability: true if some `gen_fn` instruction can reach a normal kernel exit block
/// without passing through a `kill_fn` instruction along that path.
pub(crate) fn reaches_exit_without<'a, G, K>(kernel: &KernelIr<'a>, gen_fn: G, kill_fn: K) -> bool
where
  G: Fn(&Instruction<'a>) -> bool,
  K: Fn(&Instruction<'a>) -> bool,
{
  let pending_out = forward_mask_dataflow(kernel, &|s, inst| {
    if gen_fn(inst) {
      1
    } else if kill_fn(inst) {
      0
    } else {
      s
    }
  });
  kernel.blocks.iter().any(|b| is_exit_block(kernel, b) && pending_out[b.id] != 0)
}

fn check_legacy_mma(
  rule_id: &str,
  expected: &str,
  is_blackwell_plus: bool,
  kernel: &KernelIr<'_>,
  ctx: &ArchContext,
) -> Vec<Finding> {
  if !kernel.caps.has_mma || kernel.caps.has_wgmma || kernel.caps.has_tcgen05 {
    return Vec::new();
  }
  // Exclude MMA types unsupported by wgmma/tcgen05 (f64, s4, u4, and b1 on Blackwell DC/Rubin).
  let mmas: Vec<&Instruction<'_>> = kernel
    .instructions
    .iter()
    .filter(|i| {
      if i.opcode != "mma" {
        return false;
      }
      let exempt = i.has_exact_mod("f64")
        || i.has_exact_mod("s4")
        || i.has_exact_mod("u4")
        || (is_blackwell_plus && i.has_exact_mod("b1"));
      !exempt
    })
    .collect();
  if let Some(first) = mmas.first() {
    return vec![Finding {
      rule_id: rule_id.into(),
      severity: Severity::Warn,
      kernel: kernel.name.to_string(),
      line: first.line,
      loop_depth: first.loop_depth,
      instruction: first.format_short(),
      count: mmas.len(),
      why_slow: format!(
        "Kernel targeting {} ({}) uses Ampere-era synchronous warp mma.sync instead of async {}, leaving significant Tensor Core throughput and register bandwidth on the table.",
        ctx.arch.label(),
        ctx.arch.gen().as_str(),
        expected
      ),
      mgpu_fix: format!("Switch the contraction to {} with swizzled SMEM/TMEM operands.", expected),
    }];
  }
  Vec::new()
}

pub struct LegacyMmaOnBlackwellDcRule;

impl Rule for LegacyMmaOnBlackwellDcRule {
  fn id(&self) -> &str {
    "legacy-mma-on-blackwell-dc"
  }
  fn summary(&self) -> &str {
    "Flags warp-level mma.sync on Blackwell DC/Rubin (sm_100a+) where tcgen05/tcgen06 is faster"
  }
  fn default_severity(&self) -> Severity {
    Severity::Warn
  }
  fn tier(&self) -> RuleTier {
    RuleTier::Ml
  }
  fn min_sm(&self) -> u32 {
    100
  }

  fn check(&self, kernel: &KernelIr<'_>, ctx: &ArchContext) -> Vec<Finding> {
    if !ctx.arch.has_tcgen05() {
      return Vec::new();
    }
    let expected = if ctx.arch.gen() == GpuGen::Rubin {
      "tcgen05/tcgen06.mma (plgpu.tcgen05_mma)"
    } else {
      "tcgen05.mma (plgpu.tcgen05_mma)"
    };
    check_legacy_mma(self.id(), expected, true, kernel, ctx)
  }
}

pub struct LegacyMmaOnHopperPlusRule;

impl Rule for LegacyMmaOnHopperPlusRule {
  fn id(&self) -> &str {
    "legacy-mma-on-hopper-plus"
  }
  fn summary(&self) -> &str {
    "Opt-in (strict): flags warp-level mma.sync on Hopper (sm_90a) where wgmma is faster"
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
    if !ctx.arch.has_wgmma() {
      return Vec::new();
    }
    check_legacy_mma(self.id(), "wgmma.mma_async (plgpu.wgmma)", false, kernel, ctx)
  }
}
