//! 32-lane PTX instruction evaluator for `WarpSim`.

use crate::ir::{DataType, Instruction, KernelIr, Operand, StateSpace};

use super::{
  build_rpo_pos, canonical_sym_base, Lanes, RegSlot, RegTags, RegVal, ValKind, WarpCompactPlan,
  WarpSim, WarpState, TAG_ACC_BIT,
};

#[inline]
fn cvt_dtypes(inst: &Instruction<'_>) -> (Option<DataType>, Option<DataType>) {
  let mut dt_first: Option<DataType> = None;
  let mut dt_last: Option<DataType> = None;
  for m in inst.modifiers() {
    if let Some(dt) = DataType::parse(m) {
      if dt_first.is_none() {
        dt_first = Some(dt);
      }
      dt_last = Some(dt);
    }
  }
  let dst_dt = dt_first.or(inst.dtype);
  let src_dt = dt_last.or(dst_dt);
  (dst_dt, src_dt)
}

fn can_produce_non_unknown(inst: &Instruction<'_>) -> bool {
  match inst.opcode {
    "mov" | "cvta" | "not" | "lop3" | "prmt" | "selp" | "shfl" | "elect" => true,
    "cvt" => {
      let (dst_dt, src_dt) = cvt_dtypes(inst);
      !(dst_dt.is_some_and(DataType::is_float) || src_dt.is_some_and(DataType::is_float))
    }
    "add" | "sub" | "mul" | "and" | "or" | "xor" | "shl" | "shr" | "div" | "rem" => {
      inst.dtype == Some(DataType::Pred)
        || (!inst.dtype.is_some_and(DataType::is_float) && inst.dtype.map_or(32, DataType::bit_width) <= 64)
    }
    "mad" => !inst.dtype.is_some_and(DataType::is_float) && inst.dtype.map_or(32, DataType::bit_width) <= 64,
    "setp" => {
      inst.predicate.is_none() && inst.operands.len() == 3 && !inst.dtype.is_some_and(DataType::is_float)
    }
    "ld" => inst.state_space == StateSpace::Param,
    _ => false,
  }
}

impl WarpCompactPlan {
  pub(crate) fn build(kernel: &KernelIr<'_>, include_tc_seeds: bool) -> Self {
    let num_regs = kernel.scoped_regs.num_regs;
    let n_inst = kernel.instructions.len();
    let mut reg_map = vec![u32::MAX; num_regs];
    let mut inst_active = vec![false; n_inst];
    if num_regs == 0 || n_inst == 0 {
      return Self { reg_map, num_slots: 0, rpo_pos: build_rpo_pos(kernel), inst_active };
    }

    // Build flat CSR `reg -> defining instructions` from `scoped_regs` CSR (zero HashMap lookups).
    let sr = &kernel.scoped_regs;
    let mut def_counts = vec![0u32; num_regs];
    let mut has_non_unknown_def = vec![false; num_regs];
    let mut inst_can_produce = vec![false; n_inst];
    for (idx, inst) in kernel.instructions.iter().enumerate() {
      let can_prod = can_produce_non_unknown(inst);
      inst_can_produce[idx] = can_prod;
      for &packed in sr.inst_defs(idx) {
        let raw_id = (packed >> 1) as usize;
        def_counts[raw_id] += 1;
        if can_prod {
          has_non_unknown_def[raw_id] = true;
        }
      }
    }
    let mut def_offs = Vec::with_capacity(num_regs + 1);
    let mut total_defs = 0u32;
    for &c in &def_counts {
      def_offs.push(total_defs);
      total_defs += c;
    }
    def_offs.push(total_defs);
    let mut def_insts = vec![0u32; total_defs as usize];
    let mut cursor = def_offs[..num_regs].to_vec();
    for idx in 0..n_inst {
      for &packed in sr.inst_defs(idx) {
        let raw_id = (packed >> 1) as usize;
        let pos = cursor[raw_id] as usize;
        def_insts[pos] = idx as u32;
        cursor[raw_id] += 1;
      }
    }

    // Backward slice from SMEM addr/predicates, branch/exit predicates, and (optionally) TC ops.
    let mut needed = vec![false; num_regs];
    let mut worklist: Vec<usize> = Vec::with_capacity(256);
    let mark = |raw_id: usize, needed: &mut [bool], worklist: &mut Vec<usize>| {
      if !needed[raw_id] {
        needed[raw_id] = true;
        worklist.push(raw_id);
      }
    };
    let seed_dup_regs = |op: &Operand<'_>, sc: usize, needed: &mut [bool], worklist: &mut Vec<usize>| {
      let mut seen: [&str; 16] = [""; 16];
      let mut n_seen = 0usize;
      op.for_each_reg(|r| {
        let is_dup = seen[..n_seen].contains(&r);
        if is_dup || n_seen >= seen.len() {
          if let Some(id) = sr.lookup(r, sc) {
            mark(id, needed, worklist);
          }
        } else {
          seen[n_seen] = r;
          n_seen += 1;
        }
      });
    };
    for (idx, inst) in kernel.instructions.iter().enumerate() {
      let sc = kernel.inst_scopes[idx];
      let is_smem = !include_tc_seeds
        && ((matches!(inst.opcode, "ld" | "st") && inst.state_space == StateSpace::Shared)
          || matches!(inst.opcode, "ldmatrix" | "stmatrix"));
      let is_ctrl = matches!(inst.opcode, "bra" | "ret" | "exit" | "trap");
      let is_tc_mat = include_tc_seeds && matches!(inst.opcode, "ldmatrix" | "stmatrix");
      if is_smem || is_ctrl || include_tc_seeds {
        let pid = sr.inst_pred_id[idx];
        if pid != u32::MAX {
          mark(pid as usize, &mut needed, &mut worklist);
        }
      }
      if is_smem || is_tc_mat {
        for op in &inst.operands {
          if matches!(op, Operand::Mem(_)) {
            op.for_each_reg(|r| {
              if let Some(id) = sr.lookup(r, sc) {
                mark(id, &mut needed, &mut worklist);
              }
            });
          }
        }
      }
      if include_tc_seeds {
        if inst.opcode == "stmatrix" {
          if let Some(src_op) = inst.operands.get(1) {
            seed_dup_regs(src_op, sc, &mut needed, &mut worklist);
          }
        } else if inst.opcode == "mma" && inst.operands.len() >= 4 {
          seed_dup_regs(&inst.operands[1], sc, &mut needed, &mut worklist);
          seed_dup_regs(&inst.operands[2], sc, &mut needed, &mut worklist);
        }
      }
    }

    while let Some(r) = worklist.pop() {
      if !has_non_unknown_def[r] {
        continue;
      }
      for &inst_u32 in &def_insts[def_offs[r] as usize..def_offs[r + 1] as usize] {
        let idx = inst_u32 as usize;
        let pid = sr.inst_pred_id[idx];
        if pid != u32::MAX {
          mark(pid as usize, &mut needed, &mut worklist);
        }
        if inst_can_produce[idx] {
          for &sid in sr.inst_uses(idx) {
            mark(sid as usize, &mut needed, &mut worklist);
          }
        }
      }
    }

    let mut num_slots = 0usize;
    for raw_id in 0..num_regs {
      if needed[raw_id] && has_non_unknown_def[raw_id] {
        reg_map[raw_id] = num_slots as u32;
        num_slots += 1;
        for &inst_u32 in &def_insts[def_offs[raw_id] as usize..def_offs[raw_id + 1] as usize] {
          inst_active[inst_u32 as usize] = true;
        }
      }
    }
    Self { reg_map, num_slots, rpo_pos: build_rpo_pos(kernel), inst_active }
  }
}

impl<'a> WarpSim<'a> {
  fn init(
    kernel: &'a KernelIr<'a>,
    warp_id: u32,
    reg_map: Option<&'a [u32]>,
    num_slots: usize,
    track_tags: bool,
  ) -> Self {
    let cta_dims = match kernel.directives.reqntid.or(kernel.directives.maxntid) {
      Some(d) => [u64::from(d[0].max(1)), u64::from(d[1].max(1)), u64::from(d[2].max(1))],
      None => [u64::from(warp_id).saturating_add(1).saturating_mul(32).max(128), 1, 1],
    };
    Self {
      warp_id: u64::from(warp_id),
      cta_dims,
      scoped_regs: &kernel.scoped_regs,
      reg_map,
      lane_pool: Vec::with_capacity(64),
      state: WarpState::new(num_slots, track_tags),
      next_anon_base: 1,
      track_tags,
    }
  }

  pub(crate) fn new(kernel: &'a KernelIr<'a>, warp_id: u32, track_tags: bool) -> Self {
    Self::init(kernel, warp_id, None, kernel.scoped_regs.num_regs, track_tags)
  }

  pub(crate) fn new_compact(kernel: &'a KernelIr<'a>, plan: &'a WarpCompactPlan, warp_id: u32) -> Self {
    Self::init(kernel, warp_id, Some(&plan.reg_map), plan.num_slots, false)
  }

  #[inline]
  fn expand_val(&self, v: RegVal) -> RegSlot {
    v.expand(&self.lane_pool)
  }

  #[inline]
  fn intern_slot(&mut self, s: RegSlot) -> RegVal {
    RegVal::intern(s, &mut self.lane_pool)
  }

  #[inline]
  pub(crate) fn lookup(&self, r: &str, sc: usize) -> Option<usize> {
    let raw = self.scoped_regs.lookup(r, sc)?;
    match self.reg_map {
      Some(map) => {
        let m = map[raw];
        (m != u32::MAX).then_some(m as usize)
      }
      None => Some(raw),
    }
  }

  #[inline]
  fn alloc_anon_base(&mut self) -> u16 {
    let b = self.next_anon_base;
    self.next_anon_base = if b >= 0x7FFE { 1 } else { b + 1 };
    b
  }

  fn eval_sym_expr_val(&self, expr: &str) -> RegVal {
    let s = expr.trim();
    let (inner, trailing) = if let Some(rest) = s.strip_prefix("generic(") {
      if let Some((inside, after)) = rest.split_once(')') {
        (inside.trim(), after.trim())
      } else {
        (s, "")
      }
    } else {
      (s, "")
    };
    let split_pos = inner.find(['+', '-']).unwrap_or(inner.len());
    let sym = inner[..split_pos].trim();
    if sym.is_empty() {
      return RegVal::Unknown;
    }
    let sum_terms = |part: &str| -> u64 {
      let mut acc = 0i64;
      let bytes = part.as_bytes();
      let mut i = 0;
      while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
          i += 1;
        }
        if i >= bytes.len() {
          break;
        }
        let mut sign = 1i64;
        while i < bytes.len() && matches!(bytes[i], b'+' | b'-' | b' ' | b'\t') {
          if bytes[i] == b'-' {
            sign = -sign;
          }
          i += 1;
        }
        let start = i;
        while i < bytes.len() && !matches!(bytes[i], b'+' | b'-') {
          i += 1;
        }
        if let Some(v) = crate::ir::parse_ptx_int(part[start..i].trim()) {
          acc = acc.wrapping_add(v.wrapping_mul(sign));
        }
      }
      acc as u64
    };
    let off = sum_terms(&inner[split_pos..]).wrapping_add(sum_terms(trailing));
    RegVal::UniformBase(canonical_sym_base(sym), off)
  }

  #[inline]
  fn eval_reg_val(&self, r: &str, sc: usize) -> Option<RegVal> {
    let [nx, ny, nz] = self.cta_dims;
    match r {
      "%laneid" | "%tid.x" | "%tid.y" | "%tid.z" | "%lanemask_lt" => None,
      "%ctaid.x" | "%ctaid.y" | "%ctaid.z" => Some(RegVal::Uniform(0)),
      "%warpid" => Some(RegVal::Uniform(self.warp_id)),
      "%nwarpid" => {
        let cta_threads = nx.saturating_mul(ny).saturating_mul(nz);
        Some(RegVal::Uniform((cta_threads / 32).max(1)))
      }
      "%ntid.x" => Some(RegVal::Uniform(nx)),
      "%ntid.y" => Some(RegVal::Uniform(ny)),
      "%ntid.z" => Some(RegVal::Uniform(nz)),
      _ => Some(self.lookup(r, sc).map_or(RegVal::Unknown, |id| self.state.reg_vals[id])),
    }
  }

  #[inline]
  fn eval_operand_val(&self, op: &Operand<'a>, sc: usize) -> Option<RegVal> {
    if let Some(v) = op.as_i64() {
      return Some(RegVal::Uniform(v as u64));
    }
    match op {
      Operand::Reg(r) => self.eval_reg_val(r, sc),
      Operand::Ident(sym) => Some(self.eval_sym_expr_val(sym)),
      Operand::SymExpr(expr) => Some(self.eval_sym_expr_val(expr)),
      _ => Some(RegVal::Unknown),
    }
  }

  fn eval_operand(&self, op: &Operand<'a>, sc: usize) -> RegSlot {
    if let Some(v) = op.as_i64() {
      return RegSlot { kind: ValKind::Concrete, lanes: Lanes::splat(v as u64) };
    }
    match op {
      Operand::Reg(r) => self.eval_reg_name(r, sc),
      Operand::Ident(sym) => self.expand_val(self.eval_sym_expr_val(sym)),
      Operand::SymExpr(expr) => self.expand_val(self.eval_sym_expr_val(expr)),
      _ => RegSlot::default(),
    }
  }

  #[inline]
  fn eval_reg_name(&self, r: &str, sc: usize) -> RegSlot {
    let [nx, ny, nz] = self.cta_dims;
    let cta_threads = nx.saturating_mul(ny).saturating_mul(nz);
    let base = self.warp_id * 32;
    match r {
      "%laneid" => RegSlot { kind: ValKind::Concrete, lanes: Lanes::lane_ids() },
      "%tid.x" => RegSlot { kind: ValKind::Concrete, lanes: Lanes::from_fn(|i| (base + i as u64) % nx) },
      "%tid.y" => RegSlot { kind: ValKind::Concrete, lanes: Lanes::from_fn(|i| ((base + i as u64) / nx) % ny) },
      "%tid.z" => RegSlot {
        kind: ValKind::Concrete,
        lanes: Lanes::from_fn(|i| ((base + i as u64) / (nx * ny)) % nz),
      },
      "%ctaid.x" | "%ctaid.y" | "%ctaid.z" => {
        RegSlot { kind: ValKind::Concrete, lanes: Lanes::splat(0) }
      }
      "%warpid" => RegSlot { kind: ValKind::Concrete, lanes: Lanes::splat(self.warp_id) },
      "%nwarpid" => RegSlot { kind: ValKind::Concrete, lanes: Lanes::splat((cta_threads / 32).max(1)) },
      "%ntid.x" => RegSlot { kind: ValKind::Concrete, lanes: Lanes::splat(nx) },
      "%ntid.y" => RegSlot { kind: ValKind::Concrete, lanes: Lanes::splat(ny) },
      "%ntid.z" => RegSlot { kind: ValKind::Concrete, lanes: Lanes::splat(nz) },
      "%lanemask_lt" => {
        let mut a = [0u64; 32];
        for (i, slot) in a.iter_mut().enumerate() {
          *slot = (1u64 << i) - 1;
        }
        RegSlot { kind: ValKind::Concrete, lanes: Lanes(a) }
      }
      _ => self.lookup(r, sc).map_or(RegSlot::default(), |id| self.expand_val(self.state.reg_vals[id])),
    }
  }

  pub(crate) fn eval_mem_addr(&self, op: &Operand<'a>, sc: usize) -> Option<(u16, Lanes)> {
    let Operand::Mem(m) = op else {
      return None;
    };
    if m.extra_regs.is_some() {
      return None;
    }
    let delta = m.offset.unwrap_or(0) as u64;
    if let Some(reg) = m.base {
      let slot = self.eval_reg_name(reg, sc);
      match slot.kind {
        ValKind::BasePtr(b) => {
          let mut out = slot.lanes;
          for v in &mut out.0 {
            *v = v.wrapping_add(delta);
          }
          Some((b, out))
        }
        ValKind::Concrete => {
          let inner = m.raw.trim().trim_start_matches('[').trim_end_matches(']');
          let first = inner.split(['+', '-']).next().unwrap_or("").trim();
          let b = if !first.is_empty() && first != reg && !first.as_bytes()[0].is_ascii_digit() {
            canonical_sym_base(first)
          } else {
            0
          };
          let mut out = slot.lanes;
          for v in &mut out.0 {
            *v = v.wrapping_add(delta);
          }
          Some((b, out))
        }
        ValKind::Unknown => None,
      }
    } else {
      let inner = m.raw.trim().trim_start_matches('[').trim_end_matches(']');
      let sym = inner.split(['+', '-']).next().unwrap_or("").trim();
      let b = canonical_sym_base(sym);
      Some((b, Lanes::splat(delta)))
    }
  }

  #[inline]
  fn eval_pred_3val(&self, op: &Operand<'a>, sc: usize) -> (u32, u32) {
    match op {
      Operand::Reg(r) => self
        .lookup(r, sc)
        .map_or((0, 0), |id| (self.state.pred_known[id], self.state.pred_val[id])),
      Operand::NegReg(r) => self.lookup(r, sc).map_or((0, 0), |id| {
        let k = self.state.pred_known[id];
        (k, k & !self.state.pred_val[id])
      }),
      _ => match op.as_i64() {
        Some(0) => (0xFFFF_FFFFu32, 0),
        Some(_) => (0xFFFF_FFFFu32, 0xFFFF_FFFFu32),
        None => (0, 0),
      },
    }
  }

  #[inline]
  pub(crate) fn pred_must_true_false(&self, p: &crate::ir::Predicate<'_>, sc: usize) -> (u32, u32) {
    let Some(id) = self.lookup(p.reg, sc) else {
      return (0, 0);
    };
    let k = self.state.pred_known[id];
    let v = self.state.pred_val[id] & k;
    if p.negated { (k & !v, v) } else { (v, k & !v) }
  }

  /// Returns `(may_mask, must_mask)` of warp lanes that may / must execute `inst`.
  #[inline]
  pub(crate) fn exec_masks(&self, inst: &Instruction<'a>, sc: usize) -> (u32, u32) {
    let base = self.state.active_mask;
    match &inst.predicate {
      None => (base, base),
      Some(p) => {
        let (must_true, must_false) = self.pred_must_true_false(p, sc);
        (base & !must_false, base & must_true)
      }
    }
  }

  #[inline]
  pub(crate) fn active_mask_for(&self, inst: &Instruction<'a>, sc: usize) -> u32 {
    self.exec_masks(inst, sc).0
  }

  #[inline]
  fn clear_tags_masked(&mut self, id: usize, mask: u32) {
    if !self.track_tags {
      return;
    }
    if mask == 0xFFFF_FFFFu32 {
      self.state.reg_tags[id] = [[0u64; 8]; 32];
    } else {
      for (l, lane_t) in self.state.reg_tags[id].iter_mut().enumerate() {
        if (mask & (1u32 << l)) != 0 {
          *lane_t = [0u64; 8];
        }
      }
    }
  }

  #[inline]
  fn write_reg_val(&mut self, r: &str, sc: usize, val: RegVal, may_mask: u32, must_mask: u32) {
    let Some(id) = self.lookup(r, sc) else {
      return;
    };
    self.state.pred_known[id] = 0;
    self.state.pred_val[id] = 0;
    self.clear_tags_masked(id, may_mask);
    let uncertain = may_mask & !must_mask;
    if uncertain == 0 && (must_mask == 0xFFFF_FFFFu32 || must_mask == self.state.active_mask) {
      self.state.reg_vals[id] = val;
    } else if may_mask != 0 {
      if self.state.reg_vals[id] == val {
        return;
      }
      let slot = self.expand_val(val);
      self.merge_write_slot(id, slot, must_mask, uncertain);
    }
  }

  #[inline]
  fn merge_write_slot(&mut self, id: usize, val: RegSlot, must_mask: u32, uncertain: u32) {
    let cur = self.expand_val(self.state.reg_vals[id]);
    if cur.kind == val.kind && cur.kind != ValKind::Unknown {
      let mut ok = true;
      let mut merged = cur;
      for l in 0..32 {
        let bit = 1u32 << l;
        if (uncertain & bit) != 0 && cur.lanes.0[l] != val.lanes.0[l] {
          ok = false;
          break;
        }
        if (must_mask & bit) != 0 {
          merged.lanes.0[l] = val.lanes.0[l];
        }
      }
      self.state.reg_vals[id] = if ok { self.intern_slot(merged) } else { RegVal::Unknown };
    } else {
      self.state.reg_vals[id] = RegVal::Unknown;
    }
  }

  #[inline]
  fn write_reg(&mut self, r: &str, sc: usize, val: RegSlot, may_mask: u32, must_mask: u32) {
    let Some(id) = self.lookup(r, sc) else {
      return;
    };
    self.state.pred_known[id] = 0;
    self.state.pred_val[id] = 0;
    self.clear_tags_masked(id, may_mask);
    let uncertain = may_mask & !must_mask;
    if uncertain == 0 && (must_mask == 0xFFFF_FFFFu32 || must_mask == self.state.active_mask) {
      self.state.reg_vals[id] = self.intern_slot(val);
    } else if may_mask != 0 {
      self.merge_write_slot(id, val, must_mask, uncertain);
    }
  }

  #[inline]
  fn clear_pred(&mut self, r: &str, sc: usize) {
    if let Some(id) = self.lookup(r, sc) {
      self.state.pred_known[id] = 0;
      self.state.pred_val[id] = 0;
    }
  }

  pub(crate) fn step_inst(&mut self, inst: &Instruction<'a>, sc: usize) {
    let (may_mask, must_mask) = self.exec_masks(inst, sc);
    if may_mask == 0 {
      return;
    }
    match inst.opcode {
      "mov" => self.step_mov(inst, sc, may_mask, must_mask),
      "cvta" => {
        if let (Some(Operand::Reg(dst)), Some(src)) = (inst.operands.first(), inst.operands.get(1)) {
          if let Some(mut v) = self.eval_operand_val(src, sc) {
            if v == RegVal::Unknown {
              v = RegVal::UniformBase(self.alloc_anon_base(), 0);
            }
            self.write_reg_val(dst, sc, v, may_mask, must_mask);
          } else {
            let v = self.eval_operand(src, sc);
            self.write_reg(dst, sc, v, may_mask, must_mask);
          }
        }
      }
      "cvt" => self.step_cvt(inst, sc, may_mask, must_mask),
      "add" | "sub" | "mul" | "and" | "or" | "xor" | "shl" | "shr" | "div" | "rem" => {
        let saved_tags = if self.track_tags && inst.dtype.is_some_and(DataType::is_float) {
          self.find_acc_src_id(inst, sc).map(|sid| self.state.reg_tags[sid])
        } else {
          None
        };
        self.step_binop(inst, sc, may_mask, must_mask);
        if let (Some(Operand::Reg(dst)), Some(tags)) = (inst.operands.first(), saved_tags) {
          if let Some(did) = self.lookup(dst, sc) {
            self.write_tags_masked(did, &tags, may_mask, must_mask);
          }
        }
      }
      "fma" | "max" | "min" => {
        let acc_sid = if self.track_tags && inst.dtype.is_some_and(DataType::is_float) {
          self.find_acc_src_id(inst, sc)
        } else {
          None
        };
        let saved_tags = acc_sid.map(|sid| self.state.reg_tags[sid]);
        inst.for_each_dst_reg(|d| self.write_reg(d, sc, RegSlot::default(), may_mask, must_mask));
        if let (Some(Operand::Reg(dst)), Some(tags)) = (inst.operands.first(), saved_tags) {
          if let Some(did) = self.lookup(dst, sc) {
            self.write_tags_masked(did, &tags, may_mask, must_mask);
          }
        }
      }
      "mad" => self.step_mad(inst, sc, may_mask, must_mask),
      "not" => {
        if let (Some(Operand::Reg(dst)), Some(src)) = (inst.operands.first(), inst.operands.get(1)) {
          if inst.dtype == Some(DataType::Pred) {
            if inst.predicate.is_none() {
              if let Some(did) = self.lookup(dst, sc) {
                let (k, v) = self.eval_pred_3val(src, sc);
                self.state.pred_known[did] = k;
                self.state.pred_val[did] = k & !v;
                return;
              }
            }
            self.write_reg(dst, sc, RegSlot::default(), may_mask, must_mask);
            return;
          }
          let v = self.eval_operand(src, sc);
          if v.kind == ValKind::Concrete {
            let bits = inst.dtype.map_or(32, DataType::bit_width);
            let mut l = v.lanes;
            for x in &mut l.0 {
              *x = mask_int(!*x, bits, false);
            }
            self.write_reg(dst, sc, RegSlot { kind: ValKind::Concrete, lanes: l }, may_mask, must_mask);
          } else {
            self.write_reg(dst, sc, RegSlot::default(), may_mask, must_mask);
          }
        }
      }
      "lop3" => self.step_lop3(inst, sc, may_mask, must_mask),
      "prmt" => self.step_prmt(inst, sc, may_mask, must_mask),
      "setp" => self.step_setp(inst, sc),
      "selp" => self.step_selp(inst, sc, may_mask, must_mask),
      "shfl" => self.step_shfl(inst, sc, may_mask, must_mask),
      "ld" => {
        if inst.state_space == StateSpace::Param {
          if let Some(Operand::Reg(dst)) = inst.operands.first() {
            let b = self.alloc_anon_base();
            self.write_reg_val(dst, sc, RegVal::UniformBase(b, 0), may_mask, must_mask);
          } else {
            inst.for_each_dst_reg(|d| self.write_reg_val(d, sc, RegVal::Unknown, may_mask, must_mask));
          }
        } else {
          inst.for_each_dst_reg(|d| self.write_reg_val(d, sc, RegVal::Unknown, may_mask, must_mask));
        }
      }
      "elect" => {
        let pred = match inst.operands.first() {
          Some(Operand::RegPair(pair)) => {
            let (r0, p) = **pair;
            self.write_reg(r0, sc, RegSlot::default(), may_mask, must_mask);
            Some(p)
          }
          Some(Operand::Reg(p)) => Some(*p),
          _ => None,
        };
        if let Some(p) = pred {
          if let Some(id) = self.lookup(p, sc) {
            let eff_opt = if inst.predicate.is_none() {
              match inst.operands.get(1).map(|o| self.eval_operand(o, sc)) {
                None => Some(self.state.active_mask),
                Some(s) if s.kind == ValKind::Concrete && s.lanes.0.iter().all(|&v| v == s.lanes.0[0]) => {
                  Some((s.lanes.0[0] as u32) & self.state.active_mask)
                }
                _ => None,
              }
            } else {
              None
            };
            if let Some(eff) = eff_opt {
              if eff == 0 {
                self.state.pred_known[id] = 0xFFFF_FFFFu32;
                self.state.pred_val[id] = 0;
              } else if self.state.active_mask == 0xFFFF_FFFFu32 {
                self.state.pred_known[id] = 0xFFFF_FFFFu32;
                self.state.pred_val[id] = 1u32 << eff.trailing_zeros();
              } else if eff.count_ones() == 1 {
                self.state.pred_known[id] = 0xFFFF_FFFFu32;
                self.state.pred_val[id] = eff;
              } else {
                // Narrowed active_mask may over-approximate dynamic branches; lanes outside `eff`
                // are known-false while lanes inside `eff` stay unknown so elected work is never dropped.
                self.state.pred_known[id] = !eff;
                self.state.pred_val[id] = 0;
              }
            } else {
              self.state.pred_known[id] = 0;
              self.state.pred_val[id] = 0;
            }
          }
        }
      }
      _ => {
        inst.for_each_dst_reg(|d| self.write_reg_val(d, sc, RegVal::Unknown, may_mask, must_mask));
      }
    }
  }

  #[inline]
  fn write_tags_masked(&mut self, did: usize, src: &RegTags, may_mask: u32, must_mask: u32) {
    if must_mask == 0xFFFF_FFFFu32 {
      self.state.reg_tags[did] = *src;
    } else {
      for (l, (dst_l, src_l)) in self.state.reg_tags[did].iter_mut().zip(src.iter()).enumerate() {
        let bit = 1u32 << l;
        if (must_mask & bit) != 0 {
          *dst_l = *src_l;
        } else if (may_mask & bit) != 0 && *dst_l != *src_l {
          *dst_l = [0u64; 8];
        }
      }
    }
  }

  fn step_cvt(&mut self, inst: &Instruction<'a>, sc: usize, may_mask: u32, must_mask: u32) {
    let (Some(Operand::Reg(dst)), Some(src)) = (inst.operands.first(), inst.operands.get(1)) else {
      return;
    };
    let (dst_dt, src_dt) = cvt_dtypes(inst);
    let is_fp = dst_dt.is_some_and(DataType::is_float) || src_dt.is_some_and(DataType::is_float);

    let out = if is_fp {
      RegSlot::default()
    } else {
      let v = self.eval_operand(src, sc);
      if v.kind == ValKind::Concrete {
        let src_bits = src_dt.map_or(32, DataType::bit_width);
        let src_signed = matches!(src_dt, Some(DataType::S8 | DataType::S16 | DataType::S32 | DataType::S64));
        let dst_bits = dst_dt.map_or(32, DataType::bit_width);
        let dst_signed = matches!(dst_dt, Some(DataType::S8 | DataType::S16 | DataType::S32 | DataType::S64));
        let lanes = Lanes::from_fn(|l| {
          let narrowed =
            if src_signed { sext(v.lanes.0[l], src_bits) as u64 } else { mask_int(v.lanes.0[l], src_bits, false) };
          mask_int(narrowed, dst_bits, dst_signed)
        });
        RegSlot { kind: ValKind::Concrete, lanes }
      } else {
        v
      }
    };

    let new_tags = if self.track_tags {
      if let (Operand::Reg(s1), Some(Operand::Reg(s2))) = (src, inst.operands.get(2)) {
        if let (Some(id1), Some(id2)) = (self.lookup(s1, sc), self.lookup(s2, sc)) {
          let half_bytes = (dst_dt.map_or(32, DataType::bit_width) / 16).clamp(1, 4) as usize;
          let mut packed = [[0u64; 8]; 32];
          for (l, dst_l) in packed.iter_mut().enumerate() {
            let t1 = &self.state.reg_tags[id1][l];
            let t2 = &self.state.reg_tags[id2][l];
            dst_l[..half_bytes].copy_from_slice(&t2[..half_bytes]);
            dst_l[half_bytes..2 * half_bytes].copy_from_slice(&t1[..half_bytes]);
          }
          Some(packed)
        } else {
          None
        }
      } else if let Operand::Reg(sr) = src {
        self.lookup(sr, sc).map(|sid| self.state.reg_tags[sid])
      } else {
        None
      }
    } else {
      None
    };

    self.write_reg(dst, sc, out, may_mask, must_mask);
    if let (Some(did), Some(tags)) = (self.lookup(dst, sc), new_tags) {
      self.write_tags_masked(did, &tags, may_mask, must_mask);
    }
  }

  fn step_mov(&mut self, inst: &Instruction<'a>, sc: usize, may_mask: u32, must_mask: u32) {
    let (Some(op0), Some(op1)) = (inst.operands.first(), inst.operands.get(1)) else {
      return;
    };
    match (op0, op1) {
      (Operand::Reg(dst), src) => {
        if inst.dtype == Some(DataType::Pred) {
          if inst.predicate.is_none() {
            if let Some(did) = self.lookup(dst, sc) {
              let (k, v) = self.eval_pred_3val(src, sc);
              self.state.pred_known[did] = k;
              self.state.pred_val[did] = v & k;
              return;
            }
          }
          self.write_reg(dst, sc, RegSlot::default(), may_mask, must_mask);
          return;
        }
        match src {
          Operand::Vec(regs) if regs.len() == 2 || regs.len() == 4 => {
            let n_lanes = regs.len();
            let total_bits = inst.dtype.map_or(32, DataType::bit_width);
            let shift = (total_bits / (n_lanes as u32)).max(8) as usize;
            let low_mask = if shift >= 64 { u64::MAX } else { (1u64 << shift) - 1 };
            let mut all_concrete = total_bits <= 64;
            let mut slots = [RegSlot::default(); 4];
            for (i, r) in regs.iter().enumerate() {
              slots[i] = self.eval_reg_name(r, sc);
              if slots[i].kind != ValKind::Concrete {
                all_concrete = false;
              }
            }
            let val = if all_concrete {
              RegSlot {
                kind: ValKind::Concrete,
                lanes: Lanes::from_fn(|l| {
                  let mut acc = 0u64;
                  for (i, s) in slots.iter().enumerate().take(n_lanes) {
                    let sh = i * shift;
                    if sh < 64 {
                      acc |= (s.lanes.0[l] & low_mask) << sh;
                    }
                  }
                  acc
                }),
              }
            } else {
              RegSlot::default()
            };
            let packed = if self.track_tags {
              let bytes_per = (shift / 8).min(8);
              let mut ids = [None; 4];
              for (i, r) in regs.iter().enumerate() {
                ids[i] = self.lookup(r, sc);
              }
              let mut out = [[0u64; 8]; 32];
              for (l, dst_t) in out.iter_mut().enumerate() {
                for (i, &id_opt) in ids.iter().enumerate().take(n_lanes) {
                  let dst_off = i * bytes_per;
                  let n_copy = bytes_per.min(8usize.saturating_sub(dst_off));
                  if let Some(id) = id_opt {
                    dst_t[dst_off..dst_off + n_copy].copy_from_slice(&self.state.reg_tags[id][l][..n_copy]);
                  }
                }
              }
              Some(out)
            } else {
              None
            };
            self.write_reg(dst, sc, val, may_mask, must_mask);
            if let (Some(did), Some(tags)) = (self.lookup(dst, sc), packed) {
              self.write_tags_masked(did, &tags, may_mask, must_mask);
            }
          }
          _ => {
            if !self.track_tags {
              if let Some(val) = self.eval_operand_val(src, sc) {
                self.write_reg_val(dst, sc, val, may_mask, must_mask);
              } else {
                let v = self.eval_operand(src, sc);
                self.write_reg(dst, sc, v, may_mask, must_mask);
              }
              return;
            }
            let src_id = if let Operand::Reg(sr) = src { self.lookup(sr, sc) } else { None };
            let did_opt = self.lookup(dst, sc);
            if src_id.is_some() && src_id == did_opt {
              return;
            }
            let src_tags = src_id.map(|sid| self.state.reg_tags[sid]);
            if let Some(val) = self.eval_operand_val(src, sc) {
              self.write_reg_val(dst, sc, val, may_mask, must_mask);
            } else {
              let v = self.eval_operand(src, sc);
              self.write_reg(dst, sc, v, may_mask, must_mask);
            }
            if let (Some(did), Some(tags)) = (did_opt, src_tags) {
              self.write_tags_masked(did, &tags, may_mask, must_mask);
            }
          }
        }
      }
      (Operand::Vec(dsts), Operand::Reg(src)) if !dsts.is_empty() => {
        let v = self.eval_reg_name(src, sc);
        let total_bits = inst.dtype.map_or(32, DataType::bit_width);
        let shift = (total_bits / (dsts.len() as u32)).max(8) as usize;
        let lane_mask = if shift >= 64 { u64::MAX } else { (1u64 << shift) - 1 };
        let src_tags = if self.track_tags {
          self.lookup(src, sc).map(|sid| self.state.reg_tags[sid])
        } else {
          None
        };
        let bytes_per = (shift / 8).min(8);
        for (i, d) in dsts.iter().enumerate() {
          let sh = i * shift;
          let dv = if total_bits <= 64 && v.kind == ValKind::Concrete && sh < 64 {
            RegSlot {
              kind: ValKind::Concrete,
              lanes: Lanes::from_fn(|l| (v.lanes.0[l] >> sh) & lane_mask),
            }
          } else {
            RegSlot::default()
          };
          self.write_reg(d, sc, dv, may_mask, must_mask);
          if let (Some(did), Some(src_t)) = (self.lookup(d, sc), src_tags.as_ref()) {
            let mut unpacked = [[0u64; 8]; 32];
            for (l, src_l) in src_t.iter().enumerate() {
              for (bi, slot) in unpacked[l].iter_mut().enumerate().take(bytes_per) {
                let src_bi = i * bytes_per + bi;
                if src_bi < 8 {
                  *slot = src_l[src_bi];
                }
              }
            }
            self.write_tags_masked(did, &unpacked, may_mask, must_mask);
          }
        }
      }
      _ => {}
    }
  }

  fn step_binop(&mut self, inst: &Instruction<'a>, sc: usize, may_mask: u32, must_mask: u32) {
    let (Some(Operand::Reg(dst)), Some(op1), Some(op2)) =
      (inst.operands.first(), inst.operands.get(1), inst.operands.get(2))
    else {
      return;
    };
    if inst.dtype == Some(DataType::Pred) && matches!(inst.opcode, "and" | "or" | "xor") {
      if inst.predicate.is_none() {
        if let Some(did) = self.lookup(dst, sc) {
          let (ka, va) = self.eval_pred_3val(op1, sc);
          let (kb, vb) = self.eval_pred_3val(op2, sc);
          let (k_out, v_out) = match inst.opcode {
            "and" => {
              let k0 = (ka & !va) | (kb & !vb);
              let k1 = (ka & va) & (kb & vb);
              (k0 | k1, k1)
            }
            "or" => {
              let k1 = (ka & va) | (kb & vb);
              let k0 = (ka & !va) & (kb & !vb);
              (k0 | k1, k1)
            }
            _ => {
              let k = ka & kb;
              (k, k & (va ^ vb))
            }
          };
          self.state.pred_known[did] = k_out;
          self.state.pred_val[did] = v_out;
          return;
        }
      }
      self.write_reg(dst, sc, RegSlot::default(), may_mask, must_mask);
      return;
    }

    if inst.dtype.is_some_and(DataType::is_float) {
      self.write_reg(dst, sc, RegSlot::default(), may_mask, must_mask);
      return;
    }

    let bits = inst.dtype.map_or(32, DataType::bit_width);
    if bits > 64 {
      self.write_reg_val(dst, sc, RegVal::Unknown, may_mask, must_mask);
      return;
    }
    let signed = matches!(inst.dtype, Some(DataType::S8 | DataType::S16 | DataType::S32 | DataType::S64));
    let is_wide = inst.opcode == "mul" && inst.has_exact_mod("wide");
    let is_hi = inst.opcode == "mul" && inst.has_exact_mod("hi");
    let out_bits = if is_wide { (bits * 2).min(64) } else { bits };

    // Fast scalar/unknown path avoiding 256-byte `Lanes` expand + 32-lane loop + intern scan.
    let va = self.eval_operand_val(op1, sc);
    let vb = self.eval_operand_val(op2, sc);
    if matches!(va, Some(RegVal::Unknown)) || matches!(vb, Some(RegVal::Unknown)) {
      self.write_reg_val(dst, sc, RegVal::Unknown, may_mask, must_mask);
      return;
    }
    if let (Some(xa), Some(xb)) = (va, vb) {
      let fast: Option<RegVal> = match (inst.opcode, xa, xb) {
        ("add", RegVal::UniformBase(base, x), RegVal::Uniform(y))
        | ("add", RegVal::Uniform(y), RegVal::UniformBase(base, x)) => {
          Some(RegVal::UniformBase(base, mask_int(x.wrapping_add(y), out_bits, false)))
        }
        ("sub", RegVal::UniformBase(base, x), RegVal::Uniform(y)) => {
          Some(RegVal::UniformBase(base, mask_int(x.wrapping_sub(y), out_bits, false)))
        }
        ("sub", RegVal::UniformBase(b1, x), RegVal::UniformBase(b2, y)) if b1 == b2 => {
          Some(RegVal::Uniform(mask_int(x.wrapping_sub(y), out_bits, signed)))
        }
        ("xor", RegVal::UniformBase(base, x), RegVal::Uniform(y))
        | ("xor", RegVal::Uniform(y), RegVal::UniformBase(base, x))
          if y < 4096 =>
        {
          Some(RegVal::UniformBase(base, x ^ y))
        }
        (op, RegVal::Uniform(x), RegVal::Uniform(y)) => {
          Some(RegVal::Uniform(eval_binop_scalar(op, x, y, bits, signed, is_hi, out_bits)))
        }
        _ => None,
      };
      if let Some(val) = fast {
        self.write_reg_val(dst, sc, val, may_mask, must_mask);
        return;
      }
    }

    let a = va.map_or_else(|| self.eval_operand(op1, sc), |v| self.expand_val(v));
    let b = vb.map_or_else(|| self.eval_operand(op2, sc), |v| self.expand_val(v));

    let res = match (inst.opcode, a.kind, b.kind) {
      ("add", ValKind::BasePtr(base), ValKind::Concrete) => RegSlot {
        kind: ValKind::BasePtr(base),
        lanes: Lanes::zip_with(a.lanes, b.lanes, |x, y| mask_int(x.wrapping_add(y), out_bits, false)),
      },
      ("add", ValKind::Concrete, ValKind::BasePtr(base)) => RegSlot {
        kind: ValKind::BasePtr(base),
        lanes: Lanes::zip_with(b.lanes, a.lanes, |x, y| mask_int(x.wrapping_add(y), out_bits, false)),
      },
      ("sub", ValKind::BasePtr(base), ValKind::Concrete) => RegSlot {
        kind: ValKind::BasePtr(base),
        lanes: Lanes::zip_with(a.lanes, b.lanes, |x, y| mask_int(x.wrapping_sub(y), out_bits, false)),
      },
      ("sub", ValKind::BasePtr(b1), ValKind::BasePtr(b2)) if b1 == b2 => RegSlot {
        kind: ValKind::Concrete,
        lanes: Lanes::zip_with(a.lanes, b.lanes, |x, y| mask_int(x.wrapping_sub(y), out_bits, signed)),
      },
      ("xor", ValKind::BasePtr(base), ValKind::Concrete) if b.lanes.0.iter().all(|&v| v < 4096) => RegSlot {
        kind: ValKind::BasePtr(base),
        lanes: Lanes::zip_with(a.lanes, b.lanes, |x, y| x ^ y),
      },
      ("xor", ValKind::Concrete, ValKind::BasePtr(base)) if a.lanes.0.iter().all(|&v| v < 4096) => RegSlot {
        kind: ValKind::BasePtr(base),
        lanes: Lanes::zip_with(b.lanes, a.lanes, |x, y| x ^ y),
      },
      (op, ValKind::Concrete, ValKind::Concrete) => RegSlot {
        kind: ValKind::Concrete,
        lanes: Lanes::zip_with(a.lanes, b.lanes, |x, y| {
          eval_binop_scalar(op, x, y, bits, signed, is_hi, out_bits)
        }),
      },
      _ => RegSlot::default(),
    };
    self.write_reg(dst, sc, res, may_mask, must_mask);
  }

  fn step_mad(&mut self, inst: &Instruction<'a>, sc: usize, may_mask: u32, must_mask: u32) {
    let (Some(Operand::Reg(dst)), Some(op1), Some(op2), Some(op3)) = (
      inst.operands.first(),
      inst.operands.get(1),
      inst.operands.get(2),
      inst.operands.get(3),
    ) else {
      return;
    };
    if inst.dtype.is_some_and(DataType::is_float) {
      let saved_tags = if self.track_tags {
        self.find_acc_src_id(inst, sc).map(|sid| self.state.reg_tags[sid])
      } else {
        None
      };
      self.write_reg(dst, sc, RegSlot::default(), may_mask, must_mask);
      if let (Some(did), Some(tags)) = (self.lookup(dst, sc), saved_tags) {
        self.write_tags_masked(did, &tags, may_mask, must_mask);
      }
      return;
    }
    let bits = inst.dtype.map_or(32, DataType::bit_width);
    if bits > 64 {
      self.write_reg_val(dst, sc, RegVal::Unknown, may_mask, must_mask);
      return;
    }
    let va = self.eval_operand_val(op1, sc);
    let vb = self.eval_operand_val(op2, sc);
    let vc = self.eval_operand_val(op3, sc);
    if matches!(va, Some(RegVal::Unknown))
      || matches!(vb, Some(RegVal::Unknown))
      || matches!(vc, Some(RegVal::Unknown))
    {
      self.write_reg_val(dst, sc, RegVal::Unknown, may_mask, must_mask);
      return;
    }
    let signed = matches!(inst.dtype, Some(DataType::S8 | DataType::S16 | DataType::S32 | DataType::S64));
    let is_wide = inst.has_exact_mod("wide");
    let is_hi = inst.has_exact_mod("hi");
    let out_bits = if is_wide { (bits * 2).min(64) } else { bits };
    if let (Some(RegVal::Uniform(x)), Some(RegVal::Uniform(y)), Some(zc)) = (va, vb, vc) {
      match zc {
        RegVal::UniformBase(base, z) => {
          let prod = mask_int(eval_mul(x, y, bits, signed, is_hi), out_bits, signed);
          self.write_reg_val(
            dst,
            sc,
            RegVal::UniformBase(base, mask_int(z.wrapping_add(prod), out_bits, false)),
            may_mask,
            must_mask,
          );
          return;
        }
        RegVal::Uniform(z) => {
          let prod = eval_mul(x, y, bits, signed, is_hi);
          self.write_reg_val(
            dst,
            sc,
            RegVal::Uniform(mask_int(prod.wrapping_add(z), out_bits, signed)),
            may_mask,
            must_mask,
          );
          return;
        }
        _ => {}
      }
    }
    let a = va.map_or_else(|| self.eval_operand(op1, sc), |v| self.expand_val(v));
    let b = vb.map_or_else(|| self.eval_operand(op2, sc), |v| self.expand_val(v));
    let c = vc.map_or_else(|| self.eval_operand(op3, sc), |v| self.expand_val(v));
    let res = match (a.kind, b.kind, c.kind) {
      (ValKind::Concrete, ValKind::Concrete, ValKind::BasePtr(base)) => RegSlot {
        kind: ValKind::BasePtr(base),
        lanes: Lanes::from_fn(|i| {
          let prod = mask_int(eval_mul(a.lanes.0[i], b.lanes.0[i], bits, signed, is_hi), out_bits, signed);
          mask_int(c.lanes.0[i].wrapping_add(prod), out_bits, false)
        }),
      },
      (ValKind::Concrete, ValKind::Concrete, ValKind::Concrete) => RegSlot {
        kind: ValKind::Concrete,
        lanes: Lanes::from_fn(|i| {
          let prod = eval_mul(a.lanes.0[i], b.lanes.0[i], bits, signed, is_hi);
          mask_int(prod.wrapping_add(c.lanes.0[i]), out_bits, signed)
        }),
      },
      _ => RegSlot::default(),
    };
    self.write_reg(dst, sc, res, may_mask, must_mask);
  }

  fn step_lop3(&mut self, inst: &Instruction<'a>, sc: usize, may_mask: u32, must_mask: u32) {
    let (Some(Operand::Reg(dst)), Some(op1), Some(op2), Some(op3), Some(op4)) = (
      inst.operands.first(),
      inst.operands.get(1),
      inst.operands.get(2),
      inst.operands.get(3),
      inst.operands.get(4),
    ) else {
      return;
    };
    let Some(imm) = op4.as_i64() else {
      self.write_reg(dst, sc, RegSlot::default(), may_mask, must_mask);
      return;
    };
    let a = self.eval_operand(op1, sc);
    let b = self.eval_operand(op2, sc);
    let c = self.eval_operand(op3, sc);
    if a.kind == ValKind::Concrete && b.kind == ValKind::Concrete && c.kind == ValKind::Concrete {
      let lut = (imm & 0xFF) as u8;
      let lanes = Lanes::from_fn(|i| {
        u64::from(eval_lop3(a.lanes.0[i] as u32, b.lanes.0[i] as u32, c.lanes.0[i] as u32, lut))
      });
      self.write_reg(dst, sc, RegSlot { kind: ValKind::Concrete, lanes }, may_mask, must_mask);
    } else {
      self.write_reg(dst, sc, RegSlot::default(), may_mask, must_mask);
    }
  }

  fn step_prmt(&mut self, inst: &Instruction<'a>, sc: usize, may_mask: u32, must_mask: u32) {
    let (Some(Operand::Reg(dst)), Some(op1), Some(op2), Some(op3)) = (
      inst.operands.first(),
      inst.operands.get(1),
      inst.operands.get(2),
      inst.operands.get(3),
    ) else {
      return;
    };
    if inst
      .modifiers()
      .any(|m| matches!(m, "f4e" | "b4e" | "rc8" | "ecl" | "ecr" | "rc16"))
    {
      self.write_reg(dst, sc, RegSlot::default(), may_mask, must_mask);
      return;
    }
    let a = self.eval_operand(op1, sc);
    let b = self.eval_operand(op2, sc);
    let sel = self.eval_operand(op3, sc);
    let out_tags = if self.track_tags && sel.kind == ValKind::Concrete {
      let id_a = match op1 {
        Operand::Reg(r) => self.lookup(r, sc),
        _ => None,
      };
      let id_b = match op2 {
        Operand::Reg(r) => self.lookup(r, sc),
        _ => None,
      };
      let mut out = [[0u64; 8]; 32];
      for (l, dst_l) in out.iter_mut().enumerate() {
        let s = sel.lanes.0[l] as u32;
        for (bi, slot) in dst_l.iter_mut().enumerate().take(4) {
          let nib = ((s >> (bi * 4)) & 0xF) as usize;
          if (nib & 8) != 0 {
            *slot = 0;
          } else if nib < 4 {
            *slot = id_a.map_or(0, |id| self.state.reg_tags[id][l][nib]);
          } else {
            *slot = id_b.map_or(0, |id| self.state.reg_tags[id][l][nib - 4]);
          }
        }
      }
      Some(out)
    } else {
      None
    };

    if a.kind == ValKind::Concrete && b.kind == ValKind::Concrete && sel.kind == ValKind::Concrete {
      let lanes = Lanes::from_fn(|i| {
        u64::from(eval_prmt(a.lanes.0[i] as u32, b.lanes.0[i] as u32, sel.lanes.0[i] as u32))
      });
      self.write_reg(dst, sc, RegSlot { kind: ValKind::Concrete, lanes }, may_mask, must_mask);
    } else {
      self.write_reg(dst, sc, RegSlot::default(), may_mask, must_mask);
    }
    if let (Some(did), Some(tags)) = (self.lookup(dst, sc), out_tags) {
      self.write_tags_masked(did, &tags, may_mask, must_mask);
    }
  }

  fn step_setp(&mut self, inst: &Instruction<'a>, sc: usize) {
    let (dst, secondary_pred) = match inst.operands.first() {
      Some(Operand::Reg(d)) => (*d, None),
      Some(Operand::RegPair(pair)) => (pair.0, Some(pair.1)),
      _ => return,
    };
    let id = self.lookup(dst, sc);
    let qid = secondary_pred.and_then(|q| self.lookup(q, sc));
    if let Some(i) = id {
      self.state.pred_known[i] = 0;
      self.state.pred_val[i] = 0;
    }
    if let Some(qi) = qid {
      self.state.pred_known[qi] = 0;
      self.state.pred_val[qi] = 0;
    }
    if id.is_none() && qid.is_none() {
      return;
    }
    if inst.predicate.is_some()
      || inst.operands.len() != 3
      || inst.dtype.is_some_and(DataType::is_float)
    {
      return;
    }
    let (Some(op1), Some(op2)) = (inst.operands.get(1), inst.operands.get(2)) else {
      return;
    };
    let cmp = if inst.has_exact_mod("eq") {
      0
    } else if inst.has_exact_mod("ne") {
      1
    } else if inst.has_exact_mod("lt") || inst.has_exact_mod("lo") {
      2
    } else if inst.has_exact_mod("le") || inst.has_exact_mod("ls") {
      3
    } else if inst.has_exact_mod("gt") || inst.has_exact_mod("hi") {
      4
    } else if inst.has_exact_mod("ge") || inst.has_exact_mod("hs") {
      5
    } else {
      return;
    };
    let a = self.eval_operand(op1, sc);
    let b = self.eval_operand(op2, sc);
    if a.kind != ValKind::Concrete || b.kind != ValKind::Concrete {
      return;
    }
    let bits = inst.dtype.map_or(32, DataType::bit_width);
    let signed = matches!(inst.dtype, Some(DataType::S8 | DataType::S16 | DataType::S32 | DataType::S64));
    let mut m = 0u32;
    for l in 0..32 {
      let cond = if signed {
        let x = sext(a.lanes.0[l], bits);
        let y = sext(b.lanes.0[l], bits);
        match cmp {
          0 => x == y,
          1 => x != y,
          2 => x < y,
          3 => x <= y,
          4 => x > y,
          _ => x >= y,
        }
      } else {
        let x = mask_int(a.lanes.0[l], bits, false);
        let y = mask_int(b.lanes.0[l], bits, false);
        match cmp {
          0 => x == y,
          1 => x != y,
          2 => x < y,
          3 => x <= y,
          4 => x > y,
          _ => x >= y,
        }
      };
      if cond {
        m |= 1u32 << l;
      }
    }
    if let Some(i) = id {
      self.state.pred_known[i] = 0xFFFF_FFFFu32;
      self.state.pred_val[i] = m;
    }
    if let Some(qi) = qid {
      self.state.pred_known[qi] = 0xFFFF_FFFFu32;
      self.state.pred_val[qi] = !m;
    }
  }

  fn step_selp(&mut self, inst: &Instruction<'a>, sc: usize, may_mask: u32, must_mask: u32) {
    let (Some(Operand::Reg(dst)), Some(op1), Some(op2), Some(op3)) = (
      inst.operands.first(),
      inst.operands.get(1),
      inst.operands.get(2),
      inst.operands.get(3),
    ) else {
      return;
    };
    let a = self.eval_operand(op1, sc);
    let b = self.eval_operand(op2, sc);
    let (pk, pv) = self.eval_pred_3val(op3, sc);
    let pred_full = (pk & may_mask) == may_mask;
    let saved_tags = if self.track_tags {
      let id_a = match op1 {
        Operand::Reg(r) => self.lookup(r, sc),
        _ => None,
      };
      let id_b = match op2 {
        Operand::Reg(r) => self.lookup(r, sc),
        _ => None,
      };
      if pred_full {
        let mut out = [[0u64; 8]; 32];
        for (l, dst_l) in out.iter_mut().enumerate() {
          *dst_l = if (pv & (1u32 << l)) != 0 {
            id_a.map_or([0u64; 8], |id| self.state.reg_tags[id][l])
          } else {
            id_b.map_or([0u64; 8], |id| self.state.reg_tags[id][l])
          };
        }
        Some(out)
      } else if inst.dtype.is_some_and(DataType::is_float) {
        self.find_acc_src_id(inst, sc).map(|sid| self.state.reg_tags[sid])
      } else {
        None
      }
    } else {
      None
    };
    let res = if pred_full {
      if (pv & may_mask) == may_mask {
        a
      } else if (pv & may_mask) == 0 {
        b
      } else if a.kind == b.kind && a.kind != ValKind::Unknown {
        let lanes = Lanes::from_fn(|l| if (pv & (1u32 << l)) != 0 { a.lanes.0[l] } else { b.lanes.0[l] });
        RegSlot { kind: a.kind, lanes }
      } else {
        RegSlot::default()
      }
    } else {
      RegSlot::default()
    };
    self.write_reg(dst, sc, res, may_mask, must_mask);
    if let (Some(did), Some(tags)) = (self.lookup(dst, sc), saved_tags) {
      self.write_tags_masked(did, &tags, may_mask, must_mask);
    }
  }

  fn step_shfl(&mut self, inst: &Instruction<'a>, sc: usize, may_mask: u32, must_mask: u32) {
    let (dst, opt_pred) = match inst.operands.first() {
      Some(Operand::Reg(r)) => (*r, None),
      Some(Operand::RegPair(pair)) => (pair.0, Some(pair.1)),
      _ => return,
    };
    if let Some(p) = opt_pred {
      self.clear_pred(p, sc);
    }
    let (Some(op1), Some(op2)) = (inst.operands.get(1), inst.operands.get(2)) else {
      return;
    };
    let src = self.eval_operand(op1, sc);
    let bval = self.eval_operand(op2, sc);
    let cval = inst.operands.get(3).map(|o| self.eval_operand(o, sc));
    if bval.kind != ValKind::Concrete || cval.as_ref().is_some_and(|c| c.kind != ValKind::Concrete) {
      self.write_reg(dst, sc, RegSlot::default(), may_mask, must_mask);
      return;
    }
    let is_bfly = inst.has_exact_mod("bfly");
    let is_idx = inst.has_exact_mod("idx");
    let is_up = inst.has_exact_mod("up");
    let is_down = inst.has_exact_mod("down");
    let mut src_lane = [0usize; 32];
    for (l, slot) in src_lane.iter_mut().enumerate() {
      let b = (bval.lanes.0[l] & 31) as usize;
      let c = cval.as_ref().map_or(if is_up { 0 } else { 31 }, |cv| cv.lanes.0[l] as usize);
      let seg_mask = (c >> 8) & 31;
      let clamp = c & 31;
      let min_lane = l & seg_mask;
      let max_lane = min_lane | (clamp & !seg_mask);
      *slot = if is_bfly {
        let j = l ^ b;
        if j <= max_lane { j } else { l }
      } else if is_idx {
        let j = min_lane | (b & !seg_mask);
        if j <= max_lane { j } else { l }
      } else if is_up {
        let j = l as isize - b as isize;
        let min_bound = (min_lane | (clamp & !seg_mask)) as isize;
        if j >= min_bound { j as usize } else { l }
      } else if is_down {
        let j = l + b;
        if j <= max_lane { j } else { l }
      } else {
        l
      };
    }

    let out_tags = if self.track_tags {
      if let Operand::Reg(sr) = op1 {
        self.lookup(sr, sc).map(|sid| {
          let mut out = [[0u64; 8]; 32];
          for (dst_l, &sl) in out.iter_mut().zip(src_lane.iter()) {
            *dst_l = self.state.reg_tags[sid][sl];
          }
          out
        })
      } else {
        None
      }
    } else {
      None
    };

    if src.kind != ValKind::Unknown {
      let lanes = Lanes::from_fn(|l| src.lanes.0[src_lane[l]]);
      self.write_reg(dst, sc, RegSlot { kind: src.kind, lanes }, may_mask, must_mask);
    } else {
      self.write_reg(dst, sc, RegSlot::default(), may_mask, must_mask);
    }
    if let (Some(did), Some(tags)) = (self.lookup(dst, sc), out_tags) {
      self.write_tags_masked(did, &tags, may_mask, must_mask);
    }
  }

  fn find_acc_src_id(&self, inst: &Instruction<'a>, sc: usize) -> Option<usize> {
    for op in inst.operands.iter().skip(1) {
      if let Operand::Reg(sr) = op {
        if let Some(sid) = self.lookup(sr, sc) {
          if (self.state.reg_tags[sid][0][0] & TAG_ACC_BIT) != 0 {
            return Some(sid);
          }
        }
      }
    }
    None
  }
}

#[inline]
fn eval_binop_scalar(op: &str, x: u64, y: u64, bits: u32, signed: bool, is_hi: bool, out_bits: u32) -> u64 {
  let v = match op {
    "add" => x.wrapping_add(y),
    "sub" => x.wrapping_sub(y),
    "mul" => eval_mul(x, y, bits, signed, is_hi),
    "and" => x & y,
    "or" => x | y,
    "xor" => x ^ y,
    "shl" => {
      let sh = y & 0xFFFF_FFFF;
      if sh >= u64::from(bits) { 0 } else { mask_int(x, bits, false).wrapping_shl(sh as u32) }
    }
    "shr" => {
      let sh = y & 0xFFFF_FFFF;
      if signed {
        let sx = sext(x, bits);
        if sh >= u64::from(bits) {
          if sx < 0 { !0u64 } else { 0u64 }
        } else {
          (sx >> (sh as u32)) as u64
        }
      } else if sh >= u64::from(bits) {
        0
      } else {
        mask_int(x, bits, false) >> (sh as u32)
      }
    }
    "div" => {
      let denom = if signed { sext(y, bits) as u64 } else { mask_int(y, bits, false) };
      if denom == 0 {
        0
      } else if signed {
        sext(x, bits).wrapping_div(sext(y, bits)) as u64
      } else {
        mask_int(x, bits, false) / mask_int(y, bits, false)
      }
    }
    "rem" => {
      let denom = if signed { sext(y, bits) as u64 } else { mask_int(y, bits, false) };
      if denom == 0 {
        0
      } else if signed {
        sext(x, bits).wrapping_rem(sext(y, bits)) as u64
      } else {
        mask_int(x, bits, false) % mask_int(y, bits, false)
      }
    }
    _ => 0,
  };
  mask_int(v, out_bits, signed)
}

#[inline]
fn eval_mul(x: u64, y: u64, bits: u32, signed: bool, hi: bool) -> u64 {
  if signed {
    let prod = i128::from(sext(x, bits)) * i128::from(sext(y, bits));
    if hi { (prod >> bits) as u64 } else { prod as u64 }
  } else {
    let prod = u128::from(mask_int(x, bits, false)) * u128::from(mask_int(y, bits, false));
    if hi { (prod >> bits) as u64 } else { prod as u64 }
  }
}

#[inline]
fn mask_int(v: u64, bits: u32, signed: bool) -> u64 {
  if bits >= 64 {
    return v;
  }
  let m = (1u64 << bits) - 1;
  if signed && (v & (1u64 << (bits - 1))) != 0 {
    (v & m) | !m
  } else {
    v & m
  }
}

#[inline]
fn sext(v: u64, bits: u32) -> i64 {
  if bits >= 64 {
    return v as i64;
  }
  let shift = 64 - bits;
  ((v << shift) as i64) >> shift
}

#[inline]
fn eval_lop3(a: u32, b: u32, c: u32, lut: u8) -> u32 {
  let mut out = 0u32;
  for bit in 0..8u8 {
    if (lut & (1u8 << bit)) != 0 {
      let ma = if (bit & 4) != 0 { a } else { !a };
      let mb = if (bit & 2) != 0 { b } else { !b };
      let mc = if (bit & 1) != 0 { c } else { !c };
      out |= ma & mb & mc;
    }
  }
  out
}

#[inline]
fn eval_prmt(a: u32, b: u32, sel: u32) -> u32 {
  let mut bytes = [0u8; 8];
  bytes[0..4].copy_from_slice(&a.to_le_bytes());
  bytes[4..8].copy_from_slice(&b.to_le_bytes());
  let mut out = [0u8; 4];
  for (i, dst) in out.iter_mut().enumerate() {
    let nib = ((sel >> (i * 4)) & 0xF) as usize;
    let src_b = bytes[nib & 7];
    *dst = if (nib & 8) != 0 { if (src_b & 0x80) != 0 { 0xFF } else { 0x00 } } else { src_b };
  }
  u32::from_le_bytes(out)
}
