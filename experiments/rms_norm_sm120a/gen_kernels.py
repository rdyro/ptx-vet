"""Raw PTX generator for Blackwell sm_120a rms_norm microarchitecture experiments."""

from __future__ import annotations

import struct


def _f32_to_hex(val: float) -> str:
  bits = struct.unpack("<I", struct.pack("<f", val))[0]
  return f"0f{bits:08x}"


def gen_rms_norm_ptx(
  *,
  name: str = "rms_norm_kernel",
  N: int = 4096,
  threads: int = 256,
  vec_u32: int = 8,  # 4 -> v4.b32 (128b), 8 -> v8.b32 (256b)
  x_cache: str = ".cs",
  w_cache: str = ".nc",
  y_cache: str = ".cs",
  use_evict_hint: bool = False,
  persistent: bool = False,
  double_buf_smem: bool = True,  # ping-pong SMEM slots -> 1 bar.sync/row in persistent loop!
  unpack_w_once: bool = False,  # pre-unpack w to f32 regs in persistent prologue (0 shl/and in loop)
  vec_smem_red: bool = False,  # use ld.shared.v4.f32 + balanced tree reduction
  nr_refine: bool = False,  # 1 NR step on rsqrt.approx.ftz.f32 (bf16 ULP identical without it!)
  use_shl_unpack: bool = True,
  preload_w: bool = False,
  rows_per_cta: int = 1,
  pipe_x: bool = False,  # software-pipeline next row's LDG.256 in persistent loop (when n_vecs <= 2)
  use_bf16x2_mul: bool = False,  # test mul.rn.bf16x2 instead of f32 scale+pack
  maxnreg: int | None = None,
  minnctapersm: int | None = None,
  anti_cse_prmt: bool = False,  # use prmt.b32 in pass 1 vs shl/and in pass 2 to stop ptxas CSE reg blowup!
  shfl_smem_red: bool = False,  # 1 LDS.32 (lane & (W-1)) + log2(W) shfl.bfly instead of W serial LDS!
) -> str:
  """Generate standalone, clean, ptx-vet-passing raw PTX 8.8 for sm_120a BF16 rms_norm."""
  assert N % 2 == 0
  warps_per_row = threads // 32
  assert threads % 32 == 0 and warps_per_row >= 1
  total_u32 = N // 2
  assert total_u32 % threads == 0, f"N/2={total_u32} not divisible by threads={threads}"
  u32_per_thr = total_u32 // threads
  assert u32_per_thr % vec_u32 == 0, f"u32_per_thr={u32_per_thr} not divisible by vec_u32={vec_u32}"
  n_vecs = u32_per_thr // vec_u32
  total_threads = threads * rows_per_cta
  assert total_threads <= 1024
  if pipe_x:
    assert persistent, "pipe_x requires persistent=True"
  if unpack_w_once:
    assert persistent, "unpack_w_once requires persistent=True"

  vec_bytes = vec_u32 * 4
  chunk_bytes = threads * vec_bytes
  row_bytes = N * 2
  inv_n_hex = _f32_to_hex(1.0 / float(N))

  lines: list[str] = [
    f"// Raw PTX 8.8 (sm_120a): {name} N={N} T={threads}x{rows_per_cta} v{vec_u32}x{n_vecs} "
    f"pers={persistent} dbuf={double_buf_smem} vec_red={vec_smem_red} unw={unpack_w_once} pipe={pipe_x}",
    ".version 8.8",
    ".target sm_120a",
    ".address_size 64",
    "",
    f".visible .entry {name}(",
    "  .param .u64 p_x,",
    "  .param .u64 p_w,",
    "  .param .u64 p_y,",
    "  .param .u32 p_M,",
    "  .param .f32 p_eps",
    ")",
    f".reqntid {total_threads}, 1, 1",
  ]
  if maxnreg is not None:
    lines.append(f".maxnreg {maxnreg}")
  if minnctapersm is not None:
    lines.append(f".minnctapersm {minnctapersm}")
  lines.append("{")
  smem_bufs = 2 if (persistent and double_buf_smem and warps_per_row > 1) else 1
  smem_stride_bytes = warps_per_row * rows_per_cta * 4
  # Round stride to 16 bytes for aligned ld.shared.v4.f32!
  smem_stride_aligned = ((smem_stride_bytes + 15) // 16) * 16
  if warps_per_row > 1:
    lines.append(f"  .shared .align 16 .b8 smem_red[{smem_stride_aligned * smem_bufs}];")

  n_xregs = u32_per_thr
  n_wregs = u32_per_thr if (persistent or preload_w) else vec_u32
  lines += [
    "  .reg .pred %p<4>;",
    "  .reg .b64 %rd<12>;",
    "  .reg .b32 %r<18>;",
    f"  .reg .b32 %rx<{n_xregs}>;",
    f"  .reg .b32 %rw<{n_wregs}>;",
    f"  .reg .b32 %ry<{vec_u32}>;",
    "  .reg .b32 %f<16>;",
  ]
  if pipe_x:
    lines.append(f"  .reg .b32 %rn<{n_xregs}>;")
  if unpack_w_once:
    lines.append(f"  .reg .b32 %fw<{2 * u32_per_thr}>;")
  if not use_shl_unpack:
    lines.append("  .reg .b16 %rh<4>;")

  lines += [
    "",
    "  ld.param.u64 %rd0, [p_x];",
    "  ld.param.u64 %rd1, [p_w];",
    "  ld.param.u64 %rd2, [p_y];",
    "  ld.param.u32 %r0, [p_M];",
    "  ld.param.f32 %f14, [p_eps];",
  ]
  if use_evict_hint:
    lines.append("  createpolicy.fractional.L2::evict_first.b64 %rd10, 1.0;")
    lines.append("  createpolicy.fractional.L2::evict_last.b64 %rd11, 1.0;")

  lines.append("  mov.u32 %r1, %tid.x;")
  lines.append("  mov.u32 %r2, %ctaid.x;")
  if rows_per_cta == 1:
    lines.append("  mov.u32 %r3, %r1;")
    lines.append("  mov.u32 %r4, %r2;")
    if persistent:
      lines.append("  mov.u32 %r5, %nctaid.x;")
  else:
    shift_t = threads.bit_length() - 1
    assert (1 << shift_t) == threads
    lines.append(f"  and.b32 %r3, %r1, {threads - 1};")
    lines.append(f"  shr.u32 %r6, %r1, {shift_t};")
    lines.append(f"  mad.lo.u32 %r4, %r2, {rows_per_cta}, %r6;")
    if persistent:
      lines.append("  mov.u32 %r7, %nctaid.x;")
      lines.append(f"  mul.lo.u32 %r5, %r7, {rows_per_cta};")

  if not persistent:
    lines.append("  setp.ge.u32 %p0, %r4, %r0;")
    lines.append("  @%p0 bra L_done;")

  lines.append(f"  mul.wide.u32 %rd3, %r3, {vec_bytes};")
  lines.append("  add.u64 %rd4, %rd1, %rd3;")

  w_hint = "%rd11" if use_evict_hint else None
  x_hint = "%rd10" if use_evict_hint else None
  y_hint = "%rd10" if use_evict_hint else None

  def emit_vec_load(
    dst_prefix: str, start_idx: int, ptr_reg: str, byte_off: int, cache_mod: str, hint_reg: str | None = None
  ) -> str:
    regs = ", ".join(f"{dst_prefix}{start_idx + i}" for i in range(vec_u32))
    addr = f"[{ptr_reg}]" if byte_off == 0 else f"[{ptr_reg}+{byte_off}]"
    if hint_reg:
      return f"  ld.global{cache_mod}.L2::cache_hint.v{vec_u32}.b32 {{{regs}}}, {addr}, {hint_reg};"
    return f"  ld.global{cache_mod}.v{vec_u32}.b32 {{{regs}}}, {addr};"

  def emit_vec_store(
    src_prefix: str, start_idx: int, ptr_reg: str, byte_off: int, cache_mod: str, hint_reg: str | None = None
  ) -> str:
    regs = ", ".join(f"{src_prefix}{start_idx + i}" for i in range(vec_u32))
    addr = f"[{ptr_reg}]" if byte_off == 0 else f"[{ptr_reg}+{byte_off}]"
    if hint_reg:
      return f"  st.global{cache_mod}.L2::cache_hint.v{vec_u32}.b32 {addr}, {{{regs}}}, {hint_reg};"
    return f"  st.global{cache_mod}.v{vec_u32}.b32 {addr}, {{{regs}}};"

  def emit_unpack_bf16x2(src_reg: str, f_lo: str, f_hi: str, *, use_prmt: bool = False) -> list[str]:
    if use_prmt:
      return [
        f"  prmt.b32 {f_lo}, {src_reg}, 0, 0x1044;",
        f"  prmt.b32 {f_hi}, {src_reg}, 0, 0x3244;",
      ]
    if use_shl_unpack:
      return [
        f"  shl.b32 {f_lo}, {src_reg}, 16;",
        f"  and.b32 {f_hi}, {src_reg}, 0xffff0000;",
      ]
    return [
      f"  mov.b32 {{%rh0, %rh1}}, {src_reg};",
      f"  cvt.f32.bf16 {f_lo}, %rh0;",
      f"  cvt.f32.bf16 {f_hi}, %rh1;",
    ]

  # Precompute SMEM addresses once in prologue (saves ALU inside persistent loop!)
  if warps_per_row > 1:
    lines += [
      "  shr.u32 %r8, %r3, 5;",
      "  and.b32 %r9, %r3, 31;",
      "  setp.eq.u32 %p1, %r9, 0;",
      "  mov.u32 %r11, smem_red;",
    ]
    if rows_per_cta == 1:
      lines.append("  shl.b32 %r10, %r8, 2;")
      lines.append("  add.u32 %r10, %r11, %r10;")  # %r10 = st.shared ptr for this warp (buf 0)
      lines.append("  mov.u32 %r12, %r11;")  # %r12 = ld.shared base ptr for this row (buf 0)
    else:
      lines.append(f"  mad.lo.u32 %r10, %r6, {warps_per_row}, %r8;")
      lines.append("  shl.b32 %r10, %r10, 2;")
      lines.append("  add.u32 %r10, %r11, %r10;")
      lines.append(f"  mad.lo.u32 %r12, %r6, {warps_per_row * 4}, %r11;")
    if smem_bufs == 2:
      lines.append("  mov.u32 %r13, 0;")  # %r13 = ping-pong byte offset (0 or smem_stride_aligned)

  if persistent or preload_w:
    for vi in range(n_vecs):
      lines.append(emit_vec_load("%rw", vi * vec_u32, "%rd4", vi * chunk_bytes, w_cache, w_hint))
    if unpack_w_once:
      for i in range(u32_per_thr):
        lines += emit_unpack_bf16x2(f"%rw{i}", f"%fw{2 * i}", f"%fw{2 * i + 1}")

  if persistent:
    lines.append("  setp.ge.u32 %p0, %r4, %r0;")
    lines.append("  @%p0 bra L_done;")
    lines.append(f"  mul.wide.u32 %rd7, %r4, {row_bytes};")
    lines.append("  add.u64 %rd7, %rd7, %rd3;")
    lines.append("  add.u64 %rd5, %rd0, %rd7;")
    lines.append("  add.u64 %rd6, %rd2, %rd7;")
    lines.append(f"  mul.wide.u32 %rd8, %r5, {row_bytes};")
    if pipe_x:
      # Issue row 0's loads in prologue; inside loop we prefetch row+1 before computing row's store!
      for vi in range(n_vecs):
        lines.append(emit_vec_load("%rx", vi * vec_u32, "%rd5", vi * chunk_bytes, x_cache, x_hint))
    lines.append("L_row_loop:")
  else:
    lines.append(f"  mul.wide.u32 %rd7, %r4, {row_bytes};")
    lines.append("  add.u64 %rd7, %rd7, %rd3;")
    lines.append("  add.u64 %rd5, %rd0, %rd7;")
    lines.append("  add.u64 %rd6, %rd2, %rd7;")

  # 1. Load x (unless already prefetched by pipe_x)
  if not pipe_x:
    for vi in range(n_vecs):
      lines.append(emit_vec_load("%rx", vi * vec_u32, "%rd5", vi * chunk_bytes, x_cache, x_hint))
  else:
    # Advance x pointer and issue predicated prefetch for next row into %rn while we reduce current %rx!
    lines += [
      "  add.u32 %r14, %r4, %r5;",
      "  setp.lt.u32 %p2, %r14, %r0;",
      "  add.u64 %rd9, %rd5, %rd8;",
    ]
    for vi in range(n_vecs):
      regs = ", ".join(f"%rn{vi * vec_u32 + i}" for i in range(vec_u32))
      off = vi * chunk_bytes
      addr = "[%rd9]" if off == 0 else f"[%rd9+{off}]"
      if x_hint:
        lines.append(f"  @%p2 ld.global{x_cache}.L2::cache_hint.v{vec_u32}.b32 {{{regs}}}, {addr}, {x_hint};")
      else:
        lines.append(f"  @%p2 ld.global{x_cache}.v{vec_u32}.b32 {{{regs}}}, {addr};")

  # 2. Sum of squares (4-way FMA unroll)
  lines += [
    "  mov.f32 %f0, 0f00000000;",
    "  mov.f32 %f1, 0f00000000;",
    "  mov.f32 %f2, 0f00000000;",
    "  mov.f32 %f3, 0f00000000;",
  ]
  for i in range(u32_per_thr):
    lines += emit_unpack_bf16x2(f"%rx{i}", "%f4", "%f5", use_prmt=anti_cse_prmt)
    acc_lo = f"%f{(2 * i) & 3}"
    acc_hi = f"%f{(2 * i + 1) & 3}"
    lines.append(f"  fma.rn.f32 {acc_lo}, %f4, %f4, {acc_lo};")
    lines.append(f"  fma.rn.f32 {acc_hi}, %f5, %f5, {acc_hi};")
  lines += [
    "  add.rn.f32 %f0, %f0, %f1;",
    "  add.rn.f32 %f2, %f2, %f3;",
    "  add.rn.f32 %f0, %f0, %f2;",
  ]

  # 3. Warp butterfly reduction
  for offset in (16, 8, 4, 2, 1):
    lines.append(f"  shfl.sync.bfly.b32 %f4, %f0, {offset}, 31, 0xffffffff;")
    lines.append("  add.rn.f32 %f0, %f0, %f4;")

  # 4. Cross-warp reduction via SMEM (if warps_per_row > 1)
  if warps_per_row > 1:
    st_ptr = "%r10"
    ld_ptr = "%r12"
    if smem_bufs == 2:
      lines += [
        "  add.u32 %r15, %r10, %r13;",
        "  add.u32 %r16, %r12, %r13;",
      ]
      st_ptr, ld_ptr = "%r15", "%r16"
    lines += [
      f"  @%p1 st.shared.f32 [{st_ptr}], %f0;",
      "  bar.sync 0;",
    ]
    if shfl_smem_red and (warps_per_row & (warps_per_row - 1)) == 0 and warps_per_row <= 32:
      # Every warp does ONLY 1 LDS.32 (`smem_red[lane & (W-1)]`) + log2(W) shfl.sync.bfly!
      lines += [
        f"  and.b32 %r17, %r9, {warps_per_row - 1};",
        "  shl.b32 %r17, %r17, 2;",
        f"  add.u32 %r17, {ld_ptr}, %r17;",
        "  ld.shared.f32 %f0, [%r17];",
      ]
      off = warps_per_row // 2
      while off >= 1:
        lines.append(f"  shfl.sync.bfly.b32 %f4, %f0, {off}, 31, 0xffffffff;")
        lines.append("  add.rn.f32 %f0, %f0, %f4;")
        off //= 2
    elif vec_smem_red and warps_per_row in (4, 8, 16) and (rows_per_cta == 1 or warps_per_row % 4 == 0):
      # Vectorized LDS.128 + balanced binary tree reduction!
      chunks4 = warps_per_row // 4
      lines.append(f"  ld.shared.v4.f32 {{%f0, %f1, %f2, %f3}}, [{ld_ptr}];")
      for c in range(1, chunks4):
        lines.append(f"  ld.shared.v4.f32 {{%f4, %f5, %f6, %f7}}, [{ld_ptr}+{c * 16}];")
        lines += [
          "  add.rn.f32 %f0, %f0, %f4;",
          "  add.rn.f32 %f1, %f1, %f5;",
          "  add.rn.f32 %f2, %f2, %f6;",
          "  add.rn.f32 %f3, %f3, %f7;",
        ]
      lines += [
        "  add.rn.f32 %f0, %f0, %f1;",
        "  add.rn.f32 %f2, %f2, %f3;",
        "  add.rn.f32 %f0, %f0, %f2;",
      ]
    elif vec_smem_red and warps_per_row == 2 and (rows_per_cta == 1 or warps_per_row % 2 == 0):
      lines += [
        f"  ld.shared.v2.f32 {{%f0, %f1}}, [{ld_ptr}];",
        "  add.rn.f32 %f0, %f0, %f1;",
      ]
    else:
      lines.append(f"  ld.shared.f32 %f0, [{ld_ptr}];")
      for w_idx in range(1, warps_per_row):
        lines.append(f"  ld.shared.f32 %f4, [{ld_ptr}+{w_idx * 4}];")
        lines.append("  add.rn.f32 %f0, %f0, %f4;")

  # 5. inv_rms = rsqrt(sum / N + eps)
  lines += [
    f"  fma.rn.f32 %f0, %f0, {inv_n_hex}, %f14;",
    "  rsqrt.approx.ftz.f32 %f1, %f0;",
  ]
  if nr_refine:
    lines += [
      "  mul.rn.f32 %f2, %f0, 0f3f000000;",
      "  mul.rn.f32 %f3, %f1, %f1;",
      "  neg.f32 %f3, %f3;",
      "  fma.rn.f32 %f2, %f2, %f3, 0f3fc00000;",
      "  mul.rn.f32 %f1, %f1, %f2;",
    ]

  # 6. Scale + pack + vectorized store
  if use_bf16x2_mul:
    # Pack inv_rms into bf16x2 (%f15) and use packed mul.rn.bf16x2 (test speed + accuracy!)
    lines.append("  cvt.rn.bf16x2.f32 %f15, %f1, %f1;")
  for vi in range(n_vecs):
    base_i = vi * vec_u32
    if not (persistent or preload_w):
      lines.append(emit_vec_load("%rw", 0, "%rd4", vi * chunk_bytes, w_cache, w_hint))
    for k in range(vec_u32):
      idx_g = base_i + k
      xi = f"%rx{idx_g}"
      if use_bf16x2_mul:
        wi = f"%rw{idx_g}" if (persistent or preload_w) else f"%rw{k}"
        lines += [
          f"  mul.rn.bf16x2 %ry{k}, {xi}, %f15;",
          f"  mul.rn.bf16x2 %ry{k}, %ry{k}, {wi};",
        ]
      elif unpack_w_once:
        lines += emit_unpack_bf16x2(xi, "%f4", "%f5")
        lines += [
          "  mul.rn.f32 %f4, %f4, %f1;",
          "  mul.rn.f32 %f5, %f5, %f1;",
          f"  mul.rn.f32 %f4, %f4, %fw{2 * idx_g};",
          f"  mul.rn.f32 %f5, %f5, %fw{2 * idx_g + 1};",
          f"  cvt.rn.bf16x2.f32 %ry{k}, %f5, %f4;",
        ]
      else:
        wi = f"%rw{idx_g}" if (persistent or preload_w) else f"%rw{k}"
        lines += emit_unpack_bf16x2(xi, "%f4", "%f5")
        lines += emit_unpack_bf16x2(wi, "%f6", "%f7")
        lines += [
          "  mul.rn.f32 %f4, %f4, %f1;",
          "  mul.rn.f32 %f5, %f5, %f1;",
          "  mul.rn.f32 %f4, %f4, %f6;",
          "  mul.rn.f32 %f5, %f5, %f7;",
          f"  cvt.rn.bf16x2.f32 %ry{k}, %f5, %f4;",
        ]
    lines.append(emit_vec_store("%ry", 0, "%rd6", vi * chunk_bytes, y_cache, y_hint))

  if persistent:
    if pipe_x:
      for i in range(n_xregs):
        lines.append(f"  mov.b32 %rx{i}, %rn{i};")
      lines += [
        "  mov.u32 %r4, %r14;",
        "  mov.u64 %rd5, %rd9;",
      ]
    else:
      lines += [
        "  add.u32 %r4, %r4, %r5;",
        "  add.u64 %rd5, %rd5, %rd8;",
      ]
    lines += [
      "  add.u64 %rd6, %rd6, %rd8;",
      "  setp.lt.u32 %p0, %r4, %r0;",
    ]
    if warps_per_row > 1:
      if smem_bufs == 2:
        lines.append(f"  xor.b32 %r13, %r13, {smem_stride_aligned};")
      else:
        lines.append("  bar.sync 0;")
    lines.append("  @%p0 bra L_row_loop;")

  lines += [
    "L_done:",
    "  ret;",
    "}",
    "",
  ]
  return "\n".join(lines)
