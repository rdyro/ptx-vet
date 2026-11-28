"""Iterative raw PTX 8.8 FP16 Tensor Core GEMM (D = A @ B^T) on RTX 5070 Ti (sm_120a).

Demonstrates how ptx-vet drives every step of the optimization loop:
  v0: Naive spilling (.maxnreg 64), unswizzled (8-way bank conflict), manual staging, 1-stage
  v1: Spill-free register budget guided by `ptx-vet --ptxas` (0B spills)
  v2: XOR-swizzled SMEM guided by `ptx-vet --warp-report` (8-way -> 1-way conflict-free)
  v3: 3-stage pipelined `cp.async.cg` + `stmatrix` epilogue (`ptx-vet --ptxas`: PASS, 0 findings)
      plus `ptx-vet --diff-layout` verifying 32-lane `st.shared` vs `stmatrix` epilogue equivalence.
"""

from __future__ import annotations

import ctypes
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

import torch

EXP_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent.parent
KERN_DIR = EXP_DIR / "kernels"
PTXAS = os.environ.get("PTXAS", shutil.which("ptxas") or "/usr/local/cuda/bin/ptxas")
PTX_VET_BIN = pathlib.Path(
  os.environ.get("PTX_VET_BIN") or shutil.which("ptx-vet") or (REPO_ROOT / "target" / "release" / "ptx-vet")
)

_LIBCUDA = ctypes.CDLL("libcuda.so.1")
_LIBCUDA.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
_LIBCUDA.cuModuleLoadData.restype = ctypes.c_int
_LIBCUDA.cuModuleUnload.argtypes = [ctypes.c_void_p]
_LIBCUDA.cuModuleUnload.restype = ctypes.c_int
_LIBCUDA.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
_LIBCUDA.cuModuleGetFunction.restype = ctypes.c_int
_LIBCUDA.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
_LIBCUDA.cuFuncSetAttribute.restype = ctypes.c_int
_LIBCUDA.cuLaunchKernel.argtypes = [
  ctypes.c_void_p,
  ctypes.c_uint,
  ctypes.c_uint,
  ctypes.c_uint,
  ctypes.c_uint,
  ctypes.c_uint,
  ctypes.c_uint,
  ctypes.c_uint,
  ctypes.c_void_p,
  ctypes.POINTER(ctypes.c_void_p),
  ctypes.c_void_p,
]
_LIBCUDA.cuLaunchKernel.restype = ctypes.c_int
CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8


def _cu_check(rc: int, msg: str) -> None:
  if rc != 0:
    raise RuntimeError(f"CUDA error {rc} in {msg}")


def gen_gemm_ptx(
  name: str,
  *,
  maxnreg: int | None = None,
  swizzle: bool = True,
  use_cp_async: bool = True,
  stages: int = 3,
  use_stmatrix_epi: bool = True,
) -> str:
  """Generate raw PTX 8.8 FP16 GEMM (BM=128, BN=128, BK=64, 256 threads = 4x2 warps)."""
  assert stages in (1, 2, 3)
  stage_bytes = 32768  # 16KB A + 16KB B
  total_smem = stages * stage_bytes
  use_extern_smem = total_smem > 49152
  smem_decl = (
    ".extern .shared .align 128 .b8 smem[];"
    if use_extern_smem
    else f".shared .align 128 .b8 smem[{total_smem}];"
  )
  maxnreg_line = f".maxnreg {maxnreg}\n" if maxnreg is not None else ""

  L: list[str] = [
    ".version 8.8",
    ".target sm_120a",
    ".address_size 64",
    "",
    smem_decl if use_extern_smem else "",
    f".visible .entry {name}(",
    "  .param .u64 p_a,",
    "  .param .u64 p_b,",
    "  .param .u64 p_c,",
    "  .param .u32 p_m,",
    "  .param .u32 p_n,",
    "  .param .u32 p_k",
    ")",
    ".reqntid 256, 1, 1",
    maxnreg_line.rstrip(),
    "{",
    f"  {smem_decl}" if not use_extern_smem else "  // dynamic extern shared memory",
    "  .reg .pred %p<8>;",
    "  .reg .b32 %r<80>;",
    "  .reg .b64 %rd<32>;",
    "  .reg .f32 %c<64>;",
    "  .reg .b32 %a<8>;",
    "  .reg .b32 %b<16>;",
    "",
    "  ld.param.u64 %rd0, [p_a];",
    "  ld.param.u64 %rd1, [p_b];",
    "  ld.param.u64 %rd2, [p_c];",
    "  ld.param.u32 %r0, [p_m];",
    "  ld.param.u32 %r1, [p_n];",
    "  ld.param.u32 %r2, [p_k];",
    "",
    "  // Zero 64 FP32 accumulators (2 M-tiles x 8 N-tiles x 4 regs)",
  ]
  for i in range(64):
    L.append(f"  mov.f32 %c{i}, 0f00000000;")

  L += [
    "",
    "  // Thread / warp coordinates: 256 threads = 4x2 warps (each warp = 32x64 output tile)",
    "  mov.u32 %r3, %tid.x;",
    "  shr.u32 %r4, %r3, 5;          // warp_id 0..7",
    "  and.b32 %r5, %r3, 31;         // lane 0..31",
    "  shr.u32 %r6, %r4, 1;          // warp_m 0..3",
    "  and.b32 %r7, %r4, 1;          // warp_n 0..1",
    "  mov.u32 %r8, %ctaid.y;        // block_m",
    "  mov.u32 %r9, %ctaid.x;        // block_n",
    "",
    "  // GMEM row strides in bytes: stride_k = K * 2, stride_n = N * 2",
    "  shl.b32 %r10, %r2, 1;         // stride_k_bytes",
    "  cvt.u64.u32 %rd3, %r10;",
    "  shl.b32 %r11, %r1, 1;         // stride_n_bytes",
    "  cvt.u64.u32 %rd4, %r11;",
    "",
    "  // Copy coordinates: 256 threads -> row0 = tid/8 (0..31), col_chunk = tid%8 (0..7)",
    "  shr.u32 %r12, %r3, 3;         // copy_row0 (0..31)",
    "  and.b32 %r13, %r3, 7;         // copy_col_chunk (0..7)",
    "  shl.b32 %r14, %r13, 4;        // copy_col_bytes = col_chunk * 16",
    "",
    "  // Base GMEM pointers for A (4 rows spaced by 32) and B (4 rows spaced by 32)",
    "  shl.b32 %r15, %r8, 7;         // block_m * 128",
    "  add.u32 %r15, %r15, %r12;     // row0_a",
    "  mul.wide.u32 %rd5, %r15, %r10;",
    "  add.u64 %rd5, %rd0, %rd5;",
    "  cvt.u64.u32 %rd6, %r14;",
    "  add.u64 %rd10, %rd5, %rd6;    // gmem_a0",
    "  shl.b64 %rd7, %rd3, 5;        // 32 * stride_k_bytes",
    "  add.u64 %rd11, %rd10, %rd7;   // gmem_a1 (+32 rows)",
    "  add.u64 %rd12, %rd11, %rd7;   // gmem_a2 (+64 rows)",
    "  add.u64 %rd13, %rd12, %rd7;   // gmem_a3 (+96 rows)",
    "",
    "  shl.b32 %r16, %r9, 7;         // block_n * 128",
    "  add.u32 %r16, %r16, %r12;     // row0_b",
    "  mul.wide.u32 %rd8, %r16, %r10;",
    "  add.u64 %rd8, %rd1, %rd8;",
    "  add.u64 %rd14, %rd8, %rd6;    // gmem_b0",
    "  add.u64 %rd15, %rd14, %rd7;   // gmem_b1 (+32 rows)",
    "  add.u64 %rd16, %rd15, %rd7;   // gmem_b2 (+64 rows)",
    "  add.u64 %rd17, %rd16, %rd7;   // gmem_b3 (+96 rows)",
    "",
    "  // Shared memory base address (32-bit state-space address)",
    "  mov.u32 %r20, smem;",
  ]

  # SMEM copy write offset for row0 (same swizzle for row0 + 32, 64, 96 since 32 % 8 == 0!)
  if swizzle:
    L += [
      "  and.b32 %r21, %r12, 7;        // row0 & 7",
      "  xor.b32 %r22, %r13, %r21;     // swizzled col_chunk = col ^ (row0 & 7)",
      "  shl.b32 %r22, %r22, 4;        // swizzled col_bytes",
    ]
  else:
    L += [
      "  mov.u32 %r22, %r14;           // unswizzled col_bytes",
    ]
  L += [
    "  shl.b32 %r23, %r12, 7;        // row0 * 128",
    "  add.u32 %r23, %r23, %r22;     // smem_wr_off_a0 (relative to stage base)",
    "  add.u32 %r24, %r20, %r23;     // smem_wr_base_a0 (stage 0)",
    "  add.u32 %r25, %r24, 16384;    // smem_wr_base_b0 (stage 0, +16KB)",
    "",
    "  // Precompute ldmatrix SMEM base addresses for A (2 M-tiles) and B (4 N-tile pairs) across ks=0..3",
    "  // A: a_row = warp_m*32 + (lane & 15), a_col_chunk = (lane >> 4) & 1",
    "  shl.b32 %r26, %r6, 5;         // warp_m * 32",
    "  and.b32 %r27, %r5, 15;        // lane & 15",
    "  add.u32 %r26, %r26, %r27;     // a_row0 (mi=0)",
    "  shr.u32 %r28, %r5, 4;         // a_sub_chunk (0 or 1)",
    "  shl.b32 %r29, %r26, 7;        // a_row0 * 128",
    "  add.u32 %r29, %r20, %r29;     // base_a_row0 (without col offset)",
    "  and.b32 %r30, %r26, 7;        // a_row0 & 7 (same for mi=1 since +16 % 8 == 0!)",
    "",
    "  // B: b_row = warp_n*64 + ((lane>>4)&1)*8 + (lane&7), b_sub_chunk = (lane>>3)&1",
    "  shl.b32 %r31, %r7, 6;         // warp_n * 64",
    "  and.b32 %r32, %r5, 7;         // lane & 7",
    "  shl.b32 %r33, %r28, 3;        // ((lane>>4)&1) * 8",
    "  add.u32 %r31, %r31, %r32;",
    "  add.u32 %r31, %r31, %r33;     // b_row0 (ni_pair=0)",
    "  shr.u32 %r34, %r5, 3;",
    "  and.b32 %r34, %r34, 1;        // b_sub_chunk (0 or 1)",
    "  shl.b32 %r35, %r31, 7;        // b_row0 * 128",
    "  add.u32 %r35, %r35, 16384;    // +16KB for B buffer",
    "  add.u32 %r35, %r20, %r35;     // base_b_row0 (without col offset)",
    "  and.b32 %r36, %r31, 7;        // b_row0 & 7 (same for all ni_pair since +16 % 8 == 0!)",
  ]

  # Precompute 4 col_bytes offsets for ks=0..3 for A (%r40..%r43) and B (%r44..%r47)
  for ks in range(4):
    if swizzle:
      L += [
        f"  add.u32 %r37, %r28, {ks * 2};",
        "  xor.b32 %r37, %r37, %r30;",
        f"  shl.b32 %r{40 + ks}, %r37, 4;",
        f"  add.u32 %r38, %r34, {ks * 2};",
        "  xor.b32 %r38, %r38, %r36;",
        f"  shl.b32 %r{44 + ks}, %r38, 4;",
      ]
    else:
      L += [
        f"  add.u32 %r37, %r28, {ks * 2};",
        f"  shl.b32 %r{40 + ks}, %r37, 4;",
        f"  add.u32 %r38, %r34, {ks * 2};",
        f"  shl.b32 %r{44 + ks}, %r38, 4;",
      ]

  def emit_stage_load(wr_a_reg: str, wr_b_reg: str, advance_gmem: bool = True) -> list[str]:
    out: list[str] = []
    if use_cp_async:
      for i in range(4):
        off = i * 4096
        out.append(f"  cp.async.cg.shared.global [{wr_a_reg}+{off}], [%rd{10 + i}], 16;")
      for i in range(4):
        off = i * 4096
        out.append(f"  cp.async.cg.shared.global [{wr_b_reg}+{off}], [%rd{14 + i}], 16;")
      out.append("  cp.async.commit_group;")
    else:
      for i in range(4):
        off = i * 4096
        out.append(f"  ld.global.v4.b32 {{%r60,%r61,%r62,%r63}}, [%rd{10 + i}];")
        out.append(f"  st.shared.v4.b32 [{wr_a_reg}+{off}], {{%r60,%r61,%r62,%r63}};")
      for i in range(4):
        off = i * 4096
        out.append(f"  ld.global.v4.b32 {{%r64,%r65,%r66,%r67}}, [%rd{14 + i}];")
        out.append(f"  st.shared.v4.b32 [{wr_b_reg}+{off}], {{%r64,%r65,%r66,%r67}};")
    if advance_gmem:
      for i in range(4):
        out.append(f"  add.u64 %rd{10 + i}, %rd{10 + i}, 128;")
      for i in range(4):
        out.append(f"  add.u64 %rd{14 + i}, %rd{14 + i}, 128;")
    return out

  def emit_mma_stage(rd_stage_off_reg: str) -> list[str]:
    out: list[str] = [
      f"  add.u32 %r50, %r29, {rd_stage_off_reg};",
      f"  add.u32 %r51, %r35, {rd_stage_off_reg};",
    ]
    for ks in range(4):
      # Load A for mi=0 (%a0..%a3) and mi=1 (%a4..%a7)
      out += [
        f"  add.u32 %r52, %r50, %r{40 + ks};",
        "  ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%a0,%a1,%a2,%a3}, [%r52];",
        "  ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%a4,%a5,%a6,%a7}, [%r52+2048];",
        f"  add.u32 %r53, %r51, %r{44 + ks};",
      ]
      # Stream B pair-by-pair (4 pairs = 8 N-tiles) to keep B register footprint tiny (only 4 B regs live!)
      for np in range(4):
        b_off = np * 2048
        out.append(
          f"  ldmatrix.sync.aligned.x4.m8n8.shared.b16 {{%b0,%b1,%b2,%b3}}, [%r53+{b_off}];"
        )
        for mi in range(2):
          a_base = mi * 4
          for sub_n in range(2):
            ni = np * 2 + sub_n
            c_base = (mi * 8 + ni) * 4
            b_base = sub_n * 2
            out.append(
              f"  mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
              f"{{%c{c_base},%c{c_base + 1},%c{c_base + 2},%c{c_base + 3}}}, "
              f"{{%a{a_base},%a{a_base + 1},%a{a_base + 2},%a{a_base + 3}}}, "
              f"{{%b{b_base},%b{b_base + 1}}}, "
              f"{{%c{c_base},%c{c_base + 1},%c{c_base + 2},%c{c_base + 3}}};"
            )
    return out

  L += [
    "",
    "  // Number of BK=64 K-tiles",
    "  shr.u32 %r55, %r2, 6;         // num_k_tiles = K / 64",
    "  mov.u32 %r56, 0;              // k_iter = 0",
  ]

  if stages == 1:
    L += [
      "  mov.u32 %r57, 0;              // stage_off = 0",
      "L_k_loop:",
      *emit_stage_load("%r24", "%r25", advance_gmem=True),
      "  cp.async.wait_group 0;" if use_cp_async else "  // sync after manual stage write",
      "  bar.sync 0;",
      *emit_mma_stage("%r57"),
      "  bar.sync 0;",
      "  add.u32 %r56, %r56, 1;",
      "  setp.lt.u32 %p0, %r56, %r55;",
      "  @%p0 bra L_k_loop;",
    ]
  else:
    # Multi-stage pipelined ring buffer (stages = 2 or 3)
    L += [
      "  // Prologue: prefetch first (stages - 1) tiles asynchronously",
    ]
    for s in range(stages - 1):
      soff = s * stage_bytes
      L += [
        f"  add.u32 %r58, %r24, {soff};",
        f"  add.u32 %r59, %r25, {soff};",
        *emit_stage_load("%r58", "%r59", advance_gmem=True),
      ]
    L += [
      "  mov.u32 %r70, 0;              // rd_stage = 0",
      f"  mov.u32 %r71, {stages - 1};   // wr_stage = stages - 1",
      f"  sub.u32 %r72, %r55, {stages - 1}; // main_iters = num_k_tiles - (stages - 1)",
      "  setp.le.s32 %p1, %r72, 0;",
      "  @%p1 bra L_drain;",
      "L_k_loop:",
      f"  cp.async.wait_group {stages - 2};",
      "  bar.sync 0;",
      "  mul.lo.u32 %r57, %r70, 32768;",
      *emit_mma_stage("%r57"),
      "  // Issue async load for tile (k + stages - 1) into wr_stage (safe because bar.sync below / ring depth)",
      "  bar.sync 0;" if stages == 2 else "  // 3-stage ring: wr_stage is distinct from rd_stage & next_stage!",
      "  mul.lo.u32 %r73, %r71, 32768;",
      "  add.u32 %r58, %r24, %r73;",
      "  add.u32 %r59, %r25, %r73;",
      *emit_stage_load("%r58", "%r59", advance_gmem=True),
      "  add.u32 %r70, %r70, 1;",
      f"  setp.eq.u32 %p2, %r70, {stages};",
      "  @%p2 mov.u32 %r70, 0;",
      "  add.u32 %r71, %r71, 1;",
      f"  setp.eq.u32 %p3, %r71, {stages};",
      "  @%p3 mov.u32 %r71, 0;",
      "  add.u32 %r56, %r56, 1;",
      "  setp.lt.u32 %p0, %r56, %r72;",
      "  @%p0 bra L_k_loop;",
      "L_drain:",
    ]
    for d in range(stages - 1):
      rem = stages - 2 - d
      L += [
        f"  cp.async.wait_group {rem};",
        "  bar.sync 0;",
        "  mul.lo.u32 %r57, %r70, 32768;",
        *emit_mma_stage("%r57"),
        "  add.u32 %r70, %r70, 1;",
        f"  setp.eq.u32 %p2, %r70, {stages};",
        "  @%p2 mov.u32 %r70, 0;",
      ]

  # Epilogue: stage 128x128 FP16 C-tile through SMEM (32 KB) and write coalesced 128-bit st.global.v4.b32!
  L += [
    "",
    "  // Epilogue: convert FP32 accumulators to FP16x2, store into SMEM, then vectorized 128b GMEM store",
    "  bar.sync 0;",
  ]
  if use_stmatrix_epi:
    # Each warp stores its 32x64 FP16 tile into SMEM (row stride = 256 bytes = 128 FP16 cols)
    # using stmatrix.sync.aligned.m8n8.x4.shared.b16 (4 N-tile pairs x 2 M-tiles = 8 stmatrix ops!).
    # Row layout in SMEM: row r (0..127), col_chunk c (0..15, 16B each), XOR-swizzled: c ^ (r & 7)!
    L += [
      "  // stmatrix row addr: row = warp_m*32 + (lane&15), col_chunk = warp_n*4 + ((lane>>4)&1)",
      "  shl.b32 %r60, %r6, 5;         // warp_m * 32",
      "  and.b32 %r61, %r5, 15;        // lane & 15",
      "  add.u32 %r60, %r60, %r61;     // epi_row (mi=0)",
      "  and.b32 %r62, %r60, 7;        // epi_row & 7",
      "  shl.b32 %r63, %r60, 8;        // epi_row * 256 (row stride = 128 FP16 = 256B)",
      "  add.u32 %r63, %r20, %r63;     // smem + epi_row * 256",
      "  shl.b32 %r64, %r7, 3;         // warp_n * 8 (in 16B chunks)",
      "  add.u32 %r64, %r64, %r28;     // + ((lane>>4)&1)",
    ]
    for mi in range(2):
      row_off = mi * 16 * 256
      for np in range(4):
        c0 = (mi * 8 + np * 2) * 4
        c1 = (mi * 8 + np * 2 + 1) * 4
        L += [
          f"  cvt.rn.f16x2.f32 %r70, %c{c0 + 1}, %c{c0};",
          f"  cvt.rn.f16x2.f32 %r71, %c{c0 + 3}, %c{c0 + 2};",
          f"  cvt.rn.f16x2.f32 %r72, %c{c1 + 1}, %c{c1};",
          f"  cvt.rn.f16x2.f32 %r73, %c{c1 + 3}, %c{c1 + 2};",
          f"  add.u32 %r74, %r64, {np * 2};",
          "  xor.b32 %r74, %r74, %r62;",
          "  shl.b32 %r74, %r74, 4;",
          "  add.u32 %r74, %r63, %r74;",
          f"  stmatrix.sync.aligned.m8n8.x4.shared.b16 [%r74+{row_off}], {{%r70,%r71,%r72,%r73}};",
        ]
    L += [
      "  bar.sync 0;",
      "  // 256 threads copy 128x128 FP16 (32KB = 2048 x 16B chunks -> 8 chunks/thread) to GMEM",
      "  shr.u32 %r60, %r3, 4;         // out_row0 = tid / 16 (0..15)",
      "  and.b32 %r61, %r3, 15;        // out_chunk = tid % 16 (0..15)",
      "  and.b32 %r62, %r60, 7;        // out_row0 & 7 (same for +16, +32, ... since 16 % 8 == 0!)",
      "  xor.b32 %r63, %r61, %r62;     // swizzled smem chunk",
      "  shl.b32 %r63, %r63, 4;",
      "  shl.b32 %r64, %r60, 8;        // out_row0 * 256",
      "  add.u32 %r64, %r64, %r63;",
      "  add.u32 %r64, %r20, %r64;     // smem_rd_ptr0",
      "  shl.b32 %r65, %r8, 7;         // block_m * 128",
      "  add.u32 %r65, %r65, %r60;     // g_row0",
      "  mul.wide.u32 %rd20, %r65, %r11;",
      "  add.u64 %rd20, %rd2, %rd20;",
      "  shl.b32 %r66, %r9, 7;         // block_n * 128",
      "  shl.b32 %r66, %r66, 1;        // block_n * 256 bytes",
      "  shl.b32 %r67, %r61, 4;        // out_chunk * 16 bytes",
      "  add.u32 %r66, %r66, %r67;",
      "  cvt.u64.u32 %rd21, %r66;",
      "  add.u64 %rd20, %rd20, %rd21;  // gmem_c_ptr0",
      "  shl.b64 %rd22, %rd4, 4;       // 16 * stride_n_bytes",
    ]
    for step in range(8):
      soff = step * 4096
      L += [
        f"  ld.shared.v4.b32 {{%r70,%r71,%r72,%r73}}, [%r64+{soff}];",
        "  st.global.v4.b32 [%rd20], {%r70,%r71,%r72,%r73};",
      ]
      if step < 7:
        L.append("  add.u64 %rd20, %rd20, %rd22;")
  else:
    # Direct register->GMEM epilogue (b32 pairs per MMA tile; simpler, non-vectorized 32b stores)
    L += [
      "  // Direct register-to-GMEM epilogue (f16x2 = 32b per lane per MMA row)",
      "  shr.u32 %r60, %r5, 2;         // group_id = lane / 4 (0..7)",
      "  and.b32 %r61, %r5, 3;         // tid_in_grp = lane % 4 (0..3)",
      "  shl.b32 %r62, %r8, 7;",
      "  shl.b32 %r63, %r6, 5;",
      "  add.u32 %r62, %r62, %r63;",
      "  add.u32 %r62, %r62, %r60;     // base_row = block_m*128 + warp_m*32 + group_id",
      "  shl.b32 %r64, %r9, 7;",
      "  shl.b32 %r65, %r7, 6;",
      "  add.u32 %r64, %r64, %r65;",
      "  shl.b32 %r66, %r61, 1;        // tid_in_grp * 2",
      "  add.u32 %r64, %r64, %r66;     // base_col",
      "  mul.wide.u32 %rd20, %r62, %r11;",
      "  shl.b32 %r67, %r64, 1;",
      "  cvt.u64.u32 %rd21, %r67;",
      "  add.u64 %rd20, %rd2, %rd20;",
      "  add.u64 %rd20, %rd20, %rd21;  // ptr(row=0, col=0)",
      "  shl.b64 %rd22, %rd4, 3;       // 8 * stride_n_bytes",
      "  shl.b64 %rd23, %rd4, 4;       // 16 * stride_n_bytes",
      "  add.u64 %rd24, %rd20, %rd22;  // ptr(row=+8)",
    ]
    for mi in range(2):
      r0_ptr = "%rd20" if mi == 0 else "%rd25"
      r8_ptr = "%rd24" if mi == 0 else "%rd26"
      if mi == 1:
        L += [
          "  add.u64 %rd25, %rd20, %rd23;",
          "  add.u64 %rd26, %rd24, %rd23;",
        ]
      for ni in range(8):
        cb = (mi * 8 + ni) * 4
        col_off = ni * 16
        L += [
          f"  cvt.rn.f16x2.f32 %r70, %c{cb + 1}, %c{cb};",
          f"  cvt.rn.f16x2.f32 %r71, %c{cb + 3}, %c{cb + 2};",
          f"  st.global.b32 [{r0_ptr}+{col_off}], %r70;",
          f"  st.global.b32 [{r8_ptr}+{col_off}], %r71;",
        ]

  L += [
    "  ret;",
    "}",
    "",
  ]
  return "\n".join(line for line in L if line is not None)


def gen_v4_unrolled_dbuf(name: str, *, l2_stripe: int = 8, interleave_cp: bool = True) -> str:
  """3-stage unrolled K-loop + double-buffered A/B ldmatrix + interleaved cp.async + L2 CTA swizzle."""
  L = [
    ".version 8.8",
    ".target sm_120a",
    ".address_size 64",
    "",
    ".extern .shared .align 128 .b8 smem[];",
    f".visible .entry {name}(",
    "  .param .u64 p_a, .param .u64 p_b, .param .u64 p_c,",
    "  .param .u32 p_m, .param .u32 p_n, .param .u32 p_k",
    ")",
    ".reqntid 256, 1, 1",
    "{",
    "  .reg .pred %p<8>;",
    "  .reg .b32 %r<96>;",
    "  .reg .b64 %rd<32>;",
    "  .reg .f32 %c<64>;",
    "  .reg .b32 %a<16>;",
    "  .reg .b32 %b<32>;",
    "  ld.param.u64 %rd0, [p_a];",
    "  ld.param.u64 %rd1, [p_b];",
    "  ld.param.u64 %rd2, [p_c];",
    "  ld.param.u32 %r0, [p_m];",
    "  ld.param.u32 %r1, [p_n];",
    "  ld.param.u32 %r2, [p_k];",
  ]
  for i in range(64):
    L.append(f"  mov.f32 %c{i}, 0f00000000;")
  L += [
    "  mov.u32 %r3, %tid.x;",
    "  shr.u32 %r4, %r3, 5;",
    "  and.b32 %r5, %r3, 31;",
    "  shr.u32 %r6, %r4, 1;",
    "  and.b32 %r7, %r4, 1;",
  ]
  if l2_stripe > 1:
    sh = {4: 2, 8: 3, 16: 4}[l2_stripe]
    msk = l2_stripe - 1
    L += [
      "  mov.u32 %r80, %ctaid.x;",
      "  mov.u32 %r81, %ctaid.y;",
      "  mov.u32 %r82, %nctaid.x;",
      "  mad.lo.u32 %r83, %r81, %r82, %r80;",
      f"  shl.b32 %r84, %r82, {sh};",
      "  div.u32 %r85, %r83, %r84;",
      "  rem.u32 %r86, %r83, %r84;",
      f"  shr.u32 %r9, %r86, {sh};",
      f"  and.b32 %r87, %r86, {msk};",
      f"  shl.b32 %r88, %r85, {sh};",
      "  add.u32 %r8, %r88, %r87;",
    ]
  else:
    L += ["  mov.u32 %r8, %ctaid.y;", "  mov.u32 %r9, %ctaid.x;"]
  L += [
    "  shl.b32 %r10, %r2, 1;",
    "  cvt.u64.u32 %rd3, %r10;",
    "  shl.b32 %r11, %r1, 1;",
    "  cvt.u64.u32 %rd4, %r11;",
    "  shr.u32 %r12, %r3, 3;",
    "  and.b32 %r13, %r3, 7;",
    "  shl.b32 %r14, %r13, 4;",
    "  shl.b32 %r15, %r8, 7;",
    "  add.u32 %r15, %r15, %r12;",
    "  mul.wide.u32 %rd5, %r15, %r10;",
    "  add.u64 %rd5, %rd0, %rd5;",
    "  cvt.u64.u32 %rd6, %r14;",
    "  add.u64 %rd10, %rd5, %rd6;",
    "  shl.b64 %rd7, %rd3, 5;",
    "  add.u64 %rd11, %rd10, %rd7;",
    "  add.u64 %rd12, %rd11, %rd7;",
    "  add.u64 %rd13, %rd12, %rd7;",
    "  shl.b32 %r16, %r9, 7;",
    "  add.u32 %r16, %r16, %r12;",
    "  mul.wide.u32 %rd8, %r16, %r10;",
    "  add.u64 %rd8, %rd1, %rd8;",
    "  add.u64 %rd14, %rd8, %rd6;",
    "  add.u64 %rd15, %rd14, %rd7;",
    "  add.u64 %rd16, %rd15, %rd7;",
    "  add.u64 %rd17, %rd16, %rd7;",
    "  mov.u32 %r20, smem;",
    "  and.b32 %r21, %r12, 7;",
    "  xor.b32 %r22, %r13, %r21;",
    "  shl.b32 %r22, %r22, 4;",
    "  shl.b32 %r23, %r12, 7;",
    "  add.u32 %r23, %r23, %r22;",
    "  add.u32 %r24, %r20, %r23;",
    "  add.u32 %r25, %r24, 16384;",
    "  shl.b32 %r26, %r6, 5;",
    "  and.b32 %r27, %r5, 15;",
    "  add.u32 %r26, %r26, %r27;",
    "  shr.u32 %r28, %r5, 4;",
    "  shl.b32 %r29, %r26, 7;",
    "  add.u32 %r29, %r20, %r29;",
    "  and.b32 %r30, %r26, 7;",
    "  shl.b32 %r31, %r7, 6;",
    "  and.b32 %r32, %r5, 7;",
    "  shl.b32 %r33, %r28, 3;",
    "  add.u32 %r31, %r31, %r32;",
    "  add.u32 %r31, %r31, %r33;",
    "  shr.u32 %r34, %r5, 3;",
    "  and.b32 %r34, %r34, 1;",
    "  shl.b32 %r35, %r31, 7;",
    "  add.u32 %r35, %r35, 16384;",
    "  add.u32 %r35, %r20, %r35;",
    "  and.b32 %r36, %r31, 7;",
  ]
  for ks in range(4):
    L += [
      f"  add.u32 %r37, %r28, {ks * 2};",
      "  xor.b32 %r37, %r37, %r30;",
      f"  shl.b32 %r{40 + ks}, %r37, 4;",
      f"  add.u32 %r38, %r34, {ks * 2};",
      "  xor.b32 %r38, %r38, %r36;",
      f"  shl.b32 %r{44 + ks}, %r38, 4;",
    ]

  def emit_cp_full(soff: int) -> list[str]:
    out = [f"  cp.async.cg.shared.global [%r24+{soff + i * 4096}], [%rd{10 + i}], 16;" for i in range(4)]
    out += [f"  cp.async.cg.shared.global [%r25+{soff + i * 4096}], [%rd{14 + i}], 16;" for i in range(4)]
    out.append("  cp.async.commit_group;")
    out += [f"  add.u64 %rd{10 + i}, %rd{10 + i}, 128;" for i in range(4)]
    out += [f"  add.u64 %rd{14 + i}, %rd{14 + i}, 128;" for i in range(4)]
    return out

  def emit_cp_slice(soff: int, ks: int) -> list[str]:
    out = [
      f"  cp.async.cg.shared.global [%r24+{soff + ks * 4096}], [%rd{10 + ks}], 16;",
      f"  cp.async.cg.shared.global [%r25+{soff + ks * 4096}], [%rd{14 + ks}], 16;",
      f"  add.u64 %rd{10 + ks}, %rd{10 + ks}, 128;",
      f"  add.u64 %rd{14 + ks}, %rd{14 + ks}, 128;",
    ]
    if ks == 3:
      out.append("  cp.async.commit_group;")
    return out

  def emit_mma(soff: int, do_cp_stage: int | None = None) -> list[str]:
    out = [f"  add.u32 %r50, %r29, {soff};", f"  add.u32 %r51, %r35, {soff};"]

    def ld_ks(ks: int, slot: int) -> list[str]:
      ab, bb = slot * 8, slot * 16
      o = [
        f"  add.u32 %r52, %r50, %r{40 + ks};",
        f"  ldmatrix.sync.aligned.x4.m8n8.shared.b16 {{%a{ab},%a{ab + 1},%a{ab + 2},%a{ab + 3}}}, [%r52];",
        f"  ldmatrix.sync.aligned.x4.m8n8.shared.b16 {{%a{ab + 4},%a{ab + 5},%a{ab + 6},%a{ab + 7}}}, [%r52+2048];",
        f"  add.u32 %r53, %r51, %r{44 + ks};",
      ]
      for np in range(4):
        b0 = bb + np * 4
        o.append(
          f"  ldmatrix.sync.aligned.x4.m8n8.shared.b16 {{%b{b0},%b{b0 + 1},%b{b0 + 2},%b{b0 + 3}}}, [%r53+{np * 2048}];"
        )
      return o

    def mma_ks(slot: int, extra: list[str] | None = None) -> list[str]:
      ab, bb = slot * 8, slot * 16
      o: list[str] = []
      idx = 0
      for mi in range(2):
        for ni in range(8):
          cb = (mi * 8 + ni) * 4
          a0, b0 = ab + mi * 4, bb + ni * 2
          o.append(
            f"  mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            f"{{%c{cb},%c{cb + 1},%c{cb + 2},%c{cb + 3}}}, "
            f"{{%a{a0},%a{a0 + 1},%a{a0 + 2},%a{a0 + 3}}}, "
            f"{{%b{b0},%b{b0 + 1}}}, "
            f"{{%c{cb},%c{cb + 1},%c{cb + 2},%c{cb + 3}}};"
          )
          if extra and idx < len(extra):
            o.append(extra[idx])
          idx += 1
      if extra and idx < len(extra):
        o.extend(extra[idx:])
      return o

    out += ld_ks(0, 0)
    for ks in range(4):
      cur, nxt = ks & 1, (ks & 1) ^ 1
      if ks + 1 < 4:
        out += ld_ks(ks + 1, nxt)
      extra = emit_cp_slice(do_cp_stage, ks) if (do_cp_stage is not None and interleave_cp) else None
      out += mma_ks(cur, extra)
    if do_cp_stage is not None and not interleave_cp:
      out += emit_cp_full(do_cp_stage)
    return out

  L += emit_cp_full(0) + emit_cp_full(32768)
  L += [
    "  shr.u32 %r55, %r2, 6;",
    "  sub.u32 %r55, %r55, 2;",
    "  mov.u32 %r56, 0;",
    "L_k_loop:",
    "  cp.async.wait_group 1;",
    "  bar.sync 0;",
    *emit_mma(0, 65536),
    "  add.u32 %r56, %r56, 1;",
    "  setp.ge.u32 %p0, %r56, %r55;",
    "  @%p0 bra L_drain_from_1;",
    "  cp.async.wait_group 1;",
    "  bar.sync 0;",
    *emit_mma(32768, 0),
    "  add.u32 %r56, %r56, 1;",
    "  setp.ge.u32 %p0, %r56, %r55;",
    "  @%p0 bra L_drain_from_2;",
    "  cp.async.wait_group 1;",
    "  bar.sync 0;",
    *emit_mma(65536, 32768),
    "  add.u32 %r56, %r56, 1;",
    "  setp.lt.u32 %p0, %r56, %r55;",
    "  @%p0 bra L_k_loop;",
    "  cp.async.wait_group 1;",
    "  bar.sync 0;",
    *emit_mma(0),
    "  cp.async.wait_group 0;",
    "  bar.sync 0;",
    *emit_mma(32768),
    "  bra L_epi;",
    "L_drain_from_1:",
    "  cp.async.wait_group 1;",
    "  bar.sync 0;",
    *emit_mma(32768),
    "  cp.async.wait_group 0;",
    "  bar.sync 0;",
    *emit_mma(65536),
    "  bra L_epi;",
    "L_drain_from_2:",
    "  cp.async.wait_group 1;",
    "  bar.sync 0;",
    *emit_mma(65536),
    "  cp.async.wait_group 0;",
    "  bar.sync 0;",
    *emit_mma(0),
    "L_epi:",
    "  bar.sync 0;",
    "  shl.b32 %r60, %r6, 5;",
    "  and.b32 %r61, %r5, 15;",
    "  add.u32 %r60, %r60, %r61;",
    "  and.b32 %r62, %r60, 7;",
    "  shl.b32 %r63, %r60, 8;",
    "  add.u32 %r63, %r20, %r63;",
    "  shl.b32 %r64, %r7, 3;",
    "  add.u32 %r64, %r64, %r28;",
  ]
  for mi in range(2):
    row_off = mi * 16 * 256
    for np in range(4):
      c0, c1 = (mi * 8 + np * 2) * 4, (mi * 8 + np * 2 + 1) * 4
      L += [
        f"  cvt.rn.f16x2.f32 %r70, %c{c0 + 1}, %c{c0};",
        f"  cvt.rn.f16x2.f32 %r71, %c{c0 + 3}, %c{c0 + 2};",
        f"  cvt.rn.f16x2.f32 %r72, %c{c1 + 1}, %c{c1};",
        f"  cvt.rn.f16x2.f32 %r73, %c{c1 + 3}, %c{c1 + 2};",
        f"  add.u32 %r74, %r64, {np * 2};",
        "  xor.b32 %r74, %r74, %r62;",
        "  shl.b32 %r74, %r74, 4;",
        "  add.u32 %r74, %r63, %r74;",
        f"  stmatrix.sync.aligned.m8n8.x4.shared.b16 [%r74+{row_off}], {{%r70,%r71,%r72,%r73}};",
      ]
  L += [
    "  bar.sync 0;",
    "  shr.u32 %r60, %r3, 4;",
    "  and.b32 %r61, %r3, 15;",
    "  and.b32 %r62, %r60, 7;",
    "  xor.b32 %r63, %r61, %r62;",
    "  shl.b32 %r63, %r63, 4;",
    "  shl.b32 %r64, %r60, 8;",
    "  add.u32 %r64, %r64, %r63;",
    "  add.u32 %r64, %r20, %r64;",
    "  shl.b32 %r65, %r8, 7;",
    "  add.u32 %r65, %r65, %r60;",
    "  mul.wide.u32 %rd20, %r65, %r11;",
    "  add.u64 %rd20, %rd2, %rd20;",
    "  shl.b32 %r66, %r9, 8;",
    "  shl.b32 %r67, %r61, 4;",
    "  add.u32 %r66, %r66, %r67;",
    "  cvt.u64.u32 %rd21, %r66;",
    "  add.u64 %rd20, %rd20, %rd21;",
    "  shl.b64 %rd22, %rd4, 4;",
  ]
  for step in range(8):
    L += [
      f"  ld.shared.v4.b32 {{%r70,%r71,%r72,%r73}}, [%r64+{step * 4096}];",
      "  st.global.v4.b32 [%rd20], {%r70,%r71,%r72,%r73};",
    ]
    if step < 7:
      L.append("  add.u64 %rd20, %rd20, %rd22;")
  L += ["  ret;", "}", ""]
  return "\n".join(L)


def gen_epilogue_diff_pair() -> tuple[str, str]:
  """Generate minimal MMA + epilogue PTX pair (`st.shared.b32` vs `stmatrix.x4`) for `--diff-layout`."""
  common = """\
.version 8.8
.target sm_120a
.address_size 64
.visible .entry epi_check()
.reqntid 128, 1, 1
{
  .shared .align 128 .b8 smem[1024];
  .reg .b32 %r<24>;
  .reg .f32 %c<16>;
  mov.u32 %r0, %laneid;
  mov.u32 %r1, smem;
  // Seed 2 adjacent 16x8 MMA accumulator tiles (total 16x16 FP16 = 512B in SMEM)
  mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%c0,%c1,%c2,%c3}, {%r2,%r3,%r4,%r5}, {%r6,%r7}, {%c0,%c1,%c2,%c3};
  mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%c4,%c5,%c6,%c7}, {%r2,%r3,%r4,%r5}, {%r8,%r9}, {%c4,%c5,%c6,%c7};
  cvt.rn.f16x2.f32 %r10, %c1, %c0;
  cvt.rn.f16x2.f32 %r11, %c3, %c2;
  cvt.rn.f16x2.f32 %r12, %c5, %c4;
  cvt.rn.f16x2.f32 %r13, %c7, %c6;
"""
  st_shared = common + """\
  // Reference scalar st.shared.b32 writing 16x16 FP16 tile (row stride = 32B)
  shr.u32 %r14, %r0, 2;       // group = lane / 4 (0..7)
  and.b32 %r15, %r0, 3;       // col_pair = lane % 4 (0..3)
  shl.b32 %r16, %r14, 5;      // group * 32
  shl.b32 %r17, %r15, 2;      // col_pair * 4
  add.u32 %r18, %r1, %r16;
  add.u32 %r18, %r18, %r17;
  st.shared.b32 [%r18], %r10;
  st.shared.b32 [%r18+256], %r11;
  st.shared.b32 [%r18+16], %r12;
  st.shared.b32 [%r18+272], %r13;
  ret;
}
"""
  stmatrix = common + """\
  // Optimized stmatrix.sync.aligned.m8n8.x4.shared.b16 writing identical 16x16 FP16 tile
  and.b32 %r14, %r0, 15;      // row 0..15
  shr.u32 %r15, %r0, 4;       // half 0 or 1 (col offset +0 or +16)
  shl.b32 %r16, %r14, 5;      // row * 32
  shl.b32 %r17, %r15, 4;      // half * 16
  add.u32 %r18, %r1, %r16;
  add.u32 %r18, %r18, %r17;
  stmatrix.sync.aligned.m8n8.x4.shared.b16 [%r18], {%r10,%r11,%r12,%r13};
  ret;
}
"""
  return st_shared, stmatrix


def compile_and_bench(
  ptx_path: pathlib.Path,
  entry: str,
  smem_bytes: int,
  a: torch.Tensor,
  b: torch.Tensor,
  ref: torch.Tensor,
) -> dict:
  # 1. Run ptx-vet --ptxas and --warp-report
  vet_proc = subprocess.run([str(PTX_VET_BIN), "--ptxas", "--json", str(ptx_path)], capture_output=True, text=True)
  vet_rep = json.loads(vet_proc.stdout)
  warp_proc = subprocess.run([str(PTX_VET_BIN), "--warp-report", "--json", str(ptx_path)], capture_output=True, text=True)
  warp_rep = json.loads(warp_proc.stdout)[0]

  # 2. Assemble with ptxas into a temporary directory
  cubin_path = pathlib.Path(tempfile.gettempdir()) / f"mma_gemm_{entry}.cubin"
  p = subprocess.run([PTXAS, "-O3", "-arch=sm_120a", str(ptx_path), "-o", str(cubin_path)], capture_output=True, text=True)
  if p.returncode != 0:
    raise RuntimeError(f"ptxas failed on {entry}:\n{p.stderr}")

  cubin = cubin_path.read_bytes()
  cubin_path.unlink(missing_ok=True)
  buf = ctypes.create_string_buffer(cubin)
  mod = ctypes.c_void_p()
  fn = ctypes.c_void_p()
  _cu_check(_LIBCUDA.cuModuleLoadData(ctypes.byref(mod), buf), "cuModuleLoadData")
  _cu_check(_LIBCUDA.cuModuleGetFunction(ctypes.byref(fn), mod, entry.encode()), "cuModuleGetFunction")
  dyn_smem = smem_bytes if smem_bytes > 49152 else 0
  if dyn_smem > 0:
    _cu_check(_LIBCUDA.cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, dyn_smem), "setAttr")

  m, k = a.shape
  n = b.shape[0]
  c = torch.empty((m, n), dtype=torch.float16, device="cuda")
  args = [
    ctypes.c_uint64(a.data_ptr()),
    ctypes.c_uint64(b.data_ptr()),
    ctypes.c_uint64(c.data_ptr()),
    ctypes.c_uint32(m),
    ctypes.c_uint32(n),
    ctypes.c_uint32(k),
  ]
  ptrs = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(x), ctypes.c_void_p) for x in args])
  stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
  grid = (n // 128, m // 128, 1)

  def run_once() -> None:
    _cu_check(
      _LIBCUDA.cuLaunchKernel(fn, grid[0], grid[1], grid[2], 256, 1, 1, dyn_smem, stream, ptrs, None),
      f"launch({entry})",
    )

  run_once()
  torch.cuda.synchronize()
  max_err = (c.float() - ref.float()).abs().max().item()
  rel_err = ((c.float() - ref.float()).abs() / (ref.float().abs() + 1e-3)).mean().item()

  for _ in range(15):
    run_once()
  torch.cuda.synchronize()
  trials = []
  for _ in range(3):
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    iters = 40
    ev0.record()
    for _ in range(iters):
      run_once()
    ev1.record()
    torch.cuda.synchronize()
    trials.append(ev0.elapsed_time(ev1) / iters)
  ms = sorted(trials)[1]
  tflops = (2.0 * m * n * k) / (ms * 1e9)

  _LIBCUDA.cuModuleUnload(mod)
  kstat = vet_rep["kernels"][0]
  ps = kstat["ptxas"]
  return {
    "name": entry,
    "rejected": vet_rep["rejected"],
    "findings": [(f["severity"], f["rule_id"]) for f in vet_rep["findings"]],
    "ptxas": ps,
    "warp_max_loop_banks": warp_rep["max_loop_bank_ways"],
    "max_err": max_err,
    "rel_err": rel_err,
    "ms": ms,
    "tflops": tflops,
  }


def main() -> int:
  KERN_DIR.mkdir(parents=True, exist_ok=True)
  torch.manual_seed(0)
  m = n = k = 4096
  a = torch.randn((m, k), dtype=torch.float16, device="cuda") * 0.1
  b = torch.randn((n, k), dtype=torch.float16, device="cuda") * 0.1
  ref = torch.matmul(a.float(), b.float().T).to(torch.float16)

  # Benchmark cuBLAS baseline
  for _ in range(10):
    _ = torch.matmul(a, b.T)
  torch.cuda.synchronize()
  e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
  e0.record()
  for _ in range(40):
    _ = torch.matmul(a, b.T)
  e1.record()
  torch.cuda.synchronize()
  cublas_ms = e0.elapsed_time(e1) / 40
  cublas_tflops = (2.0 * m * n * k) / (cublas_ms * 1e9)
  print(f"cuBLAS FP16 (4096^3): {cublas_ms:.3f} ms | {cublas_tflops:.1f} TFLOP/s\n")

  variants = [
    ("v0_spill_conflict_unpiped", {"maxnreg": 64, "swizzle": False, "use_cp_async": False, "stages": 1, "use_stmatrix_epi": False}),
    ("v1_no_spill", {"maxnreg": None, "swizzle": False, "use_cp_async": False, "stages": 1, "use_stmatrix_epi": False}),
    ("v2_swizzled_1way", {"maxnreg": None, "swizzle": True, "use_cp_async": False, "stages": 1, "use_stmatrix_epi": False}),
    ("v3_cp_async_3stage_stmatrix", {"maxnreg": None, "swizzle": True, "use_cp_async": True, "stages": 3, "use_stmatrix_epi": True}),
  ]

  results = []
  for name, cfg in variants:
    ptx = gen_gemm_ptx(name, **cfg)
    path = KERN_DIR / f"{name}.ptx"
    path.write_text(ptx, encoding="utf-8")
    smem_bytes = cfg["stages"] * 32768
    res = compile_and_bench(path, name, smem_bytes, a, b, ref)
    results.append(res)
    ps = res["ptxas"]
    rules = ", ".join(f"{sev}:{rid}" for sev, rid in res["findings"]) or "PASS (0 findings)"
    print(
      f"{name:28s} | {res['ms']:6.3f} ms | {res['tflops']:5.1f} TFLOP/s | err={res['max_err']:.4f} | "
      f"ptxas={ps['registers']:3d}r spill={ps['spill_stores']}B/{ps['spill_loads']}B occ={ps['occupancy_pct']:3d}% | "
      f"banks={res['warp_max_loop_banks']}-way | {rules}"
    )

  # v4: 3-stage unrolled + double-buffered A/B ldmatrix + interleaved cp.async + 8-row L2 swizzle
  v4_name = "v4_unrolled_dbuf_l2swiz"
  v4_path = KERN_DIR / f"{v4_name}.ptx"
  v4_path.write_text(gen_v4_unrolled_dbuf(v4_name, l2_stripe=8, interleave_cp=True), encoding="utf-8")
  res4 = compile_and_bench(v4_path, v4_name, 98304, a, b, ref)
  ps4 = res4["ptxas"]
  rules4 = ", ".join(f"{sev}:{rid}" for sev, rid in res4["findings"]) or "PASS (0 findings)"
  print(
    f"{v4_name:28s} | {res4['ms']:6.3f} ms | {res4['tflops']:5.1f} TFLOP/s | err={res4['max_err']:.4f} | "
    f"ptxas={ps4['registers']:3d}r spill={ps4['spill_stores']}B/{ps4['spill_loads']}B occ={ps4['occupancy_pct']:3d}% | "
    f"banks={res4['warp_max_loop_banks']}-way | {rules4}"
  )

  # Run --diff-layout proof on st.shared vs stmatrix epilogue
  st_ptx, stm_ptx = gen_epilogue_diff_pair()
  p_st, p_stm = KERN_DIR / "epilogue_st_shared.ptx", KERN_DIR / "epilogue_stmatrix.ptx"
  p_st.write_text(st_ptx, encoding="utf-8")
  p_stm.write_text(stm_ptx, encoding="utf-8")
  diff_proc = subprocess.run([str(PTX_VET_BIN), "--diff-layout", str(p_stm), str(p_st)], capture_output=True, text=True)
  print("\n--diff-layout (st.shared.b32 vs stmatrix.m8n8.x4):")
  print(diff_proc.stdout.strip())
  return 0


if __name__ == "__main__":
  sys.exit(main())
