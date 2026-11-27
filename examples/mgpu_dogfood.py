"""Live Mosaic GPU (Pallas) dogfooding suite for ptx-vet (passing, subtle, and inline_mgpu examples).

Run from repo root:
  PYTHONPATH=. /home/rdyro/venv/bin/python examples/mgpu_dogfood.py
"""

from __future__ import annotations

import pathlib
import sys

import jax
import jax.experimental.mosaic.gpu as mgpu
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import llvm

from python.ptx_vet import vet_mgpu_kernel

_ROOT = pathlib.Path(__file__).resolve().parent.parent


def check_case(
  label: str,
  fn,
  args: tuple,
  *,
  expect_rejected: bool,
  expect_rules: tuple[str, ...] = (),
  profile: str | None = None,
  arch: str | None = None,
  rules_files: tuple[str, ...] = (),
) -> bool:
  reports = vet_mgpu_kernel(
    fn, *args, profile=profile, arch=arch, rules_files=rules_files, raise_on_reject=False
  )
  all_findings = [f for rep in reports.values() for f in rep["findings"]]
  rejected = any(rep["rejected"] for rep in reports.values())
  warns = sum(rep["warn_count"] for rep in reports.values())
  peak_live = max((k["max_live_32bit_regs"] for rep in reports.values() for k in rep["kernels"]), default=0)
  found_ids = {f["rule_id"] for f in all_findings}
  rejected_ids = {f["rule_id"] for f in all_findings if f["severity"] == "reject"}
  tags = [
    f"{f['severity'].upper()}:{f['rule_id']}(L{f['line']},d={f['loop_depth']},x{f['count']})"
    for f in all_findings
  ]
  if expect_rejected:
    ok = rejected and all(r in rejected_ids for r in expect_rules)
  elif expect_rules:
    ok = (not rejected) and all(r in found_ids for r in expect_rules)
  else:
    ok = (not rejected) and warns == 0
  status = "OK  " if ok else "FAIL"
  verdict = "REJECT" if rejected else ("WARN" if warns else "PASS")
  print(f"[{status}] [{verdict:6s}] {label:50s} | live={peak_live:3d} | {', '.join(tags) or 'clean'}")
  if not ok:
    print(f"       expected rejected={expect_rejected}, rules>={expect_rules}, got {sorted(found_ids)}")
  return ok


def main() -> int:
  x512 = jnp.ones((512, 64), jnp.float32)
  x128 = jnp.ones((128, 128), jnp.float32)
  x64 = jnp.ones((64, 64), jnp.float32)
  a_f16 = jnp.ones((64, 256), jnp.float16)
  a128_f16 = jnp.ones((128, 256), jnp.float16)
  b_f16 = jnp.ones((256, 64), jnp.float16)
  tr32 = (plgpu.TilingTransform((8, 32)), plgpu.SwizzleTransform(128))
  tr16 = (plgpu.TilingTransform((8, 64)), plgpu.SwizzleTransform(128))
  example_rules = (str(_ROOT / "rules" / "example.toml"),)

  def make_tma_pipe(steps: int):
    def body(idx, xs, os_):
      os_[...] = xs[...] * jnp.float32(2.0)

    def k(xg, og):
      plgpu.emit_pipeline(
        body,
        grid=(8,),
        in_specs=[plgpu.BlockSpec((64, 64), lambda i: (i, 0), transforms=tr32)],
        out_specs=[plgpu.BlockSpec((64, 64), lambda i: (i, 0), transforms=tr32)],
        max_concurrent_steps=steps,
      )(xg, og)

    return plgpu.kernel(
      k, out_type=jax.ShapeDtypeStruct((512, 64), jnp.float32), grid=(1,), grid_names=("x",)
    )

  def make_persistent_emit_pipe():
    def body(idx, xs, os_):
      os_[...] = xs[...] * jnp.float32(2.0)

    def k(xg, og):
      def outer(tile_i, _):
        plgpu.emit_pipeline(
          body,
          grid=(4,),
          in_specs=[plgpu.BlockSpec((64, 64), lambda i: (tile_i * 4 + i, 0), transforms=tr32)],
          out_specs=[plgpu.BlockSpec((64, 64), lambda i: (tile_i * 4 + i, 0), transforms=tr32)],
          max_concurrent_steps=2,
        )(xg, og)
        return None

      lax.fori_loop(0, 2, outer, None)

    return plgpu.kernel(
      k, out_type=jax.ShapeDtypeStruct((512, 64), jnp.float32), grid=(1,), grid_names=("x",)
    )

  def make_piped_mma():
    def k(ag, bg, cg, a_s, b_s, bars):
      plgpu.copy_gmem_to_smem(ag.at[:, pl.ds(0, 64)], a_s.at[0], bars.at[0])
      plgpu.copy_gmem_to_smem(bg.at[pl.ds(0, 64), :], b_s.at[0], bars.at[0])

      def step(i, acc):
        cur, nxt = i & 1, (i & 1) ^ 1

        @pl.when(i + 1 < 4)
        def _():
          plgpu.copy_gmem_to_smem(ag.at[:, pl.ds((i + 1) * 64, 64)], a_s.at[nxt], bars.at[nxt])
          plgpu.copy_gmem_to_smem(bg.at[pl.ds((i + 1) * 64, 64), :], b_s.at[nxt], bars.at[nxt])

        plgpu.barrier_wait(bars.at[cur])
        return plgpu.mma(acc, a_s.at[cur][...], b_s.at[cur][...])

      cg[...] = lax.fori_loop(0, 4, step, jnp.zeros((64, 64), jnp.float32)).astype(jnp.float16)

    return plgpu.kernel(
      k,
      out_type=jax.ShapeDtypeStruct((64, 64), jnp.float16),
      scratch_types=[
        plgpu.SMEM((2, 64, 64), jnp.float16, transforms=tr16),
        plgpu.SMEM((2, 64, 64), jnp.float16, transforms=tr16),
        plgpu.Barrier(num_arrivals=2, num_barriers=2),
      ],
      grid=(1,),
      grid_names=("x",),
    )

  def make_unpiped_mma():
    def k(ag, bg, cg, a_s, b_s, bar):
      def step(i, acc):
        plgpu.copy_gmem_to_smem(ag.at[:, pl.ds(i * 64, 64)], a_s, bar)
        plgpu.copy_gmem_to_smem(bg.at[pl.ds(i * 64, 64), :], b_s, bar)
        plgpu.barrier_wait(bar)
        return plgpu.mma(acc, a_s[...], b_s[...])

      cg[...] = lax.fori_loop(0, 4, step, jnp.zeros((64, 64), jnp.float32)).astype(jnp.float16)

    return plgpu.kernel(
      k,
      out_type=jax.ShapeDtypeStruct((64, 64), jnp.float16),
      scratch_types=[
        plgpu.SMEM((64, 64), jnp.float16, transforms=tr16),
        plgpu.SMEM((64, 64), jnp.float16, transforms=tr16),
        plgpu.Barrier(num_arrivals=2),
      ],
      grid=(1,),
      grid_names=("x",),
    )

  def make_persistent_mma(use_tma_epi: bool):
    def k(ag, bg, cg, a_s, b_s, c_s, bars):
      def outer(tile_i, _):
        plgpu.copy_gmem_to_smem(ag.at[pl.ds(tile_i * 64, 64), pl.ds(0, 64)], a_s.at[0], bars.at[0])
        plgpu.copy_gmem_to_smem(bg.at[pl.ds(0, 64), :], b_s.at[0], bars.at[0])

        def step(i, acc):
          cur, nxt = i & 1, (i & 1) ^ 1

          @pl.when(i + 1 < 4)
          def _():
            plgpu.copy_gmem_to_smem(
              ag.at[pl.ds(tile_i * 64, 64), pl.ds((i + 1) * 64, 64)], a_s.at[nxt], bars.at[nxt]
            )
            plgpu.copy_gmem_to_smem(bg.at[pl.ds((i + 1) * 64, 64), :], b_s.at[nxt], bars.at[nxt])

          plgpu.barrier_wait(bars.at[cur])
          return plgpu.mma(acc, a_s.at[cur][...], b_s.at[cur][...])

        acc = lax.fori_loop(0, 4, step, jnp.zeros((64, 64), jnp.float32)).astype(jnp.float16)
        if use_tma_epi:
          c_s[...] = acc
          plgpu.commit_smem()
          plgpu.copy_smem_to_gmem(c_s, cg.at[pl.ds(tile_i * 64, 64), :])
          plgpu.wait_smem_to_gmem(0, wait_read_only=True)
        else:
          cg[pl.ds(tile_i * 64, 64), :] = acc
        return None

      lax.fori_loop(0, 2, outer, None)
      if use_tma_epi:
        plgpu.wait_smem_to_gmem(0)

    return plgpu.kernel(
      k,
      out_type=jax.ShapeDtypeStruct((128, 64), jnp.float16),
      scratch_types=[
        plgpu.SMEM((2, 64, 64), jnp.float16, transforms=tr16),
        plgpu.SMEM((2, 64, 64), jnp.float16, transforms=tr16),
        plgpu.SMEM((64, 64), jnp.float16, transforms=tr16),
        plgpu.Barrier(num_arrivals=2, num_barriers=2),
      ],
      grid=(1,),
      grid_names=("x",),
    )

  def make_exp_div(approx: bool):
    def body(idx, xs, os_):
      e = jnp.exp(xs[...])
      os_[...] = e / jnp.sqrt(e + jnp.float32(1.0))

    def k(xg, og):
      plgpu.emit_pipeline(
        body,
        grid=(8,),
        in_specs=[plgpu.BlockSpec((64, 64), lambda i: (i, 0), transforms=tr32)],
        out_specs=[plgpu.BlockSpec((64, 64), lambda i: (i, 0), transforms=tr32)],
        max_concurrent_steps=2,
      )(xg, og)

    return plgpu.kernel(
      k,
      out_type=jax.ShapeDtypeStruct((512, 64), jnp.float32),
      grid=(1,),
      grid_names=("x",),
      compiler_params=plgpu.CompilerParams(approx_math=approx),
    )

  def make_inline_tiled_tma():
    def k(xg, og, s_in, s_out, bar):
      plgpu.copy_gmem_to_smem(xg, s_in, bar)
      plgpu.barrier_wait(bar)

      @plgpu.inline_mgpu(arg_types=(plgpu.RefType(tr32), plgpu.RefType(tr32), plgpu.RefType()))
      def scale_and_store(ctx, si, so, o_ref):
        x = mgpu.FragmentedArray.load_tiled(si, swizzle=128)
        two = mgpu.FragmentedArray.splat(mgpu.c(2.0, x.mlir_dtype), shape=x.shape, layout=x.layout)
        (x * two).store_tiled(so, swizzle=128)
        mgpu.commit_shared()
        ctx.async_copy(src_ref=so, dst_ref=o_ref, swizzle=128, gmem_transform=(mgpu.TileTransform((8, 32)),))
        ctx.await_async_copy(0)

      scale_and_store(s_in, s_out, og)

    return plgpu.kernel(
      k,
      out_type=jax.ShapeDtypeStruct((64, 64), jnp.float32),
      scratch_types=[
        plgpu.SMEM((64, 64), jnp.float32, transforms=tr32),
        plgpu.SMEM((64, 64), jnp.float32, transforms=tr32),
        plgpu.Barrier(),
      ],
      grid=(1,),
      grid_names=("x",),
    )

  def make_inline_ptx_pipe(mode: str):
    def body(idx, xs, os_):
      @plgpu.inline_mgpu(arg_types=(plgpu.RefType(tr32), plgpu.RefType(tr32)))
      def warp_op(ctx, s_in, s_out):
        del ctx
        arr = mgpu.FragmentedArray.load_tiled(s_in, swizzle=128)
        f32 = ir.F32Type.get()
        i32 = ir.IntegerType.get_signless(32)

        def apply_reg(v):
          if not isinstance(v.type, ir.VectorType):
            return v
          out = llvm.mlir_undef(v.type)
          [n] = ir.VectorType(v.type).shape
          for j in range(n):
            elt = llvm.extractelement(v, mgpu.c(j, i32))
            if mode == "bfly":
              res = llvm.inline_asm(f32, [elt], "shfl.sync.bfly.b32 $0, $1, 1, 31, 0xffffffff;", "=f,f")
            elif mode == "idx":
              lane = llvm.inline_asm(i32, [], "mov.u32 $0, %laneid;", "=r")
              res = llvm.inline_asm(f32, [elt, lane], "shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;", "=f,f,r")
            elif mode == "div_rn":
              res = llvm.inline_asm(f32, [elt, elt], "div.rn.f32 $0, $1, $2;", "=f,f,f")
            elif mode == "div_noftz":
              res = llvm.inline_asm(f32, [elt, elt], "div.approx.f32 $0, $1, $2;", "=f,f,f")
            else:
              res = llvm.inline_asm(f32, [elt, elt], "div.approx.ftz.f32 $0, $1, $2;", "=f,f,f")
            out = llvm.insertelement(out, res, mgpu.c(j, i32))
          return out

        regs = np.vectorize(apply_reg, otypes=[object])(arr.registers)
        mgpu.FragmentedArray(_registers=regs, _layout=arr.layout, _is_signed=None).store_tiled(s_out, swizzle=128)

      warp_op(xs, os_)

    def k(xg, og):
      plgpu.emit_pipeline(
        body,
        grid=(8,),
        in_specs=[plgpu.BlockSpec((64, 64), lambda i: (i, 0), transforms=tr32)],
        out_specs=[plgpu.BlockSpec((64, 64), lambda i: (i, 0), transforms=tr32)],
        max_concurrent_steps=2,
      )(xg, og)

    return plgpu.kernel(
      k, out_type=jax.ShapeDtypeStruct((512, 64), jnp.float32), grid=(1,), grid_names=("x",)
    )

  def make_inline_tma_store_wait(wait_n: int):
    def k(xg, og, s_in, s_out, bars):
      plgpu.copy_gmem_to_smem(xg.at[pl.ds(0, 64), :], s_in.at[0], bars.at[0])

      def step(i, _):
        cur, nxt = i & 1, (i & 1) ^ 1

        @pl.when(i + 1 < 8)
        def _():
          plgpu.copy_gmem_to_smem(xg.at[pl.ds((i + 1) * 64, 64), :], s_in.at[nxt], bars.at[nxt])

        plgpu.barrier_wait(bars.at[cur])

        @plgpu.inline_mgpu(arg_types=(plgpu.RefType(tr32), plgpu.RefType(tr32)))
        def op(ctx, si, so):
          del ctx
          arr = mgpu.FragmentedArray.load_tiled(si, swizzle=128)
          (arr + arr).store_tiled(so, swizzle=128)

        op(s_in.at[cur], s_out.at[cur])
        plgpu.commit_smem()
        plgpu.copy_smem_to_gmem(s_out.at[cur], og.at[pl.ds(i * 64, 64), :])
        plgpu.wait_smem_to_gmem(wait_n, wait_read_only=True)
        return None

      lax.fori_loop(0, 8, step, None)
      plgpu.wait_smem_to_gmem(0)

    return plgpu.kernel(
      k,
      out_type=jax.ShapeDtypeStruct((512, 64), jnp.float32),
      scratch_types=[
        plgpu.SMEM((2, 64, 64), jnp.float32, transforms=tr32),
        plgpu.SMEM((2, 64, 64), jnp.float32, transforms=tr32),
        plgpu.Barrier(num_barriers=2),
      ],
      grid=(1,),
      grid_names=("x",),
    )

  def dyn_mod(xg, dg, og):
    d = dg[0]

    def step(i, a):
      return a + xg[pl.ds(((i * 3) % d) * 64, 64), :]

    og[...] = lax.fori_loop(0, 16, step, jnp.zeros((64, 64), jnp.float32))

  def manual_stage(xg, og, smem):
    def body(i, acc):
      smem[...] = xg[pl.ds(i * 64, 64), :]
      plgpu.commit_smem()
      return acc + smem[...]

    og[...] = lax.fori_loop(0, 8, body, jnp.zeros((64, 64), jnp.float32))

  def narrow_bf16(xg, og):
    def step(i, a):
      return a + xg[pl.ds(i * 64, 64), :].astype(jnp.float32)

    og[...] = lax.fori_loop(0, 8, step, jnp.zeros((64, 64), jnp.float32))

  def atomic_epi(xg, og):
    plgpu.atomic_add(og, xg[...])

  def atomic_in_loop(xg, og):
    def step(i, _):
      plgpu.atomic_add(og, xg[pl.ds(i * 64, 64), :])
      return None

    lax.fori_loop(0, 8, step, None)

  def make_fma_accum(high_reuse: bool = True):
    def k(ag, bg, og, sa, sb, bars):
      plgpu.copy_gmem_to_smem(ag.at[pl.ds(0, 64), :], sa.at[0], bars.at[0])
      plgpu.copy_gmem_to_smem(bg.at[pl.ds(0, 64), :], sb.at[0], bars.at[0])

      def step(i, acc):
        cur, nxt = i & 1, (i & 1) ^ 1

        @pl.when(i + 1 < 8)
        def _():
          plgpu.copy_gmem_to_smem(ag.at[pl.ds((i + 1) * 64, 64), :], sa.at[nxt], bars.at[nxt])
          plgpu.copy_gmem_to_smem(bg.at[pl.ds((i + 1) * 64, 64), :], sb.at[nxt], bars.at[nxt])

        plgpu.barrier_wait(bars.at[cur])
        a = sa.at[cur][...]
        b = sb.at[cur][...]
        if not high_reuse:
          # Bandwidth-bound 1D elementwise sum-of-squares (intensity <= 1 FMA/load; cannot use TC).
          return acc + a * a
        # Matrix-like high reuse (> 2 FMAs/load) done on FP32 cores instead of Tensor Cores.
        a2, b2 = a + jnp.float32(1.0), b + jnp.float32(1.0)
        return acc + a * b + a * b2 + a2 * b + a2 * b2

      og[...] = lax.fori_loop(0, 8, step, jnp.zeros((64, 64), jnp.float32))

    return plgpu.kernel(
      k,
      out_type=jax.ShapeDtypeStruct((64, 64), jnp.float32),
      scratch_types=[
        plgpu.SMEM((2, 64, 64), jnp.float32, transforms=tr32),
        plgpu.SMEM((2, 64, 64), jnp.float32, transforms=tr32),
        plgpu.Barrier(num_arrivals=2, num_barriers=2),
      ],
      grid=(1,),
      grid_names=("x",),
    )

  small_add = plgpu.kernel(
    lambda a, b, o: o.__setitem__(..., a[...] + b[...]),
    out_type=jax.ShapeDtypeStruct((64, 64), jnp.float32),
    grid=(1,),
    grid_names=("x",),
  )
  big_add = plgpu.kernel(
    lambda a, b, o: o.__setitem__(..., a[...] + b[...]),
    out_type=jax.ShapeDtypeStruct((128, 128), jnp.float32),
    grid=(1,),
    grid_names=("x",),
  )
  dyn_mod_fn = plgpu.kernel(
    dyn_mod, out_type=jax.ShapeDtypeStruct((64, 64), jnp.float32), grid=(1,), grid_names=("x",)
  )
  manual_stage_fn = plgpu.kernel(
    manual_stage,
    out_type=jax.ShapeDtypeStruct((64, 64), jnp.float32),
    scratch_types=[plgpu.SMEM((64, 64), jnp.float32)],
    grid=(1,),
    grid_names=("x",),
  )
  narrow_bf16_fn = plgpu.kernel(
    narrow_bf16, out_type=jax.ShapeDtypeStruct((64, 64), jnp.float32), grid=(1,), grid_names=("x",)
  )
  atomic_epi_fn = plgpu.kernel(
    atomic_epi, out_type=jax.ShapeDtypeStruct((64, 64), jnp.float32), grid=(1,), grid_names=("x",)
  )
  atomic_loop_fn = plgpu.kernel(
    atomic_in_loop, out_type=jax.ShapeDtypeStruct((64, 64), jnp.float32), grid=(1,), grid_names=("x",)
  )

  results = [
    # --- PASSING EXAMPLES ---
    check_case("PASS 1: small 64x64 add", small_add, (x64, x64), expect_rejected=False),
    check_case("PASS 2: 2-stage TMA emit_pipeline", make_tma_pipe(2), (x512,), expect_rejected=False),
    check_case(
      "PASS 3: persistent outer + 2-stage TMA pipe",
      make_persistent_emit_pipe(),
      (x512,),
      expect_rejected=False,
    ),
    check_case("PASS 4: 2-stage pipelined TMA + plgpu.mma", make_piped_mma(), (a_f16, b_f16), expect_rejected=False),
    check_case(
      "PASS 5: exact IEEE div under scientific",
      make_exp_div(False),
      (x512,),
      expect_rejected=False,
      profile="scientific",
    ),
    check_case(
      "WARN 1: approx_math=True div.full/sqrt (no .ftz)",
      make_exp_div(True),
      (x512,),
      expect_rejected=False,
      expect_rules=("unapprox-fp32-in-loop",),
    ),
    check_case(
      "PASS 6: persistent MMA with SMEM+TMA epilogue",
      make_persistent_mma(True),
      (a128_f16, b_f16),
      expect_rejected=False,
    ),
    check_case("PASS 7: atomic_add once in epilogue", atomic_epi_fn, (x64,), expect_rejected=False),
    check_case("PASS 8: inline_mgpu tiled load + TMA store", make_inline_tiled_tma(), (x64,), expect_rejected=False),
    check_case(
      "PASS 9: inline_mgpu bfly shfl in 2-stage pipe",
      make_inline_ptx_pipe("bfly"),
      (x512,),
      expect_rejected=False,
    ),
    check_case(
      "PASS 10: inline_mgpu fast div.approx.ftz.f32",
      make_inline_ptx_pipe("div_fast"),
      (x512,),
      expect_rejected=False,
    ),
    check_case(
      "PASS 11: inline_mgpu 2-stage wait_smem_to_gmem(1)",
      make_inline_tma_store_wait(1),
      (x512,),
      expect_rejected=False,
    ),
    check_case(
      "PASS 12: 2-stage TMA high-reuse FMA (scientific)",
      make_fma_accum(True),
      (x512, x512),
      expect_rejected=False,
      profile="scientific",
    ),
    check_case(
      "PASS 13: 1D bandwidth-bound RMSNorm FMA loop",
      make_fma_accum(False),
      (x512, x512),
      expect_rejected=False,
    ),
    check_case(
      "WARN 2: inline_mgpu div.approx.f32 (missing .ftz)",
      make_inline_ptx_pipe("div_noftz"),
      (x512,),
      expect_rejected=False,
      expect_rules=("unapprox-fp32-in-loop",),
    ),
    # --- FAILING EXAMPLES (including subtle 1-line defects & inline_mgpu) ---
    check_case(
      "FAIL 1: 1-stage TMA emit_pipeline (unpiped)",
      make_tma_pipe(1),
      (x512,),
      expect_rejected=True,
      expect_rules=("unpipelined-async-wait",),
    ),
    check_case(
      "FAIL 2: unpipelined manual TMA + plgpu.mma",
      make_unpiped_mma(),
      (a_f16, b_f16),
      expect_rejected=True,
      expect_rules=("unpipelined-tma-loop",),
    ),
    check_case(
      "FAIL 3: 2-stage TMA high-reuse FMA (missed TC)",
      make_fma_accum(True),
      (x512, x512),
      expect_rejected=True,
      expect_rules=("f32-fma-loop-missed-tc",),
    ),
    check_case(
      "FAIL 4: oversized 128x128 reg tile (spills)",
      big_add,
      (x128, x128),
      expect_rejected=True,
      expect_rules=("register-pressure-cliff",),
    ),
    check_case(
      "FAIL 5: runtime int modulo inside loop",
      dyn_mod_fn,
      (x512, jnp.array([7], jnp.int32)),
      expect_rejected=True,
      expect_rules=("int-divrem-in-loop",),
    ),
    check_case(
      "FAIL 6: manual gmem->smem staging in loop",
      manual_stage_fn,
      (x512,),
      expect_rejected=True,
      expect_rules=("manual-gmem-to-smem-staging",),
    ),
    check_case(
      "FAIL 7: narrow bf16 loop load",
      narrow_bf16_fn,
      (jnp.ones((512, 64), jnp.bfloat16),),
      expect_rejected=True,
      expect_rules=("narrow-gmem-in-loop",),
    ),
    check_case(
      "FAIL 8: custom TOML rule on B200 arch",
      make_piped_mma(),
      (a_f16, b_f16),
      expect_rejected=True,
      expect_rules=("require-tmem-on-blackwell-dc-gemm",),
      arch="b200",
      rules_files=example_rules,
    ),
    check_case(
      "FAIL 9: persistent MMA direct GMEM epi (subtle)",
      make_persistent_mma(False),
      (a128_f16, b_f16),
      expect_rejected=True,
      expect_rules=("generic-addr-space-in-loop",),
    ),
    check_case(
      "FAIL 10: atomic_add tile inside loop (32x red)",
      atomic_loop_fn,
      (x512,),
      expect_rejected=True,
      expect_rules=("serializing-atomics-in-loop",),
    ),
    check_case(
      "FAIL 11: inline_mgpu dynamic shfl.idx (subtle)",
      make_inline_ptx_pipe("idx"),
      (x512,),
      expect_rejected=True,
      expect_rules=("hot-loop-layout-relayout",),
    ),
    check_case(
      "FAIL 12: inline_mgpu exact div.rn.f32 (subtle)",
      make_inline_ptx_pipe("div_rn"),
      (x512,),
      expect_rejected=True,
      expect_rules=("unapprox-fp32-in-loop",),
    ),
    check_case(
      "FAIL 13: inline_mgpu 2-stage wait_smem_to_gmem(0)",
      make_inline_tma_store_wait(0),
      (x512,),
      expect_rejected=True,
      expect_rules=("unpipelined-async-wait",),
    ),
  ]

  with jax.enable_x64():
    x64_f64 = jnp.ones((64, 64), jnp.float64)
    f64_fn = plgpu.kernel(
      lambda a, b, o: o.__setitem__(..., a[...] * b[...] + a[...]),
      out_type=jax.ShapeDtypeStruct((64, 64), jnp.float64),
      grid=(1,),
      grid_names=("x",),
    )
    results.append(
      check_case(
        "FAIL 14: accidental float64 (ML profile)",
        f64_fn,
        (x64_f64, x64_f64),
        expect_rejected=True,
        expect_rules=("accidental-fp64",),
      )
    )
    results.append(
      check_case(
        "PASS 14: intentional float64 (scientific)",
        f64_fn,
        (x64_f64, x64_f64),
        expect_rejected=False,
        profile="scientific",
      )
    )

  passed = sum(results)
  print(f"\nDogfood summary: {passed}/{len(results)} cases matched expectations")
  return 0 if all(results) else 1


if __name__ == "__main__":
  sys.exit(main())
