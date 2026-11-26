"""Live Mosaic GPU (Pallas) dogfooding suite for ptx-vet (passing and intentionally failing examples).

Run from repo root:
  PYTHONPATH=. /home/rdyro/venv/bin/python examples/mgpu_dogfood.py
"""

from __future__ import annotations

import pathlib
import sys

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu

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
  tags = [
    f"{f['severity'].upper()}:{f['rule_id']}(L{f['line']},d={f['loop_depth']},x{f['count']})"
    for f in all_findings
  ]
  ok = (rejected == expect_rejected) and all(r in found_ids for r in expect_rules)
  status = "OK  " if ok else "FAIL"
  verdict = "REJECT" if rejected else ("WARN" if warns else "PASS")
  print(f"[{status}] [{verdict:6s}] {label:46s} | live={peak_live:3d} | {', '.join(tags) or 'clean'}")
  if not ok:
    print(f"       expected rejected={expect_rejected}, rules>={expect_rules}, got {sorted(found_ids)}")
  return ok


def main() -> int:
  x512 = jnp.ones((512, 64), jnp.float32)
  x128 = jnp.ones((128, 128), jnp.float32)
  x64 = jnp.ones((64, 64), jnp.float32)
  a_f16 = jnp.ones((64, 256), jnp.float16)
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

  def dyn_mod(xg, dg, og):
    d = dg[0]
    step = lambda i, a: a + xg[pl.ds(((i * 3) % d) * 64, 64), :]
    og[...] = lax.fori_loop(0, 16, step, jnp.zeros((64, 64), jnp.float32))

  def manual_stage(xg, og, smem):
    def body(i, acc):
      smem[...] = xg[pl.ds(i * 64, 64), :]
      plgpu.commit_smem()
      return acc + smem[...]

    og[...] = lax.fori_loop(0, 8, body, jnp.zeros((64, 64), jnp.float32))

  def narrow_bf16(xg, og):
    step = lambda i, a: a + xg[pl.ds(i * 64, 64), :].astype(jnp.float32)
    og[...] = lax.fori_loop(0, 8, step, jnp.zeros((64, 64), jnp.float32))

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
    # --- FAILING EXAMPLES ---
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
      "FAIL 3: exact div/sqrt in ML profile",
      make_exp_div(False),
      (x512,),
      expect_rejected=True,
      expect_rules=("unapprox-fp32-in-loop",),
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
        "FAIL 9: accidental float64 (ML profile)",
        f64_fn,
        (x64_f64, x64_f64),
        expect_rejected=True,
        expect_rules=("accidental-fp64",),
      )
    )
    results.append(
      check_case(
        "PASS 6: intentional float64 (scientific)",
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
