"""Sweep 2 (N=4096): controlled ablations for H4 (CTA/warp geometry, LDS.128 tree), H5 (persistent CTA + reg-cached w + double-buf SMEM + pipe_x), and H8 (bf16x2 mul)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from gen_kernels import gen_rms_norm_ptx
from harness import bench_fn
from run_sweep1 import bench_graph, eval_variant


def main() -> None:
  torch.manual_seed(0)
  N = 4096
  eps = 1e-6
  tensors = {
    "dram_N4096": (
      torch.randn((32768, N), dtype=torch.bfloat16, device="cuda"),
      torch.randn((N,), dtype=torch.bfloat16, device="cuda"),
      torch.empty((32768, N), dtype=torch.bfloat16, device="cuda"),
    ),
    "l2_N4096": (
      torch.randn((1024, N), dtype=torch.bfloat16, device="cuda"),
      torch.randn((N,), dtype=torch.bfloat16, device="cuda"),
      torch.empty((1024, N), dtype=torch.bfloat16, device="cuda"),
    ),
    "decode_N4096": (
      torch.randn((128, N), dtype=torch.bfloat16, device="cuda"),
      torch.randn((N,), dtype=torch.bfloat16, device="cuda"),
      torch.empty((128, N), dtype=torch.bfloat16, device="cuda"),
    ),
  }

  for name, fn_factory in [
    ("ref_copy_", lambda x, w, y: (lambda: y.copy_(x))),
    ("ref_F.rms_norm", lambda x, w, y: (lambda: F.rms_norm(x, (N,), w, eps))),
  ]:
    row = {}
    for sh_name, (x, w, y) in tensors.items():
      M = x.shape[0]
      fn = fn_factory(x, w, y)
      row[sh_name] = (
        bench_fn(fn, warmup=10, iters=50, bytes_moved=4 * M * N)
        if sh_name.startswith("dram")
        else bench_graph(fn, bytes_moved=4 * M * N)
      )
    print(
      f"{name:<22} | {'-':<11} | {'-':<12} | {'-':<10} | {'-':<10} | "
      f"DRAM={row['dram_N4096'][1]:6.1f} ({row['dram_N4096'][0]:.4f}ms) | "
      f"L2={row['l2_N4096'][1]:6.1f} ({row['l2_N4096'][0]*1e3:5.2f}us) | "
      f"Dec={row['decode_N4096'][1]:5.1f} ({row['decode_N4096'][0]*1e3:4.2f}us)"
    )
  print("-" * 135)

  # (label, kw, persistent_ctas)
  variants = [
    # Baseline from Sweep 1
    ("s2_t256_base", dict(N=N, threads=256, vec_u32=8), None),
    # H4d: LDS.128 vectorized SMEM reduction + balanced binary tree
    ("s2_t256_vecred", dict(N=N, threads=256, vec_u32=8, vec_smem_red=True), None),
    # H4: Thread/warp geometry sweep (1 warp/row = 0 bar.sync, 2 warps, 4 warps, 16 warps)
    ("s2_t512_v4_vecred", dict(N=N, threads=512, vec_u32=4, vec_smem_red=True), None),
    ("s2_t128_v8_vecred", dict(N=N, threads=128, vec_u32=8, vec_smem_red=True), None),
    ("s2_t64_v8_vecred", dict(N=N, threads=64, vec_u32=8, vec_smem_red=True), None),
    ("s2_t32_v8_nobar", dict(N=N, threads=32, vec_u32=8), None),
    ("s2_t32x4_v8_nobar", dict(N=N, threads=32, vec_u32=8, rows_per_cta=4), None),
    ("s2_t64x2_v8_vecred", dict(N=N, threads=64, vec_u32=8, rows_per_cta=2, vec_smem_red=True), None),
    ("s2_t128x2_v8_vecred", dict(N=N, threads=128, vec_u32=8, rows_per_cta=2, vec_smem_red=True), None),
    # H5: Persistent CTAs (70 SMs * 4 = 280 CTAs, or * 6 = 420 CTAs) with register-cached w
    ("s2_pers280_t256", dict(N=N, threads=256, vec_u32=8, persistent=True, vec_smem_red=True), 280),
    ("s2_pers420_t256", dict(N=N, threads=256, vec_u32=8, persistent=True, vec_smem_red=True), 420),
    ("s2_pers280_t256_unw", dict(N=N, threads=256, vec_u32=8, persistent=True, vec_smem_red=True, unpack_w_once=True), 280),
    ("s2_pers280_t256_pipe", dict(N=N, threads=256, vec_u32=8, persistent=True, vec_smem_red=True, pipe_x=True), 280),
    ("s2_pers420_t128", dict(N=N, threads=128, vec_u32=8, persistent=True, vec_smem_red=True), 420),
    ("s2_pers560_t128", dict(N=N, threads=128, vec_u32=8, persistent=True, vec_smem_red=True), 560),
  ]

  for label, kw, pctas in variants:
    ptx = gen_rms_norm_ptx(name=label, **kw)
    eval_variant(label, ptx, label, kw["threads"], kw.get("rows_per_cta", 1), pctas, tensors, eps)


if __name__ == "__main__":
  main()
