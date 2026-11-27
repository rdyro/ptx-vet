"""Sweep 4 (N=4096): testing anti-CSE `prmt.b32` register compression (zero spills at <=40 regs / 100% occupancy!)."""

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

  variants = [
    ("s4_t256_base", dict(N=N, threads=256, vec_u32=8), None),
    ("s4_t256_nocse", dict(N=N, threads=256, vec_u32=8, anti_cse_prmt=True), None),
    ("s4_t256_nocse_m32", dict(N=N, threads=256, vec_u32=8, anti_cse_prmt=True, maxnreg=32), None),
    ("s4_t128_nocse", dict(N=N, threads=128, vec_u32=8, vec_smem_red=True, anti_cse_prmt=True), None),
    ("s4_t128_nocse_m40", dict(N=N, threads=128, vec_u32=8, vec_smem_red=True, anti_cse_prmt=True, maxnreg=40), None),
    ("s4_t64_nocse", dict(N=N, threads=64, vec_u32=8, vec_smem_red=True, anti_cse_prmt=True), None),
    ("s4_t32_nocse", dict(N=N, threads=32, vec_u32=8, anti_cse_prmt=True), None),
    ("s4_pers420_t256_nc", dict(N=N, threads=256, vec_u32=8, persistent=True, vec_smem_red=True, anti_cse_prmt=True), 420),
    ("s4_pers420_t256_m40", dict(N=N, threads=256, vec_u32=8, persistent=True, vec_smem_red=True, anti_cse_prmt=True, maxnreg=40), 420),
    ("s4_pers280_t256_m40", dict(N=N, threads=256, vec_u32=8, persistent=True, vec_smem_red=True, anti_cse_prmt=True, maxnreg=40), 280),
    ("s4_pers420_pipe_m40", dict(N=N, threads=256, vec_u32=8, persistent=True, vec_smem_red=True, pipe_x=True, anti_cse_prmt=True, maxnreg=40), 420),
    ("s4_pers280_pipe_nc", dict(N=N, threads=256, vec_u32=8, persistent=True, vec_smem_red=True, pipe_x=True, anti_cse_prmt=True), 280),
    ("s4_pers420_t128_m40", dict(N=N, threads=128, vec_u32=8, persistent=True, vec_smem_red=True, anti_cse_prmt=True, maxnreg=40), 420),
    ("s4_pers840_t128_m40", dict(N=N, threads=128, vec_u32=8, persistent=True, vec_smem_red=True, anti_cse_prmt=True, maxnreg=40), 840),
  ]

  for label, kw, pctas in variants:
    ptx = gen_rms_norm_ptx(name=label, **kw)
    eval_variant(label, ptx, label, kw["threads"], kw.get("rows_per_cta", 1), pctas, tensors, eps)


if __name__ == "__main__":
  main()
