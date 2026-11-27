"""Sweep 5: Test 1-LDS + log2(W)-SHFL reduction AND scale across N = 2048, 4096, 8192, 16384
(both DRAM-resident and L2/decode regimes) against F.rms_norm, Triton, and bare LDG.256 copy."""

from __future__ import annotations

import ctypes

import torch
import torch.nn.functional as F
from gen_kernels import gen_rms_norm_ptx
from harness import EXP_DIR, PtxKernel, bench_fn, check_correctness, triton_rms_norm
from run_sweep1 import bench_graph, parse_ptxas_regs

KERN_DIR = EXP_DIR / "kernels"
KERN_DIR.mkdir(exist_ok=True)


def run_case(label: str, M: int, N: int, variants: list[tuple[str, dict]], eps: float = 1e-6) -> None:
  torch.manual_seed(0)
  x = torch.randn((M, N), dtype=torch.bfloat16, device="cuda")
  w = torch.randn((N,), dtype=torch.bfloat16, device="cuda")
  y = torch.empty_like(x)
  bytes_moved = 4 * M * N
  is_dram = bytes_moved > 64 * 1024 * 1024
  timer = (lambda fn: bench_fn(fn, warmup=10, iters=50, bytes_moved=bytes_moved)) if is_dram else (
    lambda fn: bench_graph(fn, bytes_moved=bytes_moved)
  )

  ms_cp, bw_cp = timer(lambda: y.copy_(x))
  ms_pt, bw_pt = timer(lambda: F.rms_norm(x, (N,), w, eps))
  # Pre-allocated triton for apples-to-apples L2/decode timing!
  best_tr = (1e9, 0.0, 0)
  for nw in (4, 8, 16):
    ms_tr, bw_tr = timer(lambda nw=nw: triton_rms_norm(x, w, eps, num_warps=nw))
    if ms_tr < best_tr[0]:
      best_tr = (ms_tr, bw_tr, nw)

  print(f"\n=== {label} (M={M}, N={N}, {bytes_moved/1e6:.1f} MB) ===")
  unit = "ms" if is_dram else "us"
  scale = 1.0 if is_dram else 1e3
  print(f"  {'torch.copy_':<26} | {'-':<10} | {'-':<11} | {'-':<8} | {ms_cp*scale:7.3f} {unit} | {bw_cp:7.1f} GB/s")
  print(f"  {'F.rms_norm (ATen)':<26} | {'-':<10} | {'-':<11} | {'-':<8} | {ms_pt*scale:7.3f} {unit} | {bw_pt:7.1f} GB/s")
  print(
    f"  {f'triton (nw={best_tr[2]})':<26} | {'-':<10} | {'-':<11} | {'-':<8} | "
    f"{best_tr[0]*scale:7.3f} {unit} | {best_tr[1]:7.1f} GB/s"
  )

  for vname, kw in variants:
    full_name = f"s5_{label}_{vname}"
    ptx = gen_rms_norm_ptx(name=full_name, N=N, **kw)
    p = KERN_DIR / f"{full_name}.ptx"
    p.write_text(ptx)
    kern = PtxKernel(p, full_name, vet=True)
    regs = parse_ptxas_regs(kern.ptxas_log)
    vet = "PASS"
    if kern.vet_report and kern.vet_report.get("findings"):
      vet = ",".join(f"{f['severity']}:{f['rule_id']}" for f in kern.vet_report["findings"])
    sass = kern.sass_summary()
    ldg_n = sum(v for k, v in sass.items() if k.startswith("LDG"))
    stg_n = sum(v for k, v in sass.items() if k.startswith("STG"))
    bar_n = sum(v for k, v in sass.items() if k.startswith("BAR"))

    threads = kw["threads"]
    rpc = kw.get("rows_per_cta", 1)
    gx = (M + rpc - 1) // rpc
    args = [
      ctypes.c_uint64(x.data_ptr()),
      ctypes.c_uint64(w.data_ptr()),
      ctypes.c_uint64(y.data_ptr()),
      ctypes.c_uint32(M),
      ctypes.c_float(eps),
    ]
    y.zero_()
    kern.launch((gx, 1, 1), (threads * rpc, 1, 1), args)
    torch.cuda.synchronize()
    err, mis = check_correctness(y, x, w, eps)
    assert err < 0.05 and mis < 0.005, f"{full_name} err={err} mis={mis}"
    ms, bw = timer(lambda gx=gx, tt=threads * rpc, a=args, k=kern: k.launch((gx, 1, 1), (tt, 1, 1), a))
    speedup_pt = ms_pt / ms
    print(
      f"  {vname:<26} | {regs:<10} | L={ldg_n:2d} S={stg_n:2d} B={bar_n} | {vet:<8} | "
      f"{ms*scale:7.3f} {unit} | {bw:7.1f} GB/s | {speedup_pt:.2f}x vs ATen"
    )
    kern.close()


def main() -> None:
  # 1. N=4096: test 1-LDS + 3-SHFL vs serial 8-LDS on DRAM, L2, and decode!
  v4096 = [
    ("t256_serial_lds", dict(threads=256, vec_u32=8)),
    ("t256_shfl_red", dict(threads=256, vec_u32=8, shfl_smem_red=True)),
    ("t256_shfl_red_m32", dict(threads=256, vec_u32=8, shfl_smem_red=True, anti_cse_prmt=True, maxnreg=32)),
  ]
  run_case("dram_N4096", 32768, 4096, v4096)
  run_case("l2_N4096", 1024, 4096, v4096)
  run_case("dec_N4096", 128, 4096, v4096)

  # 2. N=2048: 128 threads x 1 LDG.256 vs 64 threads x 2 LDG.256 vs 32 threads (0 bar.sync!)
  v2048 = [
    ("t128_v8_shfl", dict(threads=128, vec_u32=8, shfl_smem_red=True)),
    ("t128x2_v8_shfl", dict(threads=128, vec_u32=8, rows_per_cta=2, shfl_smem_red=True)),
    ("t64_v8_shfl", dict(threads=64, vec_u32=8, shfl_smem_red=True)),
    ("t32_v8_nobar", dict(threads=32, vec_u32=8, anti_cse_prmt=True)),
    ("t32x4_v8_nobar", dict(threads=32, vec_u32=8, rows_per_cta=4, anti_cse_prmt=True)),
  ]
  run_case("dram_N2048", 65536, 2048, v2048)
  run_case("l2_N2048", 2048, 2048, v2048)
  run_case("dec_N2048", 128, 2048, v2048)

  # 3. N=8192: 512 threads x 1 LDG.256 vs 256 threads x 2 LDG.256
  v8192 = [
    ("t512_v8_shfl", dict(threads=512, vec_u32=8, shfl_smem_red=True)),
    ("t256_v8_shfl", dict(threads=256, vec_u32=8, shfl_smem_red=True)),
    ("t256_v8_shfl_nc", dict(threads=256, vec_u32=8, shfl_smem_red=True, anti_cse_prmt=True)),
  ]
  run_case("dram_N8192", 16384, 8192, v8192)
  run_case("l2_N8192", 512, 8192, v8192)
  run_case("dec_N8192", 128, 8192, v8192)

  # 4. N=16384: 1024 threads x 1 LDG.256 vs 512 threads x 2 LDG.256 (remember ATen collapsed to 616 GB/s!)
  v16384 = [
    ("t1024_v8_shfl", dict(threads=1024, vec_u32=8, shfl_smem_red=True)),
    ("t512_v8_shfl", dict(threads=512, vec_u32=8, shfl_smem_red=True)),
    ("t512_v8_shfl_nc", dict(threads=512, vec_u32=8, shfl_smem_red=True, anti_cse_prmt=True)),
  ]
  run_case("dram_N16384", 8192, 16384, v16384)
  run_case("l2_N16384", 256, 16384, v16384)
  run_case("dec_N16384", 64, 16384, v16384)


if __name__ == "__main__":
  main()
