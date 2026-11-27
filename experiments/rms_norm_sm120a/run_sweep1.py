"""Sweep 1 (N=4096): controlled one-variable-at-a-time ablations for H1, H2, H3, H6."""

from __future__ import annotations

import ctypes
import re

import torch
import torch.nn.functional as F
from gen_kernels import gen_rms_norm_ptx
from harness import EXP_DIR, PtxKernel, bench_fn, check_correctness

KERN_DIR = EXP_DIR / "kernels"
KERN_DIR.mkdir(exist_ok=True)


def parse_ptxas_regs(log: str) -> str:
  m_reg = re.search(r"Used (\d+) registers", log)
  m_smem = re.search(r"(\d+) bytes smem", log)
  m_spill = re.search(r"(\d+) bytes spill stores", log)
  r = m_reg.group(1) if m_reg else "?"
  s = m_smem.group(1) if m_smem else "0"
  sp = f", spill={m_spill.group(1)}B" if (m_spill and m_spill.group(1) != "0") else ""
  return f"{r}r/{s}B{sp}"


def bench_graph(fn, *, warmup: int = 10, graph_reps: int = 50, outer_iters: int = 20, bytes_moved: int = 0):
  """Measure pure GPU execution time (zero Python/launch overhead) using a CUDA Graph replay."""
  for _ in range(warmup):
    fn()
  torch.cuda.synchronize()
  g = torch.cuda.CUDAGraph()
  with torch.cuda.graph(g):
    for _ in range(graph_reps):
      fn()
  torch.cuda.synchronize()
  s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
  s.record()
  for _ in range(outer_iters):
    g.replay()
  e.record()
  torch.cuda.synchronize()
  ms = s.elapsed_time(e) / (outer_iters * graph_reps)
  gbps = (bytes_moved / (ms * 1e6)) if bytes_moved > 0 else 0.0
  return ms, gbps


def eval_variant(
  label: str,
  ptx_src: str,
  entry: str,
  threads: int,
  rows_per_cta: int,
  persistent_ctas: int | None,
  tensors: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
  eps: float = 1e-6,
) -> dict[str, tuple[float, float]]:
  p = KERN_DIR / f"{label}.ptx"
  p.write_text(ptx_src)
  kern = PtxKernel(p, entry, vet=True)
  regs_str = parse_ptxas_regs(kern.ptxas_log)
  vet_status = "PASS"
  if kern.vet_report is not None:
    nf = len(kern.vet_report.get("findings", []))
    if nf > 0:
      ids = [f"{f['severity']}:{f['rule_id']}" for f in kern.vet_report["findings"]]
      vet_status = ",".join(ids)
  sass = kern.sass_summary()
  ldg_n = sum(v for k, v in sass.items() if k.startswith("LDG"))
  stg_n = sum(v for k, v in sass.items() if k.startswith("STG"))
  bar_n = sum(v for k, v in sass.items() if k.startswith("BAR"))

  res: dict[str, tuple[float, float]] = {}
  max_err = 0.0
  for sh_name, (x, w, y) in tensors.items():
    M, N = x.shape
    y.zero_()
    total_threads = threads * rows_per_cta
    grid_x = persistent_ctas if persistent_ctas is not None else (M + rows_per_cta - 1) // rows_per_cta
    args = [
      ctypes.c_uint64(x.data_ptr()),
      ctypes.c_uint64(w.data_ptr()),
      ctypes.c_uint64(y.data_ptr()),
      ctypes.c_uint32(M),
      ctypes.c_float(eps),
    ]
    kern.launch((grid_x, 1, 1), (total_threads, 1, 1), args)
    torch.cuda.synchronize()
    err, mis = check_correctness(y, x, w, eps)
    assert err < 0.05 and mis < 0.005, f"{label} failed correctness on {sh_name}: err={err}, mis={mis}"
    max_err = max(max_err, err)

    bytes_moved = 4 * M * N
    if sh_name.startswith("dram"):
      ms, bw = bench_fn(
        lambda gx=grid_x, tt=total_threads, a=args: kern.launch((gx, 1, 1), (tt, 1, 1), a),
        warmup=10,
        iters=50,
        bytes_moved=bytes_moved,
      )
    else:
      ms, bw = bench_graph(
        lambda gx=grid_x, tt=total_threads, a=args: kern.launch((gx, 1, 1), (tt, 1, 1), a),
        bytes_moved=bytes_moved,
      )
    res[sh_name] = (ms, bw)

  print(
    f"{label:<22} | {regs_str:<11} | L={ldg_n:2d} S={stg_n:2d} B={bar_n} | vet={vet_status:<6} | err={max_err:.4f} | "
    f"DRAM={res['dram_N4096'][1]:6.1f} ({res['dram_N4096'][0]:.4f}ms) | "
    f"L2={res['l2_N4096'][1]:6.1f} ({res['l2_N4096'][0]*1e3:5.2f}us) | "
    f"Dec={res['decode_N4096'][1]:5.1f} ({res['decode_N4096'][0]*1e3:4.2f}us)"
  )
  kern.close()
  return res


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

  # Reference CUDA-Graph baselines (apples-to-apples GPU kernel time for L2 & decode!)
  for name, fn_factory in [
    ("ref_copy_", lambda x, w, y: (lambda: y.copy_(x))),
    ("ref_F.rms_norm", lambda x, w, y: (lambda: F.rms_norm(x, (N,), w, eps))),
  ]:
    row = {}
    for sh_name, (x, w, y) in tensors.items():
      M = x.shape[0]
      fn = fn_factory(x, w, y)
      if sh_name.startswith("dram"):
        row[sh_name] = bench_fn(fn, warmup=10, iters=50, bytes_moved=4 * M * N)
      else:
        row[sh_name] = bench_graph(fn, bytes_moved=4 * M * N)
    print(
      f"{name:<22} | {'-':<11} | {'-':<12} | {'-':<10} | {'-':<10} | "
      f"DRAM={row['dram_N4096'][1]:6.1f} ({row['dram_N4096'][0]:.4f}ms) | "
      f"L2={row['l2_N4096'][1]:6.1f} ({row['l2_N4096'][0]*1e3:5.2f}us) | "
      f"Dec={row['decode_N4096'][1]:5.1f} ({row['decode_N4096'][0]*1e3:4.2f}us)"
    )
  print("-" * 135)

  variants = [
    ("v0_v4_base", dict(N=N, threads=256, vec_u32=4)),
    ("v1_v8_ldg256", dict(N=N, threads=256, vec_u32=8)),
    ("v2_v8_cs", dict(N=N, threads=256, vec_u32=8, x_cache=".cs", y_cache=".cs")),
    ("v3_v8_na256", dict(N=N, threads=256, vec_u32=8, x_cache=".nc.L1::no_allocate.L2::256B", y_cache=".cs")),
    ("v4_v8_evict", dict(N=N, threads=256, vec_u32=8, use_evict_hint=True)),
    ("v5_v8_preload_w", dict(N=N, threads=256, vec_u32=8, x_cache=".cs", y_cache=".cs", preload_w=True)),
    ("v6_v8_cvt_bf16", dict(N=N, threads=256, vec_u32=8, x_cache=".cs", y_cache=".cs", use_shl_unpack=False)),
    ("v7_v8_no_nr", dict(N=N, threads=256, vec_u32=8, x_cache=".cs", y_cache=".cs", nr_refine=False)),
  ]
  for label, kw in variants:
    ptx = gen_rms_norm_ptx(name=label, **kw)
    eval_variant(label, ptx, label, kw["threads"], kw.get("rows_per_cta", 1), None, tensors, eps)


if __name__ == "__main__":
  main()
