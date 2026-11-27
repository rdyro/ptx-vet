"""Production raw PTX sm_120a BF16 rms_norm dispatcher + full verification & benchmark suite."""

from __future__ import annotations

import ctypes

import torch
import torch.nn.functional as F
from gen_kernels import gen_rms_norm_ptx
from harness import EXP_DIR, PtxKernel, bench_fn, check_correctness, triton_rms_norm
from run_sweep1 import bench_graph, parse_ptxas_regs

KERN_DIR = EXP_DIR / "kernels"
KERN_DIR.mkdir(exist_ok=True)


class Sm120RmsNorm:
  """Auto-dispatching raw PTX 8.8 (sm_120a) BF16 RMSNorm using LDG.256/STG.256 kernels."""

  def __init__(self) -> None:
    self._specs: dict[tuple[int, str], tuple[PtxKernel, int, int]] = {}
    spec_defs = {
      (2048, "large"): dict(N=2048, threads=128, vec_u32=8, rows_per_cta=2, vec_smem_red=True),
      (2048, "small"): dict(N=2048, threads=256, vec_u32=4, rows_per_cta=1, vec_smem_red=True),
      (4096, "all"): dict(N=4096, threads=256, vec_u32=8, rows_per_cta=1),
      (8192, "all"): dict(N=8192, threads=512, vec_u32=8, rows_per_cta=1, shfl_smem_red=True),
      (16384, "large"): dict(N=16384, threads=1024, vec_u32=8, rows_per_cta=1, vec_smem_red=True),
      (16384, "small"): dict(N=16384, threads=512, vec_u32=8, rows_per_cta=1, vec_smem_red=True),
      (32768, "all"): dict(N=32768, threads=1024, vec_u32=8, rows_per_cta=1, vec_smem_red=True),
    }
    for (n_dim, tier), kw in spec_defs.items():
      name = f"final_rms_norm_N{n_dim}_{tier}"
      p = KERN_DIR / f"{name}.ptx"
      p.write_text(gen_rms_norm_ptx(name=name, **kw))
      kern = PtxKernel(p, name, vet=True)
      self._specs[(n_dim, tier)] = (kern, kw["threads"], kw["rows_per_cta"])

    self._generic = PtxKernel(KERN_DIR / "rms_norm_generic_sm120a.ptx", "rms_norm_generic_sm120a", vet=True)

  def _pick(self, M: int, N: int, aligned32: bool):
    if aligned32:
      if N == 2048:
        return self._specs[(2048, "small" if M <= 256 else "large")]
      if N == 4096:
        return self._specs[(4096, "all")]
      if N == 8192:
        return self._specs[(8192, "all")]
      if N == 16384:
        return self._specs[(16384, "small" if M <= 1024 else "large")]
      if N == 32768:
        return self._specs[(32768, "all")]
    return None

  def run_into(self, x: torch.Tensor, w: torch.Tensor, y: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    assert x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16 and y.dtype == torch.bfloat16
    assert x.is_contiguous() and w.is_contiguous() and y.is_contiguous()
    M, N = x.shape
    aligned32 = (x.data_ptr() | w.data_ptr() | y.data_ptr()) % 32 == 0
    picked = self._pick(M, N, aligned32)
    if picked is not None:
      kern, threads, rpc = picked
      gx = (M + rpc - 1) // rpc
      args = [
        ctypes.c_uint64(x.data_ptr()),
        ctypes.c_uint64(w.data_ptr()),
        ctypes.c_uint64(y.data_ptr()),
        ctypes.c_uint32(M),
        ctypes.c_float(eps),
      ]
      kern.launch((gx, 1, 1), (threads * rpc, 1, 1), args)
    else:
      args = [
        ctypes.c_uint64(x.data_ptr()),
        ctypes.c_uint64(w.data_ptr()),
        ctypes.c_uint64(y.data_ptr()),
        ctypes.c_uint32(M),
        ctypes.c_uint32(N),
        ctypes.c_float(eps),
      ]
      self._generic.launch((M, 1, 1), (256, 1, 1), args)
    return y

  def close(self) -> None:
    for kern, _, _ in self._specs.values():
      kern.close()
    self._generic.close()


def main() -> None:
  runner = Sm120RmsNorm()

  print("=== ptx-vet & ptxas -v Audit of All Final Raw PTX Kernels ===")
  all_kerns = [(f"N{n}_{t}", k) for (n, t), (k, _, _) in runner._specs.items()] + [("generic", runner._generic)]
  for tag, k in all_kerns:
    regs = parse_ptxas_regs(k.ptxas_log)
    findings = k.vet_report.get("findings", []) if k.vet_report else []
    vet_str = "PASS (0 findings)" if not findings else ", ".join(f"{f['severity']}:{f['rule_id']}" for f in findings)
    sass = k.sass_summary()
    ldg = sum(v for op, v in sass.items() if op.startswith("LDG"))
    stg = sum(v for op, v in sass.items() if op.startswith("STG"))
    bar = sum(v for op, v in sass.items() if op.startswith("BAR"))
    print(f"  {tag:<14} | {regs:<11} | LDG={ldg:2d} STG={stg:2d} BAR={bar} | ptx-vet: {vet_str}")

  # 1. Adversarial edge-case correctness sweep
  print("\n=== Adversarial Edge-Case Correctness Sweep ===")
  eps = 1e-6
  edge_shapes = [
    (1, 1), (1, 15), (1, 16), (1, 17), (7, 1536), (13, 3072), (31, 4095),
    (32, 4096), (33, 4097), (64, 5120), (17, 6144), (19, 12288), (128, 32768),
  ]
  torch.manual_seed(42)
  for M, N in edge_shapes:
    x = torch.randn((M, N), dtype=torch.bfloat16, device="cuda")
    w = torch.randn((N,), dtype=torch.bfloat16, device="cuda")
    y = torch.empty_like(x)
    runner.run_into(x, w, y, eps)
    torch.cuda.synchronize()
    err, mis = check_correctness(y, x, w, eps)
    assert err < 0.05 and mis < 0.005, f"Edge case ({M}, {N}) failed: err={err}, mis={mis}"
  # Also test unaligned contiguous 1D slice offset by 2 bytes (not 32B aligned!)
  buf = torch.randn((16 * 4096 + 1,), dtype=torch.bfloat16, device="cuda")
  x_off = buf[1:].view(16, 4096)
  w_off = torch.randn((4097,), dtype=torch.bfloat16, device="cuda")[1:]
  y_off = torch.empty((16 * 4096 + 1,), dtype=torch.bfloat16, device="cuda")[1:].view(16, 4096)
  runner.run_into(x_off, w_off, y_off, eps)
  torch.cuda.synchronize()
  err_u, mis_u = check_correctness(y_off, x_off, w_off, eps)
  assert err_u < 0.05 and mis_u < 0.005, f"Unaligned failed: err={err_u}, mis={mis_u}"
  print(f"  All {len(edge_shapes)} edge shapes + unaligned-pointer fallback PASSED (unaligned max_err={err_u:.4f})!")

  # 2. Full benchmark matrix (specialized + generic non-power-of-2 shapes!)
  print("\n=== Final Benchmark Matrix (Raw PTX sm_120a vs ATen F.rms_norm vs Triton vs copy_) ===")
  print(
    f"{'Shape':<16} {'M x N':<13} | {'copy_':>9} | {'ATen':>9} | {'Triton':>9} | "
    f"{'Raw PTX':>9} | {'vs ATen':>7} | {'vs Trit':>7} | {'% copy':>6}"
  )
  print("-" * 106)
  bench_shapes = [
    ("dram_N2048", 65536, 2048),
    ("dram_N4096", 32768, 4096),
    ("dram_N8192", 16384, 8192),
    ("dram_N16384", 8192, 16384),
    ("dram_N5120_gen", 26214, 5120),
    ("dram_N32768", 4096, 32768),
    ("dram_N24576_gen", 5461, 24576),
    ("l2_N2048", 2048, 2048),
    ("l2_N4096", 1024, 4096),
    ("l2_N8192", 512, 8192),
    ("l2_N16384", 256, 16384),
    ("l2_N3072_gen", 1365, 3072),
    ("dec_N2048", 128, 2048),
    ("dec_N4096", 128, 4096),
    ("dec_N8192", 128, 8192),
    ("dec_N16384", 64, 16384),
    ("dec_N3072_gen", 128, 3072),
  ]
  for label, M, N in bench_shapes:
    torch.manual_seed(0)
    x = torch.randn((M, N), dtype=torch.bfloat16, device="cuda")
    w = torch.randn((N,), dtype=torch.bfloat16, device="cuda")
    y = torch.empty_like(x)
    bytes_moved = 4 * M * N
    is_dram = bytes_moved > 64 * 1024 * 1024
    timer = (
      (lambda fn, bm=bytes_moved: bench_fn(fn, warmup=10, iters=50, bytes_moved=bm))
      if is_dram
      else (lambda fn, bm=bytes_moved: bench_graph(fn, bytes_moved=bm))
    )

    # Correctness check
    y.zero_()
    runner.run_into(x, w, y, eps)
    torch.cuda.synchronize()
    err, mis = check_correctness(y, x, w, eps)
    # 1 BF16 ULP at |val| ~ 12 is 0.0625; check max_err <= 0.0625 and mismatch_rate < 1e-4
    assert err <= 0.0625 and mis < 1e-4, f"{label} err={err} mis={mis}"

    ms_cp, bw_cp = timer(lambda dst=y, src=x: dst.copy_(src))
    ms_pt, bw_pt = timer(lambda src=x, n=N, wt=w: F.rms_norm(src, (n,), wt, eps))
    best_tr = (1e9, 0.0)
    for nw in (4, 8, 16):
      m_t, b_t = timer(lambda src=x, wt=w, nw=nw: triton_rms_norm(src, wt, eps, num_warps=nw))
      if m_t < best_tr[0]:
        best_tr = (m_t, b_t)
    ms_raw, bw_raw = timer(lambda src=x, wt=w, dst=y: runner.run_into(src, wt, dst, eps))
    print(
      f"{label:<16} {f'{M}x{N}':<13} | {bw_cp:7.1f}  | {bw_pt:7.1f}  | {best_tr[1]:7.1f}  | "
      f"{bw_raw:7.1f}  | {ms_pt/ms_raw:6.2f}x | {best_tr[0]/ms_raw:6.2f}x | {100*bw_raw/bw_cp:5.1f}%"
    )

  runner.close()


if __name__ == "__main__":
  main()
