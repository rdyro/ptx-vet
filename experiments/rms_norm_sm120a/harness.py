"""Benchmark, correctness oracle, ptxas/nvdisasm/ptx-vet harness for raw PTX rms_norm on sm_120a."""

from __future__ import annotations

import ctypes
import json
import os
import pathlib
import shutil
import subprocess
import sys

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

EXP_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent.parent
PTXAS = os.environ.get("PTXAS", shutil.which("ptxas") or "/usr/local/cuda/bin/ptxas")
NVDISASM = os.environ.get("NVDISASM", shutil.which("nvdisasm") or "/usr/local/cuda/bin/nvdisasm")
PTX_VET_BIN = pathlib.Path(
  os.environ.get("PTX_VET_BIN") or shutil.which("ptx-vet") or (REPO_ROOT / "target" / "release" / "ptx-vet")
)

SHAPES = [
  ("dram_N4096", 32768, 4096),
  ("dram_N8192", 16384, 8192),
  ("dram_N2048", 65536, 2048),
  ("dram_N16384", 8192, 16384),
  ("l2_N4096", 1024, 4096),
  ("decode_N4096", 128, 4096),
]

_LIBCUDA = ctypes.CDLL("libcuda.so.1")
_LIBCUDA.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
_LIBCUDA.cuModuleLoadData.restype = ctypes.c_int
_LIBCUDA.cuModuleUnload.argtypes = [ctypes.c_void_p]
_LIBCUDA.cuModuleUnload.restype = ctypes.c_int
_LIBCUDA.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
_LIBCUDA.cuModuleGetFunction.restype = ctypes.c_int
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


def _cu_check(rc: int, msg: str) -> None:
  if rc != 0:
    raise RuntimeError(f"CUDA Driver error {rc} in {msg}")


class PtxKernel:
  """Compiles a raw PTX file via ptxas -arch=sm_120a, vets it with ptx-vet, and launches via libcuda."""

  def __init__(self, ptx_path: pathlib.Path, entry_name: str, *, opt: str = "-O3", vet: bool = True) -> None:
    self.ptx_path = ptx_path
    self.entry_name = entry_name
    self.cubin_path = ptx_path.with_suffix(".cubin")

    # 1. Vet with our own ptx-vet (performance + static correctness + 32-lane warp sim)
    self.vet_report = None
    if vet and PTX_VET_BIN.exists():
      r = subprocess.run([str(PTX_VET_BIN), "--json", str(ptx_path)], capture_output=True, text=True)
      if r.returncode in (0, 1):
        self.vet_report = json.loads(r.stdout)

    # 2. Assemble with ptxas -v -arch=sm_120a
    proc = subprocess.run(
      [PTXAS, "-v", opt, "-arch=sm_120a", str(ptx_path), "-o", str(self.cubin_path)],
      capture_output=True,
      text=True,
    )
    if proc.returncode != 0:
      raise RuntimeError(f"ptxas failed on {ptx_path}:\n{proc.stderr}")
    self.ptxas_log = proc.stderr.strip()

    # 3. Load into current PyTorch CUDA context
    torch.cuda.init()
    torch.empty(1, device="cuda")
    cubin = self.cubin_path.read_bytes()
    self._cubin_buf = ctypes.create_string_buffer(cubin)
    self.module = ctypes.c_void_p()
    self.func = ctypes.c_void_p()
    _cu_check(_LIBCUDA.cuModuleLoadData(ctypes.byref(self.module), self._cubin_buf), "cuModuleLoadData")
    _cu_check(
      _LIBCUDA.cuModuleGetFunction(ctypes.byref(self.func), self.module, entry_name.encode()),
      f"cuModuleGetFunction({entry_name})",
    )

  def sass_summary(self) -> dict[str, int]:
    proc = subprocess.run([NVDISASM, str(self.cubin_path)], capture_output=True, text=True)
    counts: dict[str, int] = {}
    for line in proc.stdout.splitlines():
      if "/*" not in line or "*/" not in line:
        continue
      body = line.split("*/", 1)[1].strip()
      if body.startswith("@"):
        parts = body.split(None, 2)
        op = parts[1] if len(parts) > 1 else ""
      else:
        op = body.split(None, 1)[0] if body else ""
      op = op.rstrip(";")
      if op:
        counts[op] = counts.get(op, 0) + 1
    return counts

  def launch(
    self,
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
    args: list[ctypes._SimpleCData],
    smem_bytes: int = 0,
  ) -> None:
    ptrs = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    _cu_check(
      _LIBCUDA.cuLaunchKernel(
        self.func,
        grid[0],
        grid[1],
        grid[2],
        block[0],
        block[1],
        block[2],
        smem_bytes,
        stream,
        ptrs,
        None,
      ),
      f"cuLaunchKernel({self.entry_name})",
    )

  def close(self) -> None:
    if self.module:
      _LIBCUDA.cuModuleUnload(self.module)
      self.module = ctypes.c_void_p()


def ref_rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
  xf = x.float()
  inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
  return (xf * inv_rms * w.float()).to(torch.bfloat16)


def check_correctness(y: torch.Tensor, x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> tuple[float, float]:
  ref = ref_rms_norm(x, w, eps)
  diff = (y.float() - ref.float()).abs()
  max_err = diff.max().item()
  rel_mismatch = (diff > 1e-2).float().mean().item()
  return max_err, rel_mismatch


def bench_fn(fn, *, warmup: int = 15, iters: int = 60, bytes_moved: int = 0) -> tuple[float, float]:
  for _ in range(warmup):
    fn()
  torch.cuda.synchronize()
  s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
  s.record()
  for _ in range(iters):
    fn()
  e.record()
  torch.cuda.synchronize()
  ms = s.elapsed_time(e) / iters
  gbps = (bytes_moved / (ms * 1e6)) if bytes_moved > 0 else 0.0
  return ms, gbps


@triton.jit
def _triton_rms_norm_kernel(x_ptr, w_ptr, y_ptr, stride, N: tl.constexpr, eps, BLOCK_N: tl.constexpr):
  row = tl.program_id(0)
  cols = tl.arange(0, BLOCK_N)
  mask = cols < N
  x = tl.load(x_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
  w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
  mean_sq = tl.sum(x * x, axis=0) / N
  inv_rms = tl.rsqrt(mean_sq + eps)
  y = (x * inv_rms * w).to(tl.bfloat16)
  tl.store(y_ptr + row * stride + cols, y, mask=mask)


def triton_rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6, num_warps: int = 8) -> torch.Tensor:
  M, N = x.shape
  y = torch.empty_like(x)
  BLOCK_N = triton.next_power_of_2(N)
  _triton_rms_norm_kernel[(M,)](x, w, y, x.stride(0), N, eps, BLOCK_N=BLOCK_N, num_warps=num_warps)
  return y


def run_baselines() -> None:
  eps = 1e-6
  print(f"{'Shape':<14} {'Method':<22} {'Time (ms)':>10} {'BW (GB/s)':>10} {'% Peak':>8} {'MaxErr':>8}")
  print("-" * 78)
  for label, M, N in SHAPES:
    torch.manual_seed(0)
    x = torch.randn((M, N), dtype=torch.bfloat16, device="cuda")
    w = torch.randn((N,), dtype=torch.bfloat16, device="cuda")
    y_out = torch.empty_like(x)
    bytes_moved = 4 * M * N

    # 1. Empirical copy_ floor for this exact shape
    ms_cp, bw_cp = bench_fn(lambda y=y_out, a=x: y.copy_(a), bytes_moved=bytes_moved)
    print(f"{label:<14} {'torch.copy_ (ceil)':<22} {ms_cp:10.4f} {bw_cp:10.1f} {100*bw_cp/896.1:7.1f}% {'-':>8}")

    # 2. PyTorch F.rms_norm
    y_pt = F.rms_norm(x, (N,), w, eps)
    err_pt, _ = check_correctness(y_pt, x, w, eps)
    ms_pt, bw_pt = bench_fn(lambda a=x, n=N, b=w: F.rms_norm(a, (n,), b, eps), bytes_moved=bytes_moved)
    print(f"{label:<14} {'F.rms_norm (ATen)':<22} {ms_pt:10.4f} {bw_pt:10.1f} {100*bw_pt/896.1:7.1f}% {err_pt:8.4f}")

    # 3. torch.compile(F.rms_norm)
    compiled = torch.compile(lambda a, b, n=N: F.rms_norm(a, (n,), b, eps))
    y_tc = compiled(x, w)
    err_tc, _ = check_correctness(y_tc, x, w, eps)
    ms_tc, bw_tc = bench_fn(lambda fn=compiled, a=x, b=w: fn(a, b), bytes_moved=bytes_moved)
    print(f"{label:<14} {'torch.compile':<22} {ms_tc:10.4f} {bw_tc:10.1f} {100*bw_tc/896.1:7.1f}% {err_tc:8.4f}")

    # 4. Triton (best of num_warps=4,8,16)
    best_tr = (1e9, 0.0, 0, 0.0)
    for nw in (4, 8, 16):
      y_tr = triton_rms_norm(x, w, eps, num_warps=nw)
      err_tr, _ = check_correctness(y_tr, x, w, eps)
      ms_tr, bw_tr = bench_fn(lambda a=x, b=w, nw=nw: triton_rms_norm(a, b, eps, num_warps=nw), bytes_moved=bytes_moved)
      if ms_tr < best_tr[0]:
        best_tr = (ms_tr, bw_tr, nw, err_tr)
    print(
      f"{label:<14} {f'triton (nw={best_tr[2]})':<22} {best_tr[0]:10.4f} {best_tr[1]:10.1f} "
      f"{100*best_tr[1]/896.1:7.1f}% {best_tr[3]:8.4f}"
    )
    print()


if __name__ == "__main__":
  if len(sys.argv) == 1 or sys.argv[1] == "baselines":
    run_baselines()
