"""Sweep 3 (N=4096): testing the 40-reg occupancy cliff (.maxnreg / .minnctapersm) on persistent CTAs,
threads=128/256, and zero-bar 2-pass L1-cached warp-per-row."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from gen_kernels import gen_rms_norm_ptx
from harness import bench_fn
from run_sweep1 import bench_graph, eval_variant


def gen_warp_2pass_l1_ptx(name: str, N: int = 4096, rows_per_cta: int = 4) -> str:
  """Zero-bar.sync, zero-SMEM, 1-warp-per-row 2-pass L1-cached raw PTX kernel (<=32 regs, 100% occ)."""
  assert N % 512 == 0
  chunks = N // 512  # 32 threads * 16 bf16 (v8.b32) = 512 bf16 = 1024 B per chunk
  row_bytes = N * 2
  total_threads = 32 * rows_per_cta
  import struct

  inv_n_hex = f"0f{struct.unpack('<I', struct.pack('<f', 1.0 / N))[0]:08x}"
  lines = [
    ".version 8.8",
    ".target sm_120a",
    ".address_size 64",
    f".visible .entry {name}(.param .u64 p_x, .param .u64 p_w, .param .u64 p_y, .param .u32 p_M, .param .f32 p_eps)",
    f".reqntid {total_threads}, 1, 1",
    "{",
    "  .reg .pred %p<2>;",
    "  .reg .b64 %rd<10>;",
    "  .reg .b32 %r<10>;",
    "  .reg .b32 %rx<8>;",
    "  .reg .b32 %rw<8>;",
    "  .reg .b32 %ry<8>;",
    "  .reg .b32 %f<12>;",
    "  ld.param.u64 %rd0, [p_x];",
    "  ld.param.u64 %rd1, [p_w];",
    "  ld.param.u64 %rd2, [p_y];",
    "  ld.param.u32 %r0, [p_M];",
    "  ld.param.f32 %f10, [p_eps];",
    "  mov.u32 %r1, %tid.x;",
    "  mov.u32 %r2, %ctaid.x;",
    "  and.b32 %r3, %r1, 31;",
    "  shr.u32 %r4, %r1, 5;",
    f"  mad.lo.u32 %r5, %r2, {rows_per_cta}, %r4;",
    "  setp.ge.u32 %p0, %r5, %r0;",
    "  @%p0 bra L_done;",
    "  mul.wide.u32 %rd3, %r3, 32;",
    f"  mul.wide.u32 %rd4, %r5, {row_bytes};",
    "  add.u64 %rd4, %rd4, %rd3;",
    "  add.u64 %rd5, %rd0, %rd4;",  # x
    "  add.u64 %rd6, %rd1, %rd3;",  # w
    "  add.u64 %rd7, %rd2, %rd4;",  # y
    "  mov.f32 %f0, 0f00000000;",
    "  mov.f32 %f1, 0f00000000;",
    "  mov.f32 %f2, 0f00000000;",
    "  mov.f32 %f3, 0f00000000;",
  ]
  # Pass 1: stream row into L1 (.ca) and accumulate sum of squares
  for c in range(chunks):
    off = c * 1024
    addr = "[%rd5]" if off == 0 else f"[%rd5+{off}]"
    lines.append(f"  ld.global.ca.v8.b32 {{%rx0,%rx1,%rx2,%rx3,%rx4,%rx5,%rx6,%rx7}}, {addr};")
    for k in range(8):
      lines += [
        f"  shl.b32 %f4, %rx{k}, 16;",
        f"  and.b32 %f5, %rx{k}, 0xffff0000;",
        f"  fma.rn.f32 %f{(2 * k) & 3}, %f4, %f4, %f{(2 * k) & 3};",
        f"  fma.rn.f32 %f{(2 * k + 1) & 3}, %f5, %f5, %f{(2 * k + 1) & 3};",
      ]
  lines += [
    "  add.rn.f32 %f0, %f0, %f1;",
    "  add.rn.f32 %f2, %f2, %f3;",
    "  add.rn.f32 %f0, %f0, %f2;",
  ]
  for offset in (16, 8, 4, 2, 1):
    lines.append(f"  shfl.sync.bfly.b32 %f4, %f0, {offset}, 31, 0xffffffff;")
    lines.append("  add.rn.f32 %f0, %f0, %f4;")
  lines += [
    f"  fma.rn.f32 %f0, %f0, {inv_n_hex}, %f10;",
    "  rsqrt.approx.ftz.f32 %f1, %f0;",
  ]
  # Pass 2: re-read hot row from L1 + w from L1, scale & store
  for c in range(chunks):
    off = c * 1024
    xa = "[%rd5]" if off == 0 else f"[%rd5+{off}]"
    wa = "[%rd6]" if off == 0 else f"[%rd6+{off}]"
    ya = "[%rd7]" if off == 0 else f"[%rd7+{off}]"
    lines.append(f"  ld.global.ca.v8.b32 {{%rx0,%rx1,%rx2,%rx3,%rx4,%rx5,%rx6,%rx7}}, {xa};")
    lines.append(f"  ld.global.nc.v8.b32 {{%rw0,%rw1,%rw2,%rw3,%rw4,%rw5,%rw6,%rw7}}, {wa};")
    for k in range(8):
      lines += [
        f"  shl.b32 %f4, %rx{k}, 16;",
        f"  and.b32 %f5, %rx{k}, 0xffff0000;",
        f"  shl.b32 %f6, %rw{k}, 16;",
        f"  and.b32 %f7, %rw{k}, 0xffff0000;",
        "  mul.rn.f32 %f4, %f4, %f1;",
        "  mul.rn.f32 %f5, %f5, %f1;",
        "  mul.rn.f32 %f4, %f4, %f6;",
        "  mul.rn.f32 %f5, %f5, %f7;",
        f"  cvt.rn.bf16x2.f32 %ry{k}, %f5, %f4;",
      ]
    lines.append(f"  st.global.cs.v8.b32 {ya}, {{%ry0,%ry1,%ry2,%ry3,%ry4,%ry5,%ry6,%ry7}};")
  lines += ["L_done:", "  ret;", "}", ""]
  return "\n".join(lines)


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
    # Control from Sweep 2
    ("s3_t256_base", dict(N=N, threads=256, vec_u32=8), None),
    # H9c: .maxnreg 32 on non-persistent t256
    ("s3_t256_max32", dict(N=N, threads=256, vec_u32=8, maxnreg=32), None),
    # H9b: .maxnreg 40 on t128 (restoring 100% occupancy = 12 CTAs/SM!)
    ("s3_t128_max40", dict(N=N, threads=128, vec_u32=8, vec_smem_red=True, maxnreg=40), None),
    ("s3_t128_max32", dict(N=N, threads=128, vec_u32=8, vec_smem_red=True, maxnreg=32), None),
    # H9a: .maxnreg 40 on persistent t256 (restoring 100% occupancy = 6 CTAs/SM = 420 CTAs + 0 in-loop w loads!)
    ("s3_pers420_t256_m40", dict(N=N, threads=256, vec_u32=8, persistent=True, vec_smem_red=True, maxnreg=40), 420),
    ("s3_pers280_t256_m40", dict(N=N, threads=256, vec_u32=8, persistent=True, vec_smem_red=True, maxnreg=40), 280),
    ("s3_pers420_t256_p40", dict(N=N, threads=256, vec_u32=8, persistent=True, vec_smem_red=True, pipe_x=True, maxnreg=40), 420),
    ("s3_pers420_t128_m40", dict(N=N, threads=128, vec_u32=8, persistent=True, vec_smem_red=True, maxnreg=40), 420),
    ("s3_pers840_t128_m40", dict(N=N, threads=128, vec_u32=8, persistent=True, vec_smem_red=True, maxnreg=40), 840),
  ]

  for label, kw, pctas in variants:
    ptx = gen_rms_norm_ptx(name=label, **kw)
    eval_variant(label, ptx, label, kw["threads"], kw.get("rows_per_cta", 1), pctas, tensors, eps)

  # H9d: Zero-bar.sync, zero-SMEM, 2-pass L1-cached 1-warp-per-row!
  for rpc in (1, 2, 4):
    lbl = f"s3_warp2pass_r{rpc}"
    ptx = gen_warp_2pass_l1_ptx(lbl, N=N, rows_per_cta=rpc)
    eval_variant(lbl, ptx, lbl, 32, rpc, None, tensors, eps)


if __name__ == "__main__":
  main()
