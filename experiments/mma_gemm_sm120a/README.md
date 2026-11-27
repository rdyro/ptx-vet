# Raw PTX 8.8 FP16 Tensor Core GEMM Showcase (`sm_120a`)

This experiment demonstrates an end-to-end raw PTX optimization loop driven by `ptx-vet` on an NVIDIA GeForce RTX 5070 Ti (`sm_120a`, GB203, 70 SMs, CUDA 13.3).

Problem: `C = A @ B^T` (`4096 x 4096 x 4096`, FP16 inputs, FP32 accumulation, FP16 output), `BM=128, BN=128, BK=64`, 256 threads (`4x2` warps, `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`).
Oracle: `torch.matmul(A.float(), B.float().T).to(torch.float16)` (`max_err = 0.0020` across all 4 versions).
Baseline: cuBLAS `torch.matmul(A, B.T)` = `1.533 ms` (**89.7 TFLOP/s**).

## Reproduce

```bash
/home/rdyro/venv/bin/python experiments/mma_gemm_sm120a/gen_and_bench.py
```

## Optimization Progression Driven by `ptx-vet`

| Version | Latency (`4096^3`) | TFLOP/s | Speedup vs v0 | `ptx-vet --ptxas` regs / spill | `--warp-report` banks | `ptx-vet --ptxas` verdict |
|---|---:|---:|---:|---|---|---|
| `v0_spill_conflict_unpiped` | 9.888 ms | 13.9 | 1.00x | 64r, **756B / 740B spill**, 50% occ | **8-way** | REJECT (`ptxas-physical-spill`, `manual-gmem-to-smem-staging`, `smem-bank-conflict-sim`, warn `excessive-bar-sync`) |
| `v1_no_spill` | 2.606 ms | 52.7 | **3.79x** | 126r, **0B / 0B spill**, 33% occ | **8-way** | REJECT (`manual-gmem-to-smem-staging`, `smem-bank-conflict-sim`, warn `excessive-bar-sync`) |
| `v2_swizzled_1way` | 1.792 ms | 76.7 | **5.52x** | 126r, **0B / 0B spill**, 33% occ | **1-way** | REJECT (`manual-gmem-to-smem-staging`, warn `excessive-bar-sync`) |
| `v3_cp_async_3stage_stmatrix` | 1.597 ms | 86.0 (95.9% cuBLAS) | **6.19x** | 128r, **0B / 0B spill**, 33% occ | **1-way** | **PASS (0 rejections, 0 warnings)** |
| `v4_unrolled_dbuf_l2swiz` | 1.565 ms (`8192^3`: 12.13 ms) | **87.8–90.6** (**98.9–100.6% cuBLAS**) | **6.32x** | 138r, **0B / 0B spill**, 33% occ | **1-way** | **PASS (0 rejections, 0 warnings)** |

## Step-by-Step Evidence

1. **v0 -> v1 (Preventing Register Spills, 13.9 -> 52.7 TFLOP/s, 3.79x)**:
   - Setting `.maxnreg 64` to chase 50% occupancy starves the 64 FP32 accumulators + fragments; `ptx-vet --ptxas` immediately hard-rejects with `REJECT[ptxas-physical-spill]` (`756B spill stores, 740B spill loads`).
   - Removing the over-tight `.maxnreg` cap lets `ptxas` allocate 126 physical registers with `0B/0B` spills, delivering a **3.79x** wall-clock speedup even at lower theoretical occupancy (33% vs 50%).

2. **v1 -> v2 (Eliminating 8-Way SMEM Bank Conflicts, 52.7 -> 76.7 TFLOP/s, 1.46x)**:
   - `ptx-vet --warp-report` pinpoints all 24 in-loop `ldmatrix.sync.aligned.x4.m8n8.shared.b16` instructions hitting **8-way** bank conflicts on 128B-stride unswizzled SMEM rows.
   - Adding a 1-instruction XOR swizzle (`col_chunk ^ (row & 7)`) to both SMEM writes and `ldmatrix` addresses drops `max_loop_bank_ways` from `8-way` to `1-way` (`smem-bank-conflict-sim` disappears) and boosts throughput by **+24.0 TFLOP/s**.

3. **v2 -> v3 (3-Stage `cp.async.cg` Pipeline + `stmatrix` Epilogue, 76.7 -> 86.0 TFLOP/s, 95.9% cuBLAS)**:
   - Replacing synchronous `ld.global.v4` + `st.shared.v4` with a 3-stage ring buffer of L1-bypassing `cp.async.cg.shared.global` (`cp.async.commit_group`, `cp.async.wait_group 1`, 1 `bar.sync 0` per K-step) eliminates both `manual-gmem-to-smem-staging` and `excessive-bar-sync`.
   - Staging the FP16 output tile through swizzled SMEM via `stmatrix.sync.aligned.m8n8.x4.shared.b16` + coalesced `st.global.v4.b32` brings `ptx-vet --ptxas` to **PASS: 0 rejections, 0 warnings** at **86.0 TFLOP/s**.

4. **v3 -> v4 (3-Stage Unroll + Double-Buffered A/B `ldmatrix` + Interleaved `cp.async` + L2 Stripe Swizzle, 86.0 -> 87.8–90.6 TFLOP/s, 99–103% cuBLAS)**:
   - Because 96 KB SMEM already limits the SM to 1 CTA/SM, up to 255 registers/thread are available at zero occupancy loss (`ptxas: 138r, 0B/0B spill`).
   - Double-buffering both A and B fragments hides `ldmatrix` latency completely; 3x stage unrolling eliminates dynamic stage modulo arithmetic; interleaving 2 `cp.async.cg` ops per `ks` step + 8-row L2 stripe swizzling reaches **87.9 TFLOP/s (103.1% cuBLAS)** at `2048^3`, **87.8 TFLOP/s (98.9% cuBLAS)** at `4096^3`, and **90.6 TFLOP/s (100.6% cuBLAS)** at `8192^3` with `PASS: 0 findings`.

5. **32-Lane Layout-Equivalence Proof (`--diff-layout`)**:
   ```bash
   ptx-vet --diff-layout kernels/epilogue_stmatrix.ptx kernels/epilogue_st_shared.ptx
   # LAYOUT MATCH (32 lanes): 2 mma ops and 512 SMEM store bytes identical.
   ```
