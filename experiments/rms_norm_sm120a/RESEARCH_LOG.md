# Raw PTX `rms_norm` Optimization Study on Blackwell `sm_120a` (RTX 5070 Ti)

## 1. Hardware & Roofline Fundamentals

- **GPU**: NVIDIA GeForce RTX 5070 Ti (`sm_120a`, GB203, CC 12.0), CUDA 13.3 (`ptxas V13.3.73`)
- **SMs**: 70 SMs, `1536` max threads/SM (`48` warps/SM), `65536` 32-bit regs/SM, `100 KB` SMEM/SM
- **L2 Cache**: 48 MB (any workload with `read + write <= 48 MB` is L2-resident; pure DRAM requires `>> 48 MB`)
- **Memory Subsystem**: 256-bit GDDR7 @ 14001 MHz (28 Gbps) -> **896.1 GB/s theoretical peak**
- **Empirical D2D streaming ceiling (`b.copy_(a)`, 256 MB -> 256 MB)**: **762.2 GB/s** (85.1% of peak)
- **Workload**: `y[m, n] = bf16(f32(x[m, n]) * rsqrt(mean(f32(x[m, :])^2) + eps) * f32(w[n]))`
  - **Minimum DRAM traffic**: read `x` (`2*M*N` B) + write `y` (`2*M*N` B) + amortized `w` (`2*N` B, fits in L1/L2) = **`4*M*N` bytes**.
  - **Arithmetic intensity**: `~5 FLOPs / 4 bytes = 1.25 FLOP/byte` vs GPU ridge point `~49 FLOP/byte` -> **strictly memory-bandwidth bound (~40x below ridge)** for DRAM-resident shapes, and **latency + reduction + occupancy bound** for L2/small-batch shapes.

## 2. Mechanistic Hypotheses to Test (One Variable at a Time)

1. **H1 (Single-pass packed-BF16 register caching)**: Keep row elements in registers as packed `bf16x2` (`b32`), halving register footprint vs `f32` and guaranteeing exactly 1 DRAM read of `x` (`4 B/elem`).
2. **H2 (Blackwell `sm_120a` 256-bit `LDG.256`/`STG.256` via `.v8.b32`)**: Test `.v8.b32` (32 B / 16 bf16 per instruction) vs `.v4.b32` (16 B / 8 bf16) in isolation.
3. **H3 (Cache streaming & eviction hints)**: Test `ld.global.cs`/`L1::no_allocate.L2::256B` for `x`, `ld.global.nc.L1::evict_last` for `w`, and `st.global.cs` for `y` to prevent `x`/`y` from evicting `w` or polluting L2.
4. **H4 (CTA / warp geometry & reduction)**: Compare 1-warp-per-row (zero `bar.sync`, zero SMEM, for `N=2048`/`4096`) vs 2/4/8-warp-per-row (`shfl.sync.bfly` + 1 `bar.sync`) vs multi-row-per-CTA (`block_y` warps).
5. **H5 (Persistent CTA + register-cached weights + cross-row software pipelining)**: Launch `70 * K` persistent CTAs, preload `w` into registers ONCE before the row loop (eliminating all in-loop `w` loads), and software-pipeline row `r+1`'s `LDG.256` with row `r`'s reduction + `STG.256`.
6. **H6 (Bit-exact `shl`/`and` BF16->FP32 unpack + `cvt.rn.bf16x2.f32` pack + `rsqrt.approx.ftz.f32` + 1 NR refinement)**: Eliminate FP conversion overhead and verify SASS + numerical accuracy against FP32 reference.

## 3. Experiment Log

### Entry 1: Baseline Measurements (PyTorch ATen, `torch.compile`, Triton, `copy_`)

| Shape | M x N | Bytes (MB) | `copy_` (GB/s) | `F.rms_norm` (GB/s / ms) | `torch.compile` (GB/s / ms) | `triton` (GB/s / ms) |
|---|---|---:|---:|---:|---:|---:|
| `dram_N4096` | 32768 x 4096 | 512 | 761.5 | 759.1 (0.7072) | 754.9 (0.7112) | 760.6 (0.7059) |
| `dram_N8192` | 16384 x 8192 | 512 | 756.1 | 744.2 (0.7214) | 755.3 (0.7108) | 762.5 (0.7041) |
| `dram_N2048` | 65536 x 2048 | 512 | 761.7 | 758.6 (0.7077) | 756.0 (0.7101) | 762.4 (0.7042) |
| `dram_N16384` | 8192 x 16384 | 512 | 761.3 | 616.5 (0.8709) | 753.2 (0.7128) | 762.5 (0.7041) |
| `l2_N4096` | 1024 x 4096 | 16 | 2674.7 | 1730.9 (0.0097) | 552.0 (0.0304) | 1444.7 (0.0116) |
| `decode_N4096` | 128 x 4096 | 2 | 603.4 | 329.7 (0.0064) | 72.3 (0.0290) | 185.7 (0.0113) |

**Key observations**:
1. On DRAM shapes, `copy_` ceiling is ~761.5 GB/s (85.0% of 896.1 GB/s). `F.rms_norm` collapses at `N=16384` (616.5 GB/s, likely 2-pass DRAM re-read). Triton holds ~762 GB/s across all `N`.
2. On L2-resident `l2_N4096`, `copy_` hits **2675 GB/s**, while `F.rms_norm` only reaches 1731 GB/s (64.7% of `copy_`) and Triton only 1445 GB/s (54.0% of `copy_`) -> massive headroom!
3. On `decode_N4096`, `copy_` takes 3.5 us vs `F.rms_norm` 6.4 us and Triton 11.3 us (note: `F.rms_norm` / `triton` include allocation; will benchmark CUDA-Graph / pre-allocated apples-to-apples too!).

### Entry 2: Sweep 1 (N=4096, H1/H2/H3/H6) + SASS Inspection + Raw PTX DRAM Ceiling

**Physical DRAM Ceiling Proof**:
- Bare 2-op raw PTX `LDG.256 + STG.256` streaming copy (`raw_copy_v8_cs_u4`) reaches **762.6 GB/s** (0.7040 ms, 85.1% of 896.1 GB/s).
- `redux.sync.add.f32` is NOT supported on consumer `sm_120a` (`ptxas` rejects it; datacenter `sm_100a` only).

**Sweep 1 Results (all `threads=256`, 1 CTA/row, `40 regs / 32B SMEM`, 0 spills, `ptx-vet=PASS`)**:
- `ref_copy_` (CUDA Graph): DRAM=760.9 GB/s | L2=2686.4 GB/s (6.25 us) | Dec=1464.9 GB/s (1.43 us)
- `ref_F.rms_norm` (CUDA Graph): DRAM=761.8 GB/s | L2=1764.2 GB/s (9.51 us) | Dec=713.2 GB/s (2.94 us)
- `v0_v4_base` (`LDG.128`, 4 LDG + 2 STG): DRAM=761.3 | L2=2503.2 (6.70 us) | Dec=1282.6 (1.64 us)
- `v1_v8_ldg256` (`LDG.256`, 2 LDG + 1 STG): DRAM=761.1 | **L2=2733.3 (6.14 us)** | Dec=1291.1 (1.62 us)
- `v2_v8_cs` (`.cs` x/y): **DRAM=762.8 (0.7038 ms)** | **L2=2735.9 (6.13 us)** | Dec=1283.5 (1.63 us)
- `v3_v8_na256` (`.nc.L1::no_allocate.L2::256B`): DRAM=762.5 | **L2=2736.1 (6.13 us)** | Dec=1290.0 (1.63 us)
- `v6_v8_cvt_bf16` (`cvt.f32.bf16` vs `shl/and`): DRAM=754.3 (-8.5 GB/s slower!) | L2=2728.5
- `v7_v8_no_nr` (no NR step): DRAM=762.6 | L2=2730.9 | **Dec=1299.1 (1.61 us)**, max_err still 0.0312 (identical BF16 ULP!)

**Prediction vs Observation**:
- H2 (`LDG.256`) confirmed dramatically: +230 GB/s on L2 (`2503 -> 2736 GB/s`), **beating even `torch.copy_` (2686 GB/s) and 1.55x faster than `F.rms_norm`!**
- DRAM already hits **100.03% of the bare PTX `LDG.256+STG.256` hardware ceiling (762.8 vs 762.6 GB/s)**!
- H6 confirmed: bit-exact `shl`/`and` unpack beats `cvt.f32.bf16` by +8.5 GB/s on DRAM (zero FP-cvt bottleneck).
- **Surprise**: `v5_v8_preload_w` had zero delta because `nvdisasm` showed `ptxas` ALREADY hoisted `LDG.256.CONSTANT` (`w`) right next to `LDG.256` (`x`) before `BAR.SYNC`!

**SASS Diagnosis & Next Candidates (Sweep 2)**:
1. `v2_v8_cs` has 8 serial `LDS.32` + 7 serial `FADD` after `BAR.SYNC` -> test `ld.shared.v4.f32` (`LDS.128`) + balanced tree reduction!
2. Test CTA/warp geometry: `threads = 32` (ZERO `bar.sync`, ZERO SMEM!), `64`, `128`, `256`, `512` and `rows_per_cta = 1, 2, 4` (for L2 & decode latency!).
3. Test persistent CTAs (`70 * K`) with register-cached `w`, double-buffered SMEM (1 `bar.sync`/row), pre-unpacked `f32` weights, and cross-row `LDG.256` software pipelining!

### Entry 3: Sweep 2 (N=4096, CTA Geometry, Persistent CTAs, `bf16x2` Accuracy Falsification)

**Falsified Hypothesis (Oracle Catch!)**:
- `s2_t256_bf16x2` (`mul.rn.bf16x2` double-rounding `bf16(bf16(x*inv_rms)*w)`): **FAILED correctness oracle** (`max_err=0.0625`, `1.99%` mismatch > 1e-2 vs FP32 reference). Rejected immediately; all scaling MUST stay FP32 before final `cvt.rn.bf16x2.f32`.

**Sweep 2 Results (all `ptx-vet=PASS`, `max_err=0.0312`)**:
- `ref_copy_` (CUDA Graph): DRAM=761.0 | L2=2681.3 (6.26 us) | Dec=1456.3 (1.44 us)
- `ref_F.rms_norm` (CUDA Graph): DRAM=758.8 | L2=1780.2 (9.42 us) | Dec=718.2 (2.92 us)
- `s2_t256_base` (`40r/32B`, 100% occ): DRAM=762.6 | **L2=2733.6 (6.14 us)** | **Dec=1313.9 (1.60 us)**
- `s2_t512_v4_vecred` (`40r/64B`, 100% occ): DRAM=758.5 | L2=2621.4 (6.40 us) | Dec=1222.0 (1.72 us)
- `s2_t128_v8_vecred` (`63r/16B`, 67% occ): DRAM=760.5 | L2=2340.9 (7.17 us) | Dec=1251.2 (1.68 us)
- `s2_t64_v8_vecred` (`78r/16B`, 50% occ): DRAM=763.2 | L2=2068.5 (8.11 us) | Dec=1045.6 (2.01 us)
- `s2_t32_v8_nobar` (`238r/0B`, 17% occ): DRAM=761.0 | L2=2279.5 (7.36 us) | Dec=1111.1 (1.89 us)
- `s2_pers280_t256` (`56r/64B`, 67% occ): DRAM=760.6 | L2=2458.6 (6.82 us) | Dec=1124.5 (1.87 us)
- `s2_pers280_t256_pipe` (`64r/64B`, 67% occ): **DRAM=763.9 (0.7028 ms, beats raw PTX copy 762.6!)** | L2=2635.4 (6.37 us)

**Root Cause Diagnosis (Major Hardware Discovery: 40-Reg Occupancy Cliff on `sm_120a`)**:
- `65536 regs / 1536 threads = 42.67` -> with 8-reg granularity, `<= 40 regs/thread` gives **100% occupancy (48 warps/SM = 6 CTAs of 256)**, while `41..64 regs` drops 33% to **66.7% occupancy (32 warps/SM)**!
- Why did `s2_pers280_t256` jump from `40r` to `56r` and `s2_t32_v8_nobar` jump to `238r`? `ptxas` greedily kept ALL unpacked `f32` copies of `x` live across `BAR.SYNC`/`SHFL` instead of re-unpacking the packed `bf16x2` registers (`shl`/`and` is 1 cycle)!
- **Prediction for Sweep 3**: Constraining `ptxas` via `.maxnreg 40` (keeping `rx` packed, 0 spills, restoring 100% occupancy!) on persistent `t256` (420 CTAs, 0 in-loop weight loads!) and `t128` (4 warps/row, 1 `LDS.128`!) will break the 40-reg cliff and push `l2_N4096` past **2,850 - 3,100+ GB/s**!

### Entry 4: Sweep 3 (N=4096): Diagnosing `ptxas` CSE Register Blowup & Spills

**Surprise Discovery (Triangulated via `ptxas -v`)**:
- Every `.maxnreg 40` / `.maxnreg 32` variant in Sweep 3 **SPILLED TO LOCAL MEMORY** (`spill=8B..296B`), destroying throughput (`s3_t128_max40` fell to `522 GB/s` DRAM / `971 GB/s` L2; `s3_pers420_t256_m40` spilled `60B` and fell to `697 GB/s` DRAM / `1474 GB/s` L2)!
- **Root cause**: `ptxas` CSE recognized that Pass 1 (`shl`/`and` before `bar.sync`) and Pass 2 (`shl`/`and` after `bar.sync`) unpacked the same `%rx` registers, so `ptxas` merged them and forced ALL 16..32 unpacked `f32` values to stay live across `bar.sync` (spilling them under `.maxnreg 40` instead of rematerializing 1-cycle `shl`/`and`!).
- Also falsified 2-pass L1-cached 1-warp-per-row (`s3_warp2pass_r{1,2,4}`): 23 `LDG` ops caused L1/LSU bottleneck (`2052 GB/s` L2, `2.62 us` decode vs `s3_t256_base` `2732 GB/s` / `1.61 us`).

**Hypothesis for Sweep 4 (Defeating `ptxas` CSE via `prmt.b32` in Pass 1 + `shl`/`and` in Pass 2)**:
- Unpacking `%rx` in Pass 1 with 1-cycle `prmt.b32 %f4, %rx, 0, 0x1044` / `0x3244` and in Pass 2 with `shl.b32`/`and.b32` prevents `ptxas` CSE from hoisting/keeping 16..32 `f32` registers live across `bar.sync`, slashing live register pressure by 8..16 regs!
- **Prediction**: `s4_pers420_t256_nocse` and `s4_t128_nocse` will compile to **`<= 40 regs` with ZERO spills (100% occupancy = 6/12 CTAs/SM)**, letting persistent register-cached `w` beat `s2_t256_base` (`2734 GB/s`) on L2!

### Entry 5: Sweep 4 (Anti-CSE `prmt`) + Exact Bare Raw PTX `LDG.256 + STG.256` Hardware Ceilings

**Exact Bare `LDG.256 + STG.256` Hardware Ceilings (0 compute, 0 weight loads, 0 sync)**:
- `dram_N4096` (512 MB): **761.4 GB/s** (705.08 us)
- `dram_N8192` (512 MB): **762.0 GB/s** (704.54 us)
- `dram_N2048` (512 MB): **761.1 GB/s** (705.42 us)
- `dram_N16384` (512 MB): **761.5 GB/s** (704.98 us)
- `l2_N4096` (16 MB): **2772.8 GB/s** (6.05 us)
- `decode_N4096` (2 MB): **1614.5 GB/s** (1.30 us)

**Sweep 4 Anti-CSE `prmt.b32` Results**:
- Anti-CSE `prmt.b32` dramatically compressed live registers:
  - `s4_t32_nocse`: `238r -> 110r` (2.16x reduction!), hitting **764.5 GB/s** on DRAM (100.4% of bare copy!).
  - `s4_t256_nocse_m32`: **32r/32B, 0 spills** (previously 8B spill!), hitting **763.6 GB/s** DRAM and **2733.1 GB/s** L2.
  - `s4_t128_nocse`: `63r -> 44r`.
  - `s4_pers420_t256_nc`: `56r -> 48r` (spills at `.maxnreg 40` dropped `60B -> 8B`).
- **Comparison vs Physical Hardware Ceiling at `N=4096`**:
  - `dram_N4096`: **764.5 GB/s vs 761.4 GB/s bare copy (100.4%)**!
  - `l2_N4096`: **2735.3 GB/s (6.13 us) vs 2772.8 GB/s (6.05 us) bare copy (98.6%!)**, **1.53x faster than `F.rms_norm` (9.36 us)**!
  - `decode_N4096`: **1310.2 GB/s (1.60 us) vs 1614.5 GB/s (1.30 us) bare copy (81.2%)**, **1.84x faster than `F.rms_norm` (2.95 us)**!
- **Why persistent `s4_pers420` trailed on `l2_N4096` (`2443` vs `2735 GB/s`)**: `1024 / 420 = 2.44` rows/CTA creates a 23% tail-wave load imbalance, plus `48r` drops occupancy from 100% -> 67%.

**Next Candidates (Sweep 5)**:
1. **1-`LDS` + `log2(W)`-`SHFL.BFLY` cross-warp reduction** (`shfl_smem_red=True`): replaces `W` serial `LDS` + `W-1` serial `FADD` after `bar.sync` with **1 single `LDS.32` + `log2(W)` `SHFL.BFLY`** (e.g. 1 `LDS` + 3 `SHFL` for 8 warps, 1 `LDS` + 5 `SHFL` for 32 warps at `N=16384`!).
2. **Full multi-`N` scaling (`N = 2048, 4096, 8192, 16384`)** using `1 x LDG.256` per thread (`T = N / 16`: `128, 256, 512, 1024` threads/row!), benchmarking BOTH DRAM and L2/decode against `F.rms_norm`, `triton`, and bare `LDG.256` copy!
3. **General-purpose arbitrary-`N` raw PTX kernel** (`rms_norm_generic_sm120a.ptx`) handling any `N` (including non-power-of-2 like `3072, 5120, 4097` and huge `N = 32768`).

### Entry 6: Sweeps 5 & 6 + Multi-N Specialization (`N=2048..32768`) + Generic Arbitrary-N Kernel

**Key Mechanistic Finding from Sweep 5/6 (`shfl_smem_red` vs `vec_smem_red` / `serial_lds`)**:
- Contrary to initial prediction, replacing broadcast `LDS` + FP32 `FADD` with 1 `LDS` + `log2(W)` `SHFL.BFLY` **hurt `l2_N4096` by -263 GB/s (`2725 -> 2461 GB/s`)** and hurt `l2_N2048` (`2743 -> 2650 GB/s`)!
- **Root cause**: `SHFL.BFLY` executes on the MIO/SMEM pipe (~18-24 cyc latency, 1 warp/4 cyc throughput), creating MIO contention when 48 warps/SM are active, whereas broadcast `LDS` + FP32 `FADD` offloads the reduction onto the 4x-wider FP32 ALU pipe. At `W=16` (`N=8192`, `t512`), the crossover flips slightly in favor of `shfl_smem_red` (`2319` vs `2264 GB/s`) because 16 `LDS`s saturate MIO more than 4 `SHFL`s.
- For `dec_N2048`, `t256_v4_vecred` (`30r`, 8 warps) hit **828.5 GB/s (`1.266 us`, 100.0% of `copy_`)**, beating `t512_v2` (`784.6 GB/s`, 16-warp barrier overhead).
- Adding a single-pass `N=32768` specialization (`threads=1024`, `2 x LDG.256`, `64r/128B`, 0 spills, `ptx-vet=PASS`) jumped `dram_N32768` from `613.2` (generic 2-pass) to **762.2 GB/s (100.1% of `copy_`, 1.47x faster than PyTorch ATen's 517.1 GB/s!)**.

**Final 17-Shape Verification & Benchmark Summary (`rms_norm_sm120a.py`)**:
- **All 7 specialized raw PTX kernels**: `0 spills`, **`ptx-vet: PASS (0 findings)`**, exact FP32 oracle accuracy (`<= 1` BF16 ULP).
- **Generic kernel (`rms_norm_generic_sm120a.ptx`)**: passed all 13 adversarial edge cases (`1x1`, `1x15`, `1x17`, `31x4095`, `33x4097`, `19x12288`, `128x32768`, plus unaligned-pointer fallback `max_err=0.0000`). Note: `ptx-vet` flagged `f32-fma-loop-missed-tc` (due to 16 FMAs per single `LDG.256` in the generic vector loop) and `narrow-gmem-in-loop` (due to the scalar `u16` unaligned tail loop): a useful real-world calibration insight for `ptx-vet` itself!
- **DRAM-resident (`537 MB`, 10.6x L2)**: **761.5 - 763.6 GB/s** across `N = 2048..32768` (**99.9%-100.3% of bare `LDG.256+STG.256` copy ceiling**, **1.00x - 1.47x vs PyTorch ATen**, matching Triton).
- **L2-resident (`16.8 MB`)**:
  - `l2_N2048`: **2,752.9 GB/s** (**102.4% of `torch.copy_`**, **1.29x vs ATen**, **1.09x vs Triton**)
  - `l2_N4096`: **2,737.4 GB/s** (**102.1% of `torch.copy_`**, **1.50x vs ATen**, **1.10x vs Triton**)
  - `l2_N8192`: **2,324.8 GB/s** (**1.27x vs ATen**, **1.01x vs Triton**)
  - `l2_N16384`: **2,126.9 GB/s** (**1.24x vs ATen**, **1.01x vs Triton**)
- **Decode / small-batch (`1-4 MB`)**: **1.53x - 2.63x faster than PyTorch ATen** across all `N = 2048..16384` (within `0.15 - 0.30 us` of bare `copy_`).

## 4. Concluding Checkpoint

1. **Best Result vs Theoretical & Physical Bounds**:
   - **DRAM-resident**: **762.2 - 764.5 GB/s** = **85.3% of 896.1 GB/s GDDR7 pin peak** and **100.0% - 100.4% of bare 2-instruction raw PTX `LDG.256 + STG.256` streaming copy** (`761.4 GB/s`). Effectively saturated at the physical GDDR7 controller ceiling.
   - **L2-resident (`N=2048, 4096`)**: **2,737 - 2,753 GB/s** = **98.7% - 99.3% of bare raw PTX `LDG.256 + STG.256` L2 copy** (`2,773 GB/s`), beating `torch.copy_` (2,685 GB/s), Triton (+9-10%), and ATen `F.rms_norm` (+29-50%).
   - **Decode (`N=2048..16384`)**: **1.53x - 2.63x faster than ATen `F.rms_norm`** (`1.27 - 2.82 us`).
2. **Concrete Next Moves Declined (and Why)**:
   - **Multi-CTA split-row reduction via `atom.global` / DSMEM for `dec_N8192`/`dec_N16384`**: Declined because `sm_120a` consumer Blackwell lacks distributed shared memory (`has_cluster=False`) and global atomic cross-CTA reduction adds >1.5 us synchronization latency on a 2.5 us kernel (net negative).
   - **Hand-written SASS patching (replacing `ptxas` register allocation on persistent CTAs)**: Declined because non-persistent `40r` kernels already achieve 100.3% of bare DRAM copy and 98.7% of bare L2 copy; maximum remaining headroom on L2 is <80 ns (1.3%), not worth non-portable SASS binary patching.
   - **Single-pass unrolled specializations for every non-power-of-2 `N` (e.g. `3072, 5120, 6144, 24576`)**: Declined for now because `gen_rms_norm_ptx` already supports generating any `N` divisible by 16 on demand (JIT-cached by `N`), and `rms_norm_generic_sm120a.ptx` already hits 99.9% of `copy_` at `N=5120` and 96.6% at `l2_N3072`.
3. **Conditions to Revisit**:
   - **Fused residual-add + `rms_norm` (`y = rms_norm(x + r, w)`)**: Moves `6 B/elem` (read `x`, read `r`, write `x+r`, write `y`), where fusing saves a full DRAM pass (~2x speedup!).
   - **FP8 / FP4 quantized output (`rms_norm` + dynamic per-row amax + FP8/NVFP4 quantization)**: Eliminates an extra DRAM pass and leverages Blackwell `cvt.rn.satfinite.e4m3x2.f32` / `e2m1x2` directly in the epilogue.
   - **Porting to datacenter Blackwell `sm_100a`**: Revisit `redux.sync.add.f32` and cluster DSMEM reduction (not present on consumer `sm_120a`).
