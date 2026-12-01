---
name: ptx-vet
description: Fast static PTX verifier, 32-lane SMEM bank-conflict simulator, layout-equivalence checker, and ptxas ground-truth workflow for NVIDIA PTX (hand-written, NVCC/CUDA C++, Triton, CUTLASS, or Mosaic GPU/Pallas) across Turing, Ampere, Ada, Hopper, Blackwell (B200/RTX 50), and Rubin architectures.
---

# ptx-vet Workflow Skill

Use `ptx-vet` as your millisecond inner feedback loop whenever authoring, refactoring, or auditing NVIDIA PTX kernels (hand-written PTX, `nvcc -ptx` / CUDA C++, Triton, CUTLASS, or [Mosaic GPU (Pallas)](https://docs.jax.dev/en/latest/pallas/gpu/index.html)).

Build once from the repository root (`cargo build --release`):
- Binary: `target/release/ptx-vet` (or install via `pip install .`, put on `PATH`, or set `PTX_VET_BIN`)
- Python bridge: `python/ptx_vet/` (`from ptx_vet import ...`)

## 1. The Fast Edit-Verify-Benchmark Loop

Run these checks in order after every PTX edit before spending GPU benchmark time:

1. **Static verification (catches correctness + perf cliffs in milliseconds)**:
   ```bash
   ptx-vet kernel.ptx
   ```
   - Exit `0`: clean (or warnings only).
   - Exit `1`: rejected (fix all `REJECT` findings before benchmarking).
   - Exit `2`: syntax/parse error or bad CLI flag.
   - Vet an entire directory in parallel: `ptx-vet -j 8 kernels/*.ptx`.

2. **Named-register authoring & live-register pressure (`--alloc-regs`, `--reg-report`)**:
   ```bash
   ptx-vet --alloc-regs kernel_named.ptx | ptx-vet --ptxas -
   ptx-vet --reg-report --dyn-smem 98304 kernel.ptx
   ```
   - Avoid hand-numbering `%r0..%r99` pools: author with named virtual registers, scoped `{ .reg ... }` blocks, and `// @helper name out:%rA` ... `// @endhelper` annotations so `scoped-reg-collision` and `loop-ptr-reg-clobber` catch accidental clobbers, then compact pools with `--alloc-regs`.
   - Use `--reg-report` to pinpoint peak live pressure lines, per-prefix counts, top-10 `peak_culprits` (flagging `0-use-in-loop` hoisted registers to rematerialize or defer), live-across-backedge counts, and exact CTA/SM register & dynamic SMEM occupancy cliffs (`threads * regs <= 65,536`).

3. **32-lane SMEM bank-conflict, Tensor Core fragment, and stage-ring simulation (`--warp-report`, `--tc-report`, `--stage-report`)**:
   ```bash
   ptx-vet --warp-report --warp 0 kernel.ptx
   ptx-vet --tc-report --warp 0 kernel.ptx
   ptx-vet --stage-report kernel.ptx
   ptx-vet --ptxas --reg-report --warp-report kernel.ptx  # composable single-pass run
   ```
   - Report flags (`--reg-report`, `--warp-report`, `--tc-report`, `--stage-report`) compose with `--ptxas`, `--deny-warnings`, `--rules`, and with each other in one pass.
   - `--warp-report` inspects every `ld.shared`, `st.shared`, `ldmatrix`, and `stmatrix` in the warp, reporting exact wavefront counts (`1-way` = conflict-free, `8-way` = 8x SMEM stall) and misaligned lanes (use `--warp 4` for warp-specialized consumer warpgroups).
   - `--tc-report` checks `ldmatrix` -> `mma.sync` -> `stmatrix` fragment provenance, `.trans` consistency, and duplicate 8x8 SMEM subtiles (silent wrong-math bugs with no hardware trap).
   - `--stage-report` verifies `cp.async` prologue depth, `wait_group N` steady-state in-flight counts (catching iteration-2 no-op waits), and `bar.sync` / WAR barriers.

4. **Layout-equivalence proof across edits (`--diff-layout`)**:
   ```bash
   ptx-vet --diff-layout edited.ptx --warp 0 orig.ptx
   ```
   - Tracks tagged SMEM byte offsets into every `mma` operand (`A`/`B` across all 32 lanes) and tagged MMA accumulator bytes into every SMEM epilogue store (`st.shared` / `stmatrix`).
   - Run whenever rewriting SMEM swizzles, switching `ld.shared` to `ldmatrix`, or switching `st.shared` to `stmatrix`: exit `0` (`LAYOUT MATCH`) proves 32-lane byte-level equivalence before compiling or running on GPU.

5. **Physical register, spill, and SM occupancy ground truth (`--ptxas`, `--dyn-smem`)**:
   ```bash
   ptx-vet --ptxas --dyn-smem 98304 kernel.ptx
   ```
   - Shells out to `ptxas -v -O3 -arch=<target>` (respects `PTXAS` env var).
   - Prints exact `ptxas: <N>r, <S>B/<L>B spill, <M>B[+<D>B dyn|+dyn] smem, <C> CTA(s)/SM (<O>% occ)` in the kernel header; pass `--dyn-smem <bytes>` or annotate kernels with `// @dyn_smem <bytes>` to fold `.extern .shared` allocations into SMEM occupancy and enforce `smem-optin-overflow`.
   - Rejects with `ptxas-physical-spill` if `spill_stores > 0 || spill_loads > 0` (catches `ptxas` CSE register spills that virtual PTX liveness alone cannot see) and emits `ptxas-assemble-error` on `ptxas` assembly failure while preserving all static findings.
   - Use `--allow ptxas-physical-spill` only when intentionally inspecting stats while debugging a spilling kernel.

6. **Real GPU correctness oracle + microbenchmark**:
   - Validate numerical output against a high-precision reference (e.g. FP32 PyTorch/JAX oracle) across non-tile-multiple shapes (e.g. prime dimensions), edge sizes, and non-uniform inputs.
   - Measure steady-state GPU latency with CUDA events (`L2-cold` and `L2-hot` as appropriate) and compare against hardware ceilings (DRAM bandwidth or Tensor Core TFLOPS).

## 2. Choosing Profiles and Flags

- `--profile default` (default): `core` + `ml` rules for ML / Tensor Core / Mosaic GPU kernels (includes `legacy-mma-on-blackwell-dc` on `sm_100a+`).
- `--profile memory`: memory, pipeline, spill, TMEM/reg-pool, and occupancy checks for bandwidth-bound elementwise/norm/reduction kernels.
- `--profile scientific`: `core` rules only (allows intentional FP64, exact IEEE `div.rn`/`sqrt.rn`, scalar FMA solvers, and `mma.sync` on Blackwell DC while still rejecting spills, bank conflicts, int div/rem, and sync hazards).
- `--profile strict`: adds Hopper+ opt-in architecture enforcement (`legacy-mma-on-hopper-plus`, `missing-tma-on-hopper-plus`, `missing-warp-specialization`).
- `--arch <target>`: override SM target (`turing`, `sm_75`, `a100`, `sm_80`, `ada`, `h100`, `sm_90a`, `b200`, `sm_100a`, `b300`, `sm_103a`, `rtx50`, `sm_120a`, `vr200`, `sm_107a`, `rubin`, `sm_130a`).
- `--dyn-smem <bytes>`: specify runtime dynamic `.extern .shared` allocation per CTA (overrides `// @dyn_smem <bytes>`) for `smem-optin-overflow`, `--ptxas`, and `--reg-report`.
- `--allow <ids>`, `--enable <ids>`, `--only <ids>`: fine-grained rule control.
- `--rules <file.toml>`: load custom declarative IR rules and `[config]` overrides without recompiling Rust.
- `--json`: machine-readable output for all modes (`vet`, `--list-rules`, `--warp-report`, `--tc-report`, `--stage-report`, `--reg-report`, `--diff-layout`, and multi-file sweeps).

## 3. High-Leverage Rule Triage Guide

When `ptx-vet` rejects a kernel, fix the root cause in this priority order:

1. **Correctness & Safety (never suppress)**:
   - `ptx-syntax-invalid` / `ptxas-assemble-error`: `.extern .shared` inside `.entry`/`.func`, immediate operands on packed `.f16x2`/`.bf16x2` instructions, or `ptxas` assembly failures.
   - `reg-def-use-safety`: undeclared or uninitialized register read on some CFG path.
   - `gmem-256b-legality`: 256-bit global `ld`/`st` (`.v8`/`.v4.b64`/`.v2.b128`) on `< sm_100` or PTX `< 8.8`, or provably `< 32B`-aligned pointer.
   - `divergent-sync-hazard`: `bar.sync` / `barrier.sync` / `bar.warp.sync` reachable under lane-divergent branch (`%tid` / `%laneid`).
   - `named-barrier-invalid`: static or dynamic named barrier ID outside `0..=15`, partial-CTA aliasing barrier `0`, or invalid arrival thread count.
   - `tma-store-ordering-hazard` / `tma-tcgen-single-thread-issue`: missing `fence.proxy.async.shared::cta` before TMA SMEM->GMEM store, unguarded single-thread TMA/`tcgen05`/`tcgen06`/`mbarrier.expect_tx`, or TMA `complete_tx::bytes` missing `expect_tx`.
   - `smem-static-oob` / `smem-optin-overflow`: constant SMEM access past `.shared` bounds or static + dynamic SMEM exceeding target SM opt-in limit.
   - `wgmma-sync-hazard` / `tcgen05-sync-hazard`: missing `fence` / `commit_group` / `wait_group` / `mbarrier` / `wait::ld` / `wait::st` sync or in-flight async MMA register live-range hazards.
   - `tmem-and-reg-pool-lifecycle`: TMEM `alloc`/`dealloc` leaks or non-power-of-2 column counts (`32..=512`), or `setmaxnreg` warpgroup/64K CTA register-pool deadlocks.

2. **Physical Spills & Register Cliffs (`local-mem-spill`, `register-pressure-cliff`, `ptxas-physical-spill`)**:
   - Check `--ptxas` first to see exact physical registers vs `.maxnreg` and spill bytes.
   - Common fixes: reduce unroll factor, shrink accumulator tile, rematerialize cheap address offsets instead of hoisting across K-loops (prevents `ptxas` CSE blowup), or relax overly tight `.maxnreg`.

3. **SMEM Bank Conflicts (`smem-bank-conflict-sim`)**:
   - Run `ptx-vet --warp-report kernel.ptx` to find the exact `L<line>` with `2..32-way` conflicts.
   - Apply XOR swizzling (`col_swiz = col ^ (row & mask)`) to both SMEM producer stores (`cp.async` / `st.shared`) and SMEM consumer loads (`ldmatrix` / `ld.shared`), or pad SMEM row stride by 16B.
   - Verify with `--warp-report` (`8-way -> 1-way`) AND `--diff-layout` (when comparing two layouts reading the same logical SMEM tile) before running on GPU.

4. **Async Staging & Pipelining (`manual-gmem-to-smem-staging`, `unpipelined-async-wait`, `unpipelined-tma-loop`, `cp-async-l1-pollution`)**:
   - Replace synchronous `ld.global` + `st.shared` staging with `cp.async.cg.shared.global` (16B, bypasses L1) or TMA `cp.async.bulk.tensor`.
   - Use multi-stage ring buffers (`N >= 2` stages): prefetch `N-1` stages in prologue, then in the K-loop issue `cp.async` for stage `k + N - 1`, `cp.async.commit_group`, `cp.async.wait_group N-2`, `bar.sync 0`, compute stage `k`.

5. **Memory Width & ALU Hygiene (`narrow-gmem-in-loop`, `narrow-smem-store`, `int-divrem-in-loop`, `accidental-fp64`, `ftz-norm-rsqrt`)**:
   - Vectorize global memory loops to 128-bit (`v4.b32`) or 256-bit (`v8.b32` on `sm_100+`/`sm_120a`); keep any scalar remainder in a small dedicated tail loop.
   - Hoist integer division/modulo out of inner loops or replace with shifts/magic-number multiplies.
   - Use `mul.wide.u32` / `mad.wide.u32` instead of `cvt.u64` chains where possible, keep float math in FP32/BF16/FP16 rather than FP64, and drop `.ftz` on norm `rsqrt.approx.f32` (or clamp with a compile-time positive normal floor) when using runtime `eps`.

## 4. Python Integration

Install the thin Python bridge from the repo root (`pip install -e .`):

```python
from ptx_vet import vet_ptx, warp_report, diff_layout, vet_mgpu_kernel

rep = vet_ptx(ptx_src, arch="sm_120a", ptxas=True, dyn_smem=98304, raise_on_reject=False)
ptxas_stats = rep["kernels"][0]["ptxas"]  # registers, spill_stores, spill_loads, smem_bytes, dyn_smem_bytes, occupancy_pct
sim = warp_report(ptx_src, warp=0)
diff = diff_layout(orig_ptx, edited_ptx, warp=0)
assert diff["matched"], diff["mismatches"]
```
