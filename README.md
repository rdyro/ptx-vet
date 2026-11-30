# ptx-vet

Lightning-fast NVIDIA PTX correctness & performance spot-check for agentic workflows.

Zero-dependency static verifier for raw [PTX](https://docs.nvidia.com/cuda/parallel-thread-execution/), NVCC PTX, [ThunderKittens](https://github.com/HazyResearch/ThunderKittens), and [Mosaic GPU (Pallas)](https://docs.jax.dev/en/latest/pallas/gpu/index.html) kernels targeting NVIDIA Turing (`sm_75`) through Blackwell (`sm_100a`/`sm_103a`/`sm_120a`) and Rubin (`sm_107a`/`sm_130a`). Builds a typed IR (CFG, dominators, natural loops, scoped register liveness) with 44 static rules, 32-lane warp SMEM simulation, symbolic Tensor Core fragment tracking, `cp.async`/barrier stage tracking, and an opt-in `ptxas -v` pass.

## Interactive Guide

**[Download the Interactive Guide (`ptx-vet-guide.html`)](https://github.com/rdyro/ptx-vet/releases/download/guide/ptx-vet-guide.html)** and click the downloaded file to open it in your local browser (source: [`docs/guide.html`](docs/guide.html)).

A self-contained, single-file interactive handbook auto-attached as a rolling GitHub Release asset by `.github/workflows/guide-release.yml`:

- **Architecture & Profiles**: IR pipeline, CFG/loop/liveness passes, verification profiles, and SM target matrix.
- **Interactive Rule Explorer**: searchable, filterable reference for all 46 built-in rules (44 static + 2 `--ptxas`).
- **32-Lane SMEM Bank Lab**: live bank-conflict and swizzle visualizer across all 32 warp lanes.
- **Live Custom-Rule Workbench**: interactive declarative TOML rule builder and compiled Rust rule walkthrough.
- **End-to-End Case Study**: step-by-step PTX verification walkthrough using `ptx-vet` diagnostics.

You can also open [`docs/guide.html`](docs/guide.html) directly in any local browser (`open docs/guide.html` on macOS or `xdg-open docs/guide.html` on Linux).

## Build

```bash
cargo build --release
cargo test
cargo clippy --all-targets -- -D warnings
```

## CLI Quick Reference

```bash
# Default profile (core + ml; exit 0 pass, 1 reject, 2 error)
ptx-vet kernel.ptx
ptx-vet -j4 --ptxas --dyn-smem 98304 kernels/*.ptx

# Scientific profile (core rules only)
ptx-vet --profile scientific --ptxas solver.ptx

# Diagnostic and authoring modes (report flags compose with --ptxas, --deny-warnings, and each other)
ptx-vet --reg-report --dyn-smem 98304 kernel.ptx     # per-line live-reg heatmap, spill culprits & SMEM/reg cliffs
ptx-vet --ptxas --reg-report --warp-report kernel.ptx # single-pass vet + ptxas + reg & 32-lane warp reports
ptx-vet --alloc-regs kernel.ptx | ptx-vet --ptxas -  # graph-color named/scoped regs into compact pools
ptx-vet --tc-report --warp 0 kernel.ptx              # ldmatrix / mma.sync / stmatrix fragment map
ptx-vet --stage-report kernel.ptx                    # cp.async / barrier stage-liveness timeline
ptx-vet --warp-report --warp 0 kernel.ptx            # 32-lane SMEM bank-conflict & alignment simulation
ptx-vet --diff-layout edited.ptx --warp 0 orig.ptx   # 32-lane MMA input & SMEM store layout equivalence

# Rule filtering, custom TOML rules, and JSON output
ptx-vet --arch sm_120a --profile strict --rules rules/example.toml kernel.ptx
ptx-vet --only smem-bank-conflict-sim,tc-fragment-mismatch --json kernel.ptx
ptx-vet --list-rules
```

## Problem Guides

### Guide 1: Hand-Written PTX Authoring (Gemma 4 Single-Device Prefill & Decode)

Raw PTX 8.8 kernels written for single-device `sm_120a` [Gemma 4](https://github.com/jax-ml/jax-llm-examples) inference (local `D=256` and global `D=512` FlashAttention prefill, INT8/BF16 FlashDecoding, Q4 GEMV, GeGLU/LM-head) with manual virtual register pools, swizzled SMEM, `ldmatrix`/`mma.sync`/`stmatrix` tiles, and 2-stage or 3-stage `cp.async` rings.

**1. Parallel vetting and `ptxas -v` stats**

```bash
ptx-vet -j4 --ptxas kernels/*.ptx
```

Vets files across 4 workers and appends `ptxas -v` stats (`registers`, `spill_stores`/`spill_loads`, static `+dyn` SMEM, `active_ctas_per_sm`, SM occupancy %). Pass `--dyn-smem <bytes>` (or annotate kernels with `// @dyn_smem <bytes>`) to fold dynamic `.extern .shared` allocations into occupancy and enforce `smem-optin-overflow`. Any non-zero physical spill triggers `ptxas-physical-spill`, and any `ptxas` assembly error emits `ptxas-assemble-error` while preserving all static findings.

**2. Register pressure, spill culprits, and CTA/SM boundaries**

```bash
ptx-vet --reg-report --dyn-smem 100672 kernels/gemma4_prefill_d512.ptx
```

Reports peak live 32-bit virtual registers, peak line, live counts by register prefix (e.g., `%o=128, %r=32, %b=16, %s=16, %a=8, %rd=8, %f=4`), top-10 `peak_culprits` (highlighting `0-use-in-loop` hoisted registers to rematerialize or defer), per-loop live-across-backedge counts, and the next lower hardware register boundary for an additional resident CTA/SM.

**3. Authoring with named registers and inline helpers**

Author kernels with symbolic register names or scoped `{ .reg ... }` blocks, then graph-color into reused PTX pools and pipe to `ptxas`:

```bash
ptx-vet --alloc-regs kernel_named.ptx | ptx-vet --ptxas -
```

Wrap inline helpers in `// @helper <name> out:%rA, %rB` ... `// @endhelper` so `scoped-reg-collision` rejects writes to outer live registers omitted from `out:`.

**4. Tensor Core fragments, SMEM banks, and refactor checks**

```bash
ptx-vet --tc-report --warp 0 kernels/gemma4_local_prefill_d256.ptx
ptx-vet --warp-report --warp 0 kernels/gemma4_q4_gemv.ptx
ptx-vet --diff-layout edited.ptx --warp 0 orig.ptx
```

- `--tc-report` and `tc-fragment-mismatch` track `ldmatrix` -> `mma.sync` -> `stmatrix` provenance, `.trans` consistency, duplicate registers, and duplicate 8x8 SMEM subtiles (e.g., missing `(lane >> 3)` / `(lane >> 4)` offsets).
- `--warp-report` prints all `>=2`-way SMEM bank conflicts and alignment checks across CFG paths; `smem-bank-conflict-sim` rejects misaligned multi-byte SMEM ops and flags in-loop bank conflicts (`4-7`-way Warn, `>=8`-way Reject; e.g., 4-way on 64B-stride scale buffers vs 1-way on 80B-stride buffers).
- `--diff-layout` checks byte-provenance equivalence of `mma.sync` operands and SMEM stores across swizzle or scheduling refactors.
- Report/diff flags simulate a single warp (`--warp`, default 0); `tc-fragment-mismatch` and `smem-bank-conflict-sim` auto-probe warps 0/1/4/8 by CTA size.

**5. Software-pipelined `cp.async` and barrier rings**

```bash
ptx-vet --stage-report kernels/gemma4_local_prefill_d256.ptx
```

Prints prologue in-flight depth, per-iteration commit/wait counts, barrier counts, and an event timeline (`CP_ASYNC`, `COMMIT`, `CONSUME`, `WAIT(N)`, `CTA_BAR`). `smem-stage-race` and `unpipelined-async-wait` flag uncommitted `cp.async` batches, `wait_group N` exceeding in-flight depth (including second-iteration steady-state underflow), and missing `bar.sync` before cross-warp reads, while permitting valid 2-stage and 3-stage rings.

**6. Core safety checks**

- `ptx-syntax-invalid`, `reg-def-use-safety`, and `gmem-256b-legality`: pre-`ptxas` syntax errors (`.extern .shared` inside `.entry`/`.func`, immediates on packed `.f16x2`/`.bf16x2` ops), undeclared or out-of-range registers, special-register shadowing (`%pm0..%pm7`), vector arity/width mismatches, uninitialized reads, and Blackwell 256-bit (`.v8`/`.v4.b64`/`.v2.b128`) target/version/32B-alignment legality.
- `smem-static-oob`, `smem-optin-overflow`, and `unguarded-gmem-tail-oob`: constant-offset SMEM overruns, static + dynamic SMEM exceeding the SM opt-in per-block ceiling, and unguarded global accesses along a CTA axis bounds-checked elsewhere.
- `u32-gmem-offset-overflow`: 32-bit `mul.lo`/`mad.lo` + `shl.b32` byte-offset arithmetic widened to 64-bit pointers.
- `divergent-sync-hazard`, `named-barrier-invalid`, `smem-loop-barrier-hazard`, `loop-ptr-reg-clobber`, `tma-tcgen-single-thread-issue`, and `tmem-and-reg-pool-lifecycle`: collectives under lane-divergent predicates/branches, invalid static or dynamic named barrier IDs (`!(0..=15)` or partial-CTA aliasing barrier `0`) or thread counts (`<=0`, non-warp-multiple, or `> CTA`), cross-iteration SMEM WAR races, clobbered loop-live-in pointer registers, unguarded single-thread TMA/`tcgen05`/`tcgen06`/`mbarrier.expect_tx` issue, and TMEM alloc/dealloc leaks or `setmaxnreg` 64K CTA register-pool deadlocks.

---

### Guide 2: Auditing Existing Scientific CUDA Kernels (TurboMPC Walkthrough)

Auditing [TurboMPC](https://github.com/ToyotaResearchInstitute/turbompc) (Toyota Research Institute's CUDA C++ ADMM/PCG optimal-control solver) without rewriting in raw PTX: 22 `__global__` kernels (48 `float`/`double` and constraint-mode instantiations) across `admm_fused.cu`, `admm_cudss.cu`, `block_tridi.cu`, and `pcg_blktridi.cu`.

**1. Lower CUDA C++ translation units to PTX (`nvcc -ptx`)**

```bash
nvcc -ptx -O3 -std=c++17 -arch=sm_120 -I<includes> block_tridi.cu -o block_tridi.ptx
nvcc -ptx -O3 -std=c++17 -arch=sm_120 -I<includes> admm_fused.cu -o admm_fused.ptx
```

- **Separable compilation**: static analysis runs on single-TU PTX (e.g., `pcg_blktridi.cu` calling `extern __device__ blkTridiMatvecRow` in `block_tridi.cu`); `--ptxas` requires whole-program PTX so `ptxas` resolves cross-TU symbols.
- **Optional host headers**: device kernels in files with host-only includes (e.g., `<cudss.h>` in `admm_cudss.cu`) can be lowered to PTX independently.

**2. Run the scientific profile with `ptxas` and warp simulation**

```bash
ptx-vet --profile scientific --ptxas --json admm_fused.ptx
ptx-vet --warp-report --json admm_fused.ptx
```

`--profile scientific` runs `core` rules only, suppressing the five `ml` rules (`accidental-fp64`, `unapprox-fp32-in-loop`, `ftz-norm-rsqrt`, `f32-fma-loop-missed-tc`, `legacy-mma-on-blackwell-dc`).

**3. Audit findings across 48 TurboMPC entries**

Clean:
- `--warp-report`: 0 SMEM bank conflicts and 0 SMEM misalignments.
- Safety rules: 0 divergent syncs, 0 named-barrier errors, 0 static SMEM OOB, 0 loop pointer clobbers, and 0 `.local` array declarations.
- `ptxas -v`: 45 of 48 entries compiled with `0B/0B` physical register spills (`block_tridi` and `pcg_blktridi` entries used `10-40r`).

Flagged:
- `ptxas-physical-spill` (3 entries): `computeGammaAndSaveXOldKernel<float>` (`60B/128B` store/load spills at `40r`, `__launch_bounds__(768)`), `postSolveKernel<float, ConstraintHandling::LogBarrier>` (`4B/12B` at `40r`), and `admmFusedKernel<double, ConstraintHandling::LogBarrier>` (`32B/16B` at `79r`). `register-pressure-cliff` statically flagged `admmFusedKernel` (`768` threads x `87-93` peak live regs exceeding 65,536 regs/SM).
- `int-divrem-in-loop` (138 Reject sites, 32 Warn sites): `div.s32` in `admmFusedKernel` (116 Reject sites, up to `loop_depth=3`), `recomputeSKernel` (22 Reject sites), and `computeGammaAndSaveXOldKernel`/`postSolveKernel`/`computeResidualsKernel`/`computeInfeasibilityMetricsKernel`/`pcgBlkTridiSingleBlock` (32 Warn sites total), from `idx / n` and `idx % n` in loops.
- `serializing-atomics-in-loop` (1 entry): `dotProductKernel<double>` lowered `atomicAddPortable` to an `atom.relaxed.sys.global.cas.b64` CAS loop instead of native `sm_60+` FP64 `atomicAdd`.
- `u32-gmem-offset-overflow` (10 Reject entries / 1,038 Reject sites; 36 Warn entries / 5,678 Warn sites): `admmFusedKernel`, `batchedBlkTridiToCSR*`, and `pcgBlkTridiSingleBlock` compute `bid * total + i` and `(t * n + i) * 3n` in 32-bit `int` before pointer widening, wrapping past 32-bit index/byte offset range.
- `missing-launch-bounds` (36 of 48 entries): omitted on `block_tridi`, `pcg_blktridi`, and 7 of 10 `admm_cudss` kernels.
- Expected scalar-access findings: `narrow-gmem-in-loop`, `narrow-smem-store`, and `manual-gmem-to-smem-staging` fired (mostly as Rejects) on runtime-sized (`n`, `nx`, `m`) elementwise loops; suppress with `--allow` when focusing on spills, div/rem, atomics, and safety.

---

### Guide 3: Profiles, Custom TOML Rules, and CI Integration

**Profiles** (`--profile`):
- `default` (`core` + `ml`): ML, attention, GEMM, and Mosaic GPU kernels.
- `scientific` (`core` only): FP64/FP32 numerical solvers and non-Tensor-Core kernels.
- `memory`: memory, pipeline, spill, and occupancy rules only.
- `strict` (`core` + `ml` + `strict`): adds `sm_90+` architecture rules (does not invoke `ptxas` unless `--ptxas` is also passed).

**Custom rules and overrides** (`--rules <file.toml>`, see `rules/example.toml`):

```toml
[config]
profile = "scientific"
allow = ["narrow-gmem-in-loop"]
warn = ["u32-gmem-offset-overflow"]

[[rule]]
id = "no-f16-cvt-flood-in-loop"
severity = "reject"
mode = "forbid"            # forbid | require
gen = ["hopper", "blackwell-dc", "rubin"]
opcode = "cvt"
mods_all = ["f32", "f16"]
min_loop_depth = 1
min_count = 8
require_tensor_core = true
why = "Frequent fp16->fp32 casts inside a Tensor Core loop."
fix = "Feed fp16/bf16 directly into wgmma or tcgen05.mma."
```

**CI invocation** (`--deny-warnings` exits 1 on warnings; `--check-funcs` inspects non-`.entry` device functions):

```bash
ptx-vet -j4 --ptxas --deny-warnings --check-funcs --json kernels/*.ptx
```

## Lessons Learned Writing PTX by Hand

Recurring failure modes encountered while authoring raw PTX kernels (FlashAttention prefill/decode, Q4/INT8 GEMV, FP16 Tensor Core GEMM, RMSNorm) and auditing NVCC, [TurboMPC](https://github.com/ToyotaResearchInstitute/turbompc), [ThunderKittens](https://github.com/HazyResearch/ThunderKittens), and [Mixture-of-Kittens](https://github.com/cursor/mixture-of-kittens) megakernels, and the workflow habits that prevent them:

- **Never hand-number virtual register pools**: manual `%r0..%r99` indexing is the top source of silent clobbers during refactors (especially overwriting loop-live-in SMEM/GMEM pointers or clobbering outer regs inside inline helpers). Author with descriptive names, scoped `{ .reg ... }` blocks, and `// @helper name out:%rA` annotations, then graph-color via `ptx-vet --alloc-regs kernel.ptx | ptx-vet --ptxas -` so `scoped-reg-collision` and `loop-ptr-reg-clobber` guard every boundary.
- **Check `ptxas` CSE spill traps after every unroll or pipeline edit**: virtual PTX liveness (`--reg-report`) and physical `ptxas` register usage diverge when `ptxas` hoists repeated SMEM/GMEM address expressions across loops and blows past a `128r` or `255r` cliff. Keep per-step address math cheap and local, watch `threads * regs <= 65,536` per SM, and never chase theoretical occupancy with an overly tight `.maxnreg` that triggers spills.
- **Avoid 32-bit stride/byte pointer offsets**: `mul.lo`/`mad.lo` + `shl.b32` widened via `cvt.u64.u32` silently wraps modulo `4 GB` (or `2^31` signed elements) on large batches/sequences. Widen early with `mul.wide.u32` / `mad.wide.u32`, `add.u64`, and `shl.b64`.
- **Beware silent Tensor Core & SMEM layout bugs**: `ldmatrix`/`stmatrix` silently produce wrong math with zero hardware trap when two lanes alias the same 8x8 SMEM subtile (e.g., missing `(lane >> 3)` / `(lane >> 4)`), when `.trans` mismatches `mma.sync`, or when a virtual register named `%pm0..%pm7` shadows a PTX special register. Run `--tc-report`, `--warp-report`, and `--diff-layout edited.ptx orig.ptx` before touching the GPU.
- **Verify `cp.async` ring steady state and WAR barriers**: off-by-one `cp.async.wait_group N` (draining to `0`, or `N >= in_flight` becoming a no-op on iteration 2) and missing `bar.sync` before cross-warp reads or next-iteration stage overwrite are subtle in multi-stage rings; inspect `--stage-report` (`smem-stage-race`, `smem-loop-barrier-hazard`). For OOB tail rows, pass `0` to `cp.async`'s 4th `src-size` operand so hardware zero-fills SMEM without divergent branches.
- **Watch hidden local/generic aperture costs in CUDA/NVCC PTX**: dynamically indexed small local arrays (e.g., `uint32_t addr[2]`) lower to `.local` (`LDL`/`STL`) even at low register pressure (replace with `selp` or unrolling), and generic `ld`/`st` without explicit `.global`/`.shared` often survives into SASS (`LD.E`/`ST.E`). Add `.L1::no_allocate` / `.cs` / `.cg` on streaming wide loads (`v4`/`v8`) and `.approx.ftz.f32` on ML inner-loop transcendentals.
- **Pair static verification with a non-uniform GPU oracle**: `ptx-vet` catches structural, layout, pipeline, and safety bugs in milliseconds, but always validate against an FP32 GPU reference on non-tile-multiple shapes (e.g., prime `M, N, K` or sequence lengths) to catch algorithmic sign, scale, or masking errors.

## Built-In Rules (44 Static + 2 Opt-In `--ptxas`)

Run `ptx-vet --list-rules` for exact severity, tier, and minimum SM per rule.

- **Correctness and layout safety (`core`)**: `ptx-syntax-invalid`, `reg-def-use-safety`, `gmem-256b-legality`, `divergent-sync-hazard`, `tma-store-ordering-hazard`, `smem-static-oob`, `smem-loop-barrier-hazard`, `unguarded-gmem-tail-oob`, `u32-gmem-offset-overflow`, `named-barrier-invalid`, `loop-ptr-reg-clobber`, `scoped-reg-collision`, `tc-fragment-mismatch`, `smem-stage-race`, `smem-bank-conflict-sim`.
- **Memory, pipeline, compute, and occupancy (`core`)**: `local-mem-spill`, `scalar-smem-for-mma`, `narrow-smem-store`, `narrow-gmem-in-loop`, `manual-gmem-to-smem-staging`, `cp-async-l1-pollution`, `streaming-gmem-l1-policy`, `unpipelined-async-wait`, `unpipelined-tma-loop`, `hot-loop-layout-relayout`, `int-divrem-in-loop`, `excessive-bar-sync`, `serializing-atomics-in-loop`, `wgmma-sync-hazard`, `tcgen05-sync-hazard`, `tma-tcgen-single-thread-issue`, `generic-addr-space-in-loop`, `tmem-and-reg-pool-lifecycle`, `smem-optin-overflow`, `register-pressure-cliff`, `missing-launch-bounds`.
- **ML-specific (`ml`, disabled under `--profile scientific`)**: `accidental-fp64`, `f32-fma-loop-missed-tc`, `unapprox-fp32-in-loop`, `ftz-norm-rsqrt`, `legacy-mma-on-blackwell-dc`.
- **Opt-in (`strict`)**: `legacy-mma-on-hopper-plus`, `missing-tma-on-hopper-plus`, `missing-warp-specialization`.
- **Assembler pass (`--ptxas`, any profile)**: `ptxas-physical-spill`, `ptxas-assemble-error`.

## Python Bridge

```python
from python.ptx_vet import vet_mgpu_kernel, vet_ptx, warp_report, diff_layout

rep = vet_ptx(ptx_str, arch="sm_120a", ptxas=True, dyn_smem=98304)
sim = warp_report(ptx_str, warp=0)
diff = diff_layout(orig_ptx, edited_ptx, warp=0)
reports = vet_mgpu_kernel(fn, x, y, profile="strict", dyn_smem=98304, rules_files=["rules/example.toml"])
```

## Companion Files

- [`docs/guide.html`](docs/guide.html) ([direct download](https://github.com/rdyro/ptx-vet/releases/download/guide/ptx-vet-guide.html)): self-contained interactive handbook (rule explorer, 32-lane SMEM bank lab, live TOML workbench, and case study).
- `SKILL.md`: agent workflow reference for PTX editing and verification loops.
- `rules/example.toml`: starter declarative rule and `[config]` override template.
- `experiments/rms_norm_sm120a/` and `experiments/mma_gemm_sm120a/`: raw PTX 8.8 `sm_120a` example kernels.

## License

Licensed under the Apache License, Version 2.0. See `LICENSE` for details.
