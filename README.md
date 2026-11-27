# ptx-vet

Fast, zero-dependency, opinionated PTX performance and correctness verifier for raw PTX and Mosaic GPU (Pallas) kernels across NVIDIA Ampere (A100) through Blackwell (B200/RTX 50) and Rubin generations.

`ptx-vet` parses PTX into a lightweight typed IR, builds basic blocks, dominators, natural back-edge loops (with exact nesting depth), scoped register indices, CFG live-register pressure, and a 32-lane warp SMEM simulator. It catches silent performance cliffs, data/sync hazards, bank conflicts, and layout regressions in milliseconds.

## Build and Dropbox Hygiene

`.cargo/config.toml` redirects all Cargo build artifacts to `/home/rdyro/.cache/cargo-target/ptx-vet` so gigabytes of `target/` files never sync into Dropbox.

```bash
cargo build --release
cargo test
cargo clippy --all-targets -- -D warnings
```

## CLI Usage

```bash
# Default ML/Mosaic GPU profile (core + ml rules; exits 1 on rejection, 0 on pass)
ptx-vet kernel.ptx

# Parallel multi-file verification (uses std::thread::scope across all CPU cores)
ptx-vet -j 8 kernels/*.ptx
ptx-vet --json kernels/*.ptx

# Include opt-in ptxas -v ground-truth pass (physical regs, real spill bytes, SMEM, SM occupancy %)
ptx-vet --ptxas kernel.ptx

# Override target architecture (aliases like h100/b200/rtx50/rubin imply the 'a' suffix)
ptx-vet --arch=sm_120a --profile=strict kernel.ptx

# Scientific computing profile (allows intentional FP64, IEEE div/sqrt, and scalar FMA solvers)
ptx-vet --profile scientific solver.ptx

# 32-lane SMEM bank-conflict and alignment report (use --warp 4 for warp-specialized consumer warps)
ptx-vet --warp-report --warp 0 kernel.ptx

# Verify 32-lane MMA operand and SMEM store layout equivalence across an optimization edit
ptx-vet --diff-layout edited.ptx --warp 0 orig.ptx

# Opt into individual strict rules or load zero-recompile declarative rules (CLI flags override [config])
ptx-vet --enable legacy-mma-on-hopper-plus --rules rules/example.toml kernel.ptx

# Machine-readable JSON output or full rule catalog
ptx-vet --json kernel.ptx
ptx-vet --list-rules
```

## Built-In Rules (25 Static + Opt-In `--ptxas`)

Correctness and warp-layout safety (`core` tier):
- `reg-def-use-safety` (reject): catches undeclared or uninitialized register reads via forward CFG must-definition analysis.
- `divergent-sync-hazard` (reject): catches `bar.sync` / `barrier.sync` / `bar.warp.sync` / `mbarrier` waits reachable from lane-divergent branches (`%tid`/`%laneid`).
- `tma-store-ordering-hazard` (reject): catches `cp.async.bulk.tensor` SMEM-to-GMEM stores without a preceding `fence.proxy.async.shared::cta`.
- `smem-static-oob` (reject): catches statically provable out-of-bounds SMEM accesses against declared `.shared` buffers.
- `smem-bank-conflict-sim` (reject/warn): 32-lane CFG-aware warp simulator flagging misaligned SMEM accesses and >=4-way bank conflicts (auto-probes consumer warp 4 on warp-specialized CTAs).

Memory, pipeline, register, and occupancy (`core` / `ml` / `strict` tiers):
- `local-mem-spill`, `scalar-smem-for-mma`, `narrow-smem-store`, `narrow-gmem-in-loop`, `manual-gmem-to-smem-staging`, `cp-async-l1-pollution`, `unpipelined-async-wait`, `unpipelined-tma-loop`, `hot-loop-layout-relayout`, `accidental-fp64`, `int-div-rem-in-loop`, `unapprox-fp32-div-sqrt`, `f32-fma-loop-missed-tc`, `excessive-bar-sync-in-loop`, `uncoalesced-atomic-in-loop`, `generic-addr-in-loop`, `register-pressure-cliff`, `wgmma-sync-hazard`, `tcgen05-sync-hazard`, `missing-launch-bounds`, `legacy-mma-on-hopper-plus`, `missing-tma-on-hopper-plus`, `missing-warp-specialization`.
- Opt-in `--ptxas` ground truth: `ptxas-physical-spill` (rejects any real `ptxas -v` spill store/load bytes and prints physical registers, SMEM, and SM occupancy %).

## Profiles and Rule Tiers

- `default` (`core` + `ml`): Mosaic GPU and ML kernel default.
- `scientific` (`core` only): keeps all memory, pipeline, spill, correctness, div/rem, barrier, atomic, and live-register checks while allowing intentional FP64, exact IEEE FP32 div/sqrt, and scalar FMA solvers.
- `memory`: memory, pipeline, spill, and occupancy rules only (for bandwidth-bound elementwise/reduction kernels).
- `strict` (`core` + `ml` + `strict`): adds opt-in architecture checks (`legacy-mma-on-hopper-plus`, `missing-tma-on-hopper-plus`, `missing-warp-specialization`).

## Zero-Recompile Declarative Rules (`--rules <file.toml>`)

Define custom IR-level rules or project-wide `[config]` overrides without recompiling Rust (see `rules/example.toml`):

```toml
[config]
profile = "default"
allow = ["missing-launch-bounds"]
enable = ["legacy-mma-on-hopper-plus"]
warn = ["accidental-fp64"]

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
why = "Frequent fp16->fp32 casts inside a Tensor Core loop stall ALU pipes."
fix = "Feed fp16/bf16 directly into wgmma / tcgen05.mma."
```

## Python Bridge

```python
from python.ptx_vet import vet_mgpu_kernel, vet_ptx, warp_report, diff_layout, PtxPerfError

rep = vet_ptx(ptx_str, arch="sm_120a", ptxas=True)
sim = warp_report(ptx_str, warp=0)
diff = diff_layout(orig_ptx, edited_ptx, warp=0)
reports = vet_mgpu_kernel(fn, x, y, profile="strict", rules_files=["rules/example.toml"])
```

## Agent Skill and Experiments

- `SKILL.md`: pairing agent skill documenting the edit -> `ptx-vet` -> `--warp-report` -> `--diff-layout` -> `--ptxas` -> GPU benchmark optimization loop.
- `experiments/rms_norm_sm120a/`: raw PTX 8.8 BF16 RMSNorm study on RTX 5070 Ti (`sm_120a`) reaching 100.7% of `copy_` DRAM bandwidth and 103.0% of `copy_` L2 bandwidth.
- `experiments/mma_gemm_sm120a/`: iterative raw PTX Tensor Core GEMM showcase demonstrating how `ptx-vet` catches real register spills, 8-way SMEM bank conflicts, and unpipelined staging while verifying swizzled `ldmatrix`/`stmatrix` layout equivalence.
