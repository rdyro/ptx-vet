# ptx-vet

Fast, zero-dependency, opinionated PTX performance verifier for Mosaic GPU (Pallas) kernels across NVIDIA Ampere (A100) through Rubin generations.

`ptx-vet` parses PTX into a lightweight typed IR, builds basic blocks, dominators, natural back-edge loops (with exact nesting depth), and CFG live-register pressure, then quickly rejects non-performant GPU kernels with microarchitecture explanations and actionable Mosaic GPU fixes.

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
/home/rdyro/.cache/cargo-target/ptx-vet/release/ptx-vet kernel.ptx

# Override target architecture (aliases like h100/b200/rubin imply the 'a' suffix; raw sm_90/sm_100 disable arch-specific wgmma/tcgen05 checks)
ptx-vet --arch=b200 --profile=strict kernel.ptx

# Scientific computing profile (allows intentional FP64, IEEE div/sqrt, and scalar FMA solvers)
ptx-vet --profile scientific solver.ptx

# Opt into individual strict rules or load zero-recompile declarative rules (CLI flags override [config])
ptx-vet --enable legacy-mma-on-hopper-plus --rules rules/example.toml kernel.ptx

# Machine-readable JSON output or full rule catalog (supports --list-rules --json)
ptx-vet --json kernel.ptx
ptx-vet --list-rules
```

## Profiles and Rule Tiers

- `default` (`core` + `ml`): Mosaic GPU / ML kernel default (rejects spills, scalar SMEM for MMA, manual staging, unpipelined async/TMA loops, int div/rem, FP64, exact IEEE div/sqrt, missed TC).
- `scientific` (`core` only): keeps all memory, pipeline, spill, div/rem, barrier, atomic, and live-register checks while allowing intentional FP64, exact IEEE FP32 div/sqrt, and scalar FMA solvers.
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

## Python Mosaic GPU Integration

```python
from python.ptx_vet import vet_mgpu_kernel, vet_ptx, PtxPerfError

reports = vet_mgpu_kernel(
  fn, x, y,
  profile="strict",
  rules_files=["rules/example.toml"],
)
```
