# ptx-vet

Fast, zero-dependency, opinionated PTX performance verifier for Mosaic GPU (Pallas) kernels.

`ptx-vet` parses PTX into a lightweight typed IR, builds basic blocks and dominators, detects natural back-edge loops (with exact nesting depth), and quickly rejects non-performant GPU kernels with microarchitecture explanations and actionable Mosaic GPU fixes.

## Build and Dropbox Hygiene

`.cargo/config.toml` redirects all Cargo build artifacts to `/home/rdyro/.cache/cargo-target/ptx-vet` so gigabytes of `target/` files never sync into Dropbox.

```bash
cargo build --release
cargo test
cargo clippy --all-targets -- -D warnings
```

## CLI Usage

```bash
# Inspect a PTX file (exits 1 on rejection, 0 on pass)
/home/rdyro/.cache/cargo-target/ptx-vet/release/ptx-vet kernel.ptx

# Read from stdin, override target arch, suppress specific rules
cat kernel.ptx | ptx-vet --arch sm_90a --allow missing-launch-bounds -

# Machine-readable JSON output
ptx-vet --json kernel.ptx

# List all 19 rules
ptx-vet --list-rules
```

## Python Mosaic GPU Integration

```python
import jax, jax.numpy as jnp
from jax.experimental.pallas import mosaic_gpu as plgpu
from python.ptx_vet import vet_mgpu_kernel, vet_ptx, PtxPerfError

def my_kernel(x_ref, o_ref):
  o_ref[...] = x_ref[...] * 2.0

x = jnp.ones((128, 128), jnp.float32)
fn = plgpu.kernel(my_kernel, out_type=jax.ShapeDtypeStruct((128, 128), jnp.float32), grid=(1,), grid_names=("x",))
reports = vet_mgpu_kernel(fn, x)  # raises PtxPerfError on rejection
```

## Architecture

- `src/lexer.rs`: zero-copy PTX tokenizer with line tracking, comments, strings, numbers, and `::` scope modifiers (`ld.param::entry.b64`, `shared::cta`, `mbarrier::complete_tx::bytes`).
- `src/parser.rs`: structured PTX parser handling `.version`, `.target`, `.address_size`, `.entry`/`.func`, launch-bound directives (`.maxnreg`, `.reqntid`, `.maxntid`, `.minnctapersm`), `.reg`/`.local`/`.shared` accounting, vector operands `{ %r0, %r1, %r2, %r3 }`, dual outputs `%r|%p`, predicates `@!%p`, and nested scopes.
- `src/cfg.rs`: basic block builder, Cooper-Harvey-Kennedy iterative dominator analysis, natural loop detection with nesting depth, and bitset backward CFG liveness for peak live 32-bit register estimation.
- `src/rules/`: 19 self-contained `Rule` implementations split cleanly across `memory.rs`, `tensor_core.rs`, `pipeline.rs`, `compute.rs`, and `occupancy.rs`.
- `src/report.rs`: ANSI terminal diagnostics and deterministic JSON reporting.
