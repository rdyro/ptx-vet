# Gemma 4 12B Q4 + MTP Hand-Written PTX Retrospective & `ptx-vet` Roadmap

Hardware: NVIDIA RTX 5070 Ti (`sm_120a`, 70 SMs, 48 MB L2, 16 GB GDDR7, ~840 to 890 GB/s practical peak).
Workload: Gemma 4 12B INT4 QAT + 4-layer MTP drafter (`n_draft=4`), 48 target layers (40 local `D=256` sliding window + 8 global `D=512`), INT8 KV cache, integrated into JAX via XLA FFI (`16` `.ptx` kernels, `0` rejections and `0B/0B` spills under `ptx-vet -j4 --ptxas`).

## 1. What Was Genuinely Useful When Hand-Writing PTX

- **Eliminating compiler/framework structural mismatches on dynamic long context**:
  - `gemma4_global_int8_bt` stops dynamically at `eff_hi = min(fill, q_offset + T_q)` and computes RoPE on the fly (3-term Cody-Waite + recurrence, zero FP64). At `262k` allocated / `128k` filled (`BS=1`, MTP `n_draft=4`), 8 global layers take `2.83 ms` vs Triton's `5.73 ms` (`2.02x` faster, because Triton and `normed_k.slot_rope` pay for the full `262k` allocated buffer), cutting total step time from `19.11 ms` (mgpu) to `16.07 ms` (`+18.9%`).
- **Tensor Core multi-query attention (`gemma4_local_tq4`)**:
  - Moving `T_q=4` local INT8 verify attention from scalar FP32 `bfe+cvt+fma` (`3.32 ms`) to `ldmatrix.x4/.trans` + `mma.sync.m16n8k16` dropped 40 local layers to `1.164 ms` (`1.65x` faster than XLA/mgpu `1.92 ms`).
- **Launch-count and HBM-traffic fusion**:
  - Single-FFI 4-layer MTP drafter (`MtpDrafterStepImpl`, ~52 kernel launches inside one XLA FFI call), fused `post_norm_res_prenorm` / `post_norm_res_scale` (with direct BF16 scalar loads removing 48 XLA casts), fused `q4_lm_head_argmax` (avoids materializing `[M, 262144]` logits in HBM), and zero-alloc `thread_local` function caches (`FastFnSlot`).
  - Online HTTP serving (`max_seq=8192, B=4, n_draft=4, temp=0.0`): PTX won every decode step (`13.14 to 14.30 ms/spec` vs `14.96 to 15.10 ms/spec`, `+5.3%` to `+13.9%`) and steady-state prefill (`+6.7%` to `+49%`).
- **Wave-alignment tuning matched to physical SM count**:
  - Sizing split-K `ns` to hit full waves on 70 SMs (`ns=35` for `nbh=4` -> `140` CTAs = `2 CTAs/SM`, `ns=16` for `nbh=16`) gave free `-0.27 ms` at `B=1` and `-1.1 ms` at `B=4` with zero extra kernel code.
- **Zero external kernel dependencies**:
  - Standalone `.ptx` + pure-JAX `to_q4` matched ultra-tuned `gpu_qeinsum.q4` (`10.74 ms` vs `10.76 ms`) without needing `quantized_matmuls` / Mosaic GPU.
- **Sub-2-second static + `ptxas` verification loop**:
  - `ptx-vet -j4 --ptxas`, `--warp-report`, `--tc-report`, and `--stage-report` caught real physical spills (`255r, 40B/20B -> 0B/0B`), 4-way SMEM bank conflicts (fixed to 1-way via a 1-line XOR permutation), missing WAR barriers, and excess CTA barriers (`3 -> 2 bar.sync 0` via named `bar.sync %r, 128`) before touching GPU execution.

## 2. What Was Not Useful / Diminishing Returns

- **Rewriting already near-roofline DRAM-bound GEMMs**:
  - Q4 weight reads are `~75%` of decode (`10.74 ms` PTX vs `10.76 ms` Mosaic GPU on 6 to 8 GB of Q4 weights). Amdahl's law strictly caps short/medium-context E2E speedups to `+5%` to `+14%` once GEMMs are bandwidth-bound.
- **Assuming KV-cache SMEM sharing always beats L2 sharing (`gemma4_global_int8_tq4`, rejected)**:
  - At `B=1, T_q=4, 128k`, existing `gemma4_global_int8_bt` (`140` CTAs, `2 CTAs/SM`) already L2-shares the 16-token KV tile inside the 48 MB L2 cache. Forcing all 4 queries into `1 CTA/SM` (`100,672 B` dynamic SMEM, `255r`) with `Q` reloaded from SMEM each tile was slightly *slower* (`2.88 ms` vs `2.83 ms` for 8 layers) and much more complex.
- **Scalar PTX for multi-token attention**:
  - Hand-written scalar FP32 `T_q=4` local attention was `3.32 ms` (ALU-bound), nearly `3x` slower than the Tensor Core version (`1.164 ms`).
- **Blindly enabling XLA `kCmdBufferCompatible` on custom FFI nodes**:
  - XLA cannot update custom FFI parameters in-place inside CUDA Graphs, causing `4.72 ms/step` of `command_buffer::update` + `cuGraphLaunch` CPU stalls until disabled.
- **High surface area of Python/FFI guards and Explicit-sharding invariants**:
  - Reaching production rigor required 4 full adversarial audit passes to seal subtle edge cases: subnormal float32 (`1e-40`) FTZ/reciprocal NaNs, `gridDim.{y,z} <= 65535`, multi-segment `cache=None` `segment_ids`, free-axis Explicit sharding specs breaking `shard_map`, and TLS cache hash collisions.

## 3. Concrete Improvements for `ptx-vet`

Every item below comes directly from a bug, spill, or false-positive wall hit during Gemma 4 PTX authoring and was verified missing in current `ptx-vet`:

1. **Dynamic `.extern .shared` SMEM accounting and opt-in limit checks (High priority)**:
   - Currently `src/ptxas.rs` records `has_dynamic_smem = true` with `smem_bytes = 0`, so `estimate_occupancy_with_barriers` computes `by_smem` from `0 B` and never warns when dynamic SMEM exceeds `MAX_SHARED_MEMORY_PER_BLOCK_OPTIN` (`101,376 B` on `sm_120a`) or drops occupancy to `1 CTA/SM`.
   - Add `--dyn-smem <bytes>` and an inline PTX annotation (`// @dyn_smem 100672`) folded into `smem_bytes` for both occupancy calculation and a `smem-optin-overflow` reject check.
2. **Spill-culprit blame in `--reg-report` / `--ptxas` (High priority)**:
   - `--reg-report` currently prints per-prefix counts (`%r=27, %rd=8`), but when `ptxas` spills (`255r, 40B/20B spill`), you need to know *which specific registers* stay live across the peak-pressure loop (for example, output pointers `%rd5/%rd6/%rd7` loaded in the prologue instead of at epilogue).
   - Print the top-10 longest-lived registers spanning the peak-pressure line/loop with `(reg, width, def_line, last_use_line, use_count_in_loop)` so `0-use-in-loop` hoisted pointers jump out immediately.
3. **Redundant / dead `bar.sync 0` detector (Medium priority)**:
   - In `gemma4_q4_lm_head_argmax_s1`, a dead `bar.sync 0` sat right after a loop whose tail already executed `bar.sync 0` with zero intervening SMEM/GMEM writes.
   - A forward CFG dataflow pass tracking "no shared/global writes since last full-CTA barrier along all incoming paths" flags wasted barriers automatically.
4. **Dynamic named-barrier (`bar.sync %r_id, N`) range & subset validation (Medium priority)**:
   - `named-barrier-invalid` already checks constant IDs/counts, but per-warpgroup barriers like `add.u32 %r43, %r51, 1; bar.sync %r43, 128;` use a register ID.
   - Extend range propagation to verify dynamic barrier IDs stay within `1..=15` (never aliasing barrier `0` or exceeding `15`) and distinguish partial-CTA named barriers from full-CTA `bar.sync 0` in WAR-hazard analysis.
5. **Numerical hygiene lints for ML kernels (`ftz-norm-rsqrt`, NaN-unsafe reductions) (Medium priority)**:
   - `gemma4_rms_norm_small.ptx` used `rsqrt.approx.ftz.f32`, flushing subnormal `eps` (`1e-40`) to `0.0` on zero rows (`inf * 0 = NaN`), whereas `gemma4_fused_norm.ptx` intentionally used non-FTZ `rsqrt.approx.f32`.
   - Add an `ml`-profile warn/lint for `rsqrt.approx.ftz.f32` / `rcp.approx.ftz.f32` (and `setp.gt.f32` vs NaN-safe ordering in argmax/max reductions) unless explicitly annotated.
6. **False-positive pruning so real warnings stay high-signal (High leverage)**:
   - `u32-gmem-offset-overflow`: fired 81x in `gemma4_global_tq4.ptx` on `mul.wide.u32` / bounded CTA-grid offsets; stop tainting after `mul.wide.u32` and small tile-bounded indices.
   - `hot-loop-layout-relayout`: fired on `prmt.b32` used for INT4/INT8 magic-bias dequantization (`0x6400`/`0x4B00` + `lop3`/`sub.f16x2`/`sub.f32`); exempt recognized dequant patterns.
   - `narrow-gmem-in-loop`: fired on guarded scalar tail fallbacks inside kernels whose mainloop already uses `.v4.b32` / `.v8.b32`; downgrade to info/suppress when a vectorized fast path dominates the same kernel.
7. **Pre-`ptxas` PTX syntax guardrails (Low priority, nice QOL)**:
   - Catch `.extern .shared` declared inside `.entry` (must be module scope) and immediate operands on packed instructions like `add.f16x2` (require register operands) right in the parser with clear fix hints.
