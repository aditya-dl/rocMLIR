# Zero-pad M=1 decode GEMV (rocMLIR) — track README (handoff)

**Purpose of this doc:** hand off the M=1 decode-GEMV rocMLIR work — a reference, not a review.
**No PR is open for this** (see §5 for why). Single reference for whoever picks it up.

**Fork:** https://github.com/aditya-dl/rocMLIR · **Branch:**
[`amd/dev/adilohia/m1-decode-gemv`](https://github.com/aditya-dl/rocMLIR/tree/amd/dev/adilohia/m1-decode-gemv)
· commit `d5d3a4b892e2` · full table in §6.

> ⚠️ **Status: built + numerically correct, but NOT recommended for shipping as-is.** It is
> end-to-end-neutral for fp16 (the win it targets is captured more cheaply elsewhere) and it has a
> known bug that breaks int4 compilation. Read §4 (status) and §5 (known bug) before acting on it.

---

## 0. Background (read this first if you're new to the area)

Plain-language orientation; skip if you work in this stack.

- **rocMLIR** is the compiler library that MIGraphX (AMD's inference engine) uses to generate GPU
  kernels for matmul/convolution/attention. This change adds a new kernel-generation path inside it.
- **LLM decode generates one token at a time.** Each token re-runs the model, and every weight
  multiply is a **matrix × single-row-vector** product — i.e. the "M" dimension (rows) is **1**. This
  shape is called a **GEMV** (matrix-vector), as opposed to a general **GEMM** (matrix-matrix).
- **The inefficiency.** The fast matmul path uses the GPU's matrix units (**WMMA**), which work on
  tiles of at least 16 rows. For an M=1 decode problem it **pads M up to 16** and computes 16 rows
  to use 1 — wasting ~15/16 of that work. **Thesis: give M=1 its own kernel that does NOT pad.**
- **fp16 vs int4 ("quantization").** Weights can be full precision (**fp16**) or compressed to
  **int4** (4-bit, unpacked/dequantized on the fly). This change interacts badly with the int4 path
  (§5).
- **"per-kernel" vs "end-to-end" — the key distinction in this doc.** *Per-kernel* = how fast one
  single operation runs, timed in isolation. *End-to-end (e2e)* = how fast the whole model generates a
  token in practice. This change makes the M=1 kernel **faster per-kernel** but, as it turns out, **not
  faster end-to-end** — because the real decode bottleneck is elsewhere (next bullet). Holding these
  two apart is the whole story of §3 (per-kernel: win) vs §4 (e2e: ~no change).
- **"dispatch overhead" — why the per-kernel win doesn't help e2e.** To run the model for one token,
  the CPU hands ~50+ small operations to the GPU one at a time. That hand-off cost (and the idle gaps
  it creates) — *not* the math inside each kernel — is what actually dominates decode time on fast
  GPUs. Making one kernel faster doesn't remove the hand-off cost, so it barely moves e2e. (A separate
  change — "graph capture" / the hipGraph track — attacks the hand-off cost directly, and that's the
  one that moved the needle. See §7.)
- **The decode matmul "shapes" (names used in §3/§5).** A transformer decode step runs a handful of
  weight matmuls per layer; the doc refers to them by role: *projection* GEMMs (the attention Q/K/V/O
  weights), *FFN* GEMMs (the feed-forward layers; *FFN-down* is the largest-K one — "K" is the shared
  inner dimension, so large-K = a long reduction), and the *vocab* GEMM (the final, very wide
  output-vocabulary projection). int4 weights add an *unpack/dequantize* step fused into the matmul
  (`unpack_int4 … dequantizelinear … dot` is that fused kernel).
- **"tuning / config" (rocMLIR term).** rocMLIR doesn't emit one fixed kernel per matmul — it picks
  kernel parameters (tile sizes, block size, etc.) from a set of candidate *configs* ("tuning"). A
  *validity gate* rejects configs that don't fit the problem. §5's bug is that the M=1 config set this
  change adds doesn't produce a valid config for the int4-fused shape.
- **A few names:** *gfx11/gfx12* = the RDNA3/RDNA4 GPU architecture families this targets;
  *rel-2608* = the internal release branch this is built on; *pass* = a compile-time transform;
  *op* = a unit in the compiler's intermediate representation; *WMMA* = the matrix-accelerator
  instructions; *accel path* vs *general path* = the matrix-unit kernel vs the plain scalar kernel.

---

## 1. Original thesis

LLM decode is dominated by M=1 (single-row) weight matmuls. The default rocMLIR path routes these to
the WMMA accelerator, which pads M=1 up to a ≥16-row tile — doing 16× the necessary matrix work for a
1-row problem. **Thesis: a dedicated zero-pad M=1 GEMV kernel (no WMMA tile, no M padding) is faster
per-kernel for decode shapes.** (Per-kernel, this proved true — see §3. Whether it helps end-to-end is
a separate question — see §4.)

## 2. Implementation (what was built)

Commit `d5d3a4b892e2` — 12 files, +702/−12. The change adds a new GEMV op + lowering, routes M=1 to
it, and gives it a tailored tuning config set.

- **New op + lowering** — `mlir/include/.../RockOps.td` (the `rock.gridwise_gemv` op),
  `mlir/lib/Dialect/Rock/Transforms/GemvLowering.cpp` (the pass that lowers it to GPU code),
  `Passes.h/.td`, `RockDialect.cpp`, `Pipelines.cpp`, `Transforms/CMakeLists.txt`.
  *What it does:* defines a single-row matrix-vector op and the code that turns it into a kernel —
  N-tiled grid (one block per output-column group), no M padding, accumulates in f32 and converts the
  result to f16 on write.
- **M=1 routing** — `Transforms/AffixTuningParameters.cpp`.
  *What it does:* during compilation, detects an M=1 gemm and routes it to the general (non-accel)
  path so it does NOT emit WMMA tiles. A diagnostic env var **`MIGRAPHX_FORCE_WMMA_M1=1`** forces M=1
  back onto the WMMA path, so one build can produce both the GEMV arm and a WMMA control arm for a
  confound-free A/B.
- **M=1 tuning config set** — `Tuning/RockTuningImpl.cpp`, `Tuning/GridwiseGemmParams.cpp`.
  *What it does:* the general tuner's config space is built for M=rows-many problems; for M=1 it emits
  a small, gemv-appropriate set of configs (block size / column-tile) and a validity gate so those
  all-single-row configs aren't rejected by the general-gemm cluster checks.
- **Lowering plumbing** — `Transforms/GemmToGridwise.cpp`.
  *What it does:* recognizes the M=1 case before the general gemm-to-gridwise step and routes it into
  the new `gridwise_gemv` lowering instead of the padded general path.
- **Test** — `mlir/test/Dialect/Rock/gemv_m1_lowering.mlir`: checks an M=1 gemm with general params
  lowers to `rock.gridwise_gemv` (not `rock.gridwise_gemm`) and that M is not padded.

## 3. Verification done

| Check | Result |
|---|---|
| Numerical correctness (`migraphx-driver verify`) | PASS on the decode GEMM shapes (fp16) |
| IR lowering test | M=1 → `rock.gridwise_gemv`, M not padded |
| Per-kernel speed vs WMMA (cache-warm `perf --gpu`) | ties or beats WMMA on 3 of 4 decode shapes (faster on the projection GEMMs; ~tie on the vocab GEMM); slower only on the largest-K (FFN-down) shape |

Internal measurement context (keep out of any upstream text): per-kernel A/B was on RDNA4; the win is
largest where the matmul is small enough that the WMMA 16-row pad dominates.

## 4. Status — why this is NOT recommended to ship as-is

- **End-to-end neutral for fp16.** Per-kernel the GEMV wins, but in full-model decode the gain
  ≈ 0 — the actual decode bottleneck is host **dispatch overhead**, not kernel time, and that is
  addressed far more cheaply by graph capture (the separate hipGraph track) than by a new kernel.
  Once dispatch is collapsed, a faster per-layer kernel barely moves end-to-end throughput.
- So as a **fp16** lever this is real engineering progress with little e2e payoff. Its potential value
  is the **int4** path (where the per-op dequant cost lives in this same kernel) — but that path is
  currently broken (§5).

## 5. Known bug — breaks int4 compilation (must fix before any use)

The M=1 tuning config restriction in `RockTuningImpl.cpp` produces **"No valid tuned compilation for
gpu::mlir_op … -m 1"** on the int4 fused-dequant decode kernel (`unpack_int4 … dequantizelinear …
dot`). Confirmed by A/B: a stock (pre-this-change) rocMLIR compiles + runs int4 decode fine; this
branch's rocMLIR fails int4 at compile. fp16 is unaffected.

Cause (suspected, not fully root-caused): the compact M=1 config set / validity gate doesn't cover the
int4-fused gemv shape, so the tuner finds no valid config for it. **Any use of this branch must fix
the int4 path first** — the int4 case is exactly where the kernel would have the most value, so
shipping it while int4 is broken would be the worst of both worlds.

## 6. Branches & artifacts

| Item | Value |
|---|---|
| Fork | `aditya-dl/rocMLIR` — https://github.com/aditya-dl/rocMLIR |
| Branch | [`amd/dev/adilohia/m1-decode-gemv`](https://github.com/aditya-dl/rocMLIR/tree/amd/dev/adilohia/m1-decode-gemv) — commit `d5d3a4b892e2`, 1 commit on `gpuep-rel-2608`, codename-free |
| Base | internal release branch `gpuep-rel-2608` (this is NOT based on upstream `develop`; upstream `develop` has since rewritten `RockOps.td` + `RockTuningImpl.cpp`, so a develop rebase would conflict) |
| Diagnostic flag | `MIGRAPHX_FORCE_WMMA_M1=1` (force M=1 back onto WMMA for A/B) |
| PR | none (not opened — see §4/§5) |

## 7. How this relates to the hipGraph track

This GEMV change and the hipGraph decode-capture change were developed together but are independent
(different repos). Two cross-track facts to know:
- **Build coupling:** MIGraphX statically links rocMLIR. Building MIGraphX while *this* rocMLIR is
  deployed pulls the int4 bug (§5) into the MIGraphX dll. The hipGraph work must be built against
  **stock** rocMLIR, not this branch.
- **Strategy:** hipGraph (dispatch reduction) is the lever that actually moved fp16 decode e2e; this
  GEMV kernel is the deferred follow-on whose real target is the int4 path once §5 is fixed.
