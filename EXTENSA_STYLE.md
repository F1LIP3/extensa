# Extensa Engineering Style (`EXTENSA_STYLE.md`)

**Correctness, roofline speed, zero bloat — in that order.**

Extensa is a single-binary C++20 + CUDA/Vulkan inference stack built to run frontier open-weight MoE models (`Qwen4-35B-A3B`, with `NemoChonk Nano` underway) from raw Hugging Face safetensors on consumer hardware (8 GB laptops to 32 GB workstations). This document states the engineering rules that govern every kernel, runtime path, adapter, and benchmark in the repository.

---

## 1. Bandwidth Physics Before Code

Before writing a kernel or scheduling heuristic, calculate the active bytes moved per token across GDDR, host DDR5, PCIe, and NVMe.

- **Compute the hardware roof first.** Measure `bytes / stage_ms` against the GPU's empirical sustained bandwidth (not marketing peak). If an existing kernel already pulls ~94% of the sustained GDDR7 roof (as our `stream8` NVFP4 MoE decode kernel does on an 8 GB RTX 5060), rewriting it for "cleaner occupancy" will almost certainly lose.
- **Amortize what you cannot shrink.** Speculative verification does not bend memory-bus physics — it amortizes fixed dense weight reads (`~1.75 GB` on `Qwen4-35B-A3B`) across a verified block while keeping hot routed experts in VRAM and executing cold misses concurrently on CPU cores over host DDR5.
- **Place hot state where the silicon caches it.** Arena allocation order matters: keeping hot decode activations inside RTX 5090's 48 MiB L2 persistence window (`~38 MiB` hot prefix ahead of cold scratch buffers) recovers `90–140 µs/tok` at zero numerical cost.

---

## 2. Live 40-Layer Proof (`A/B/B/A`), Never Synthetic Microbenchmarks

Standalone microbenchmarks routinely lie on real 40-layer runs — especially on power-capped laptops (115 W) and hybrid GPU+CPU memory systems.

- **Every speedup must beat paired `tools/bench_ab.py` (`A/B/B/A`) on real hardware.** If an idea wins `1.7×` or `2.6×` in isolation and regresses on full 40-layer inference, it is rejected.
- **Respect board power and shared memory controllers.** Ideas we proved wrong and deleted include:
  - *Predictive next-layer PCIe expert prefetch:* regressed 8 GB hybrid decode **−25% to −45%** because PCIe H2D DMA stole DDR5 bandwidth directly from active AVX-VNNI CPU miss threads.
  - *Overlapping memory-bound glue kernels with prefill GEMMs:* dropped SM boost clocks **−8% to −15%** under a 115 W laptop power cap.
  - *Per-layer CUDA graphs on 8 GB VRAM:* OOM'd at default headroom or lost **−10.5 tok/s** by evicting ~100 hot MoE expert slots.
  - *Dynamic MoE offload to an integrated NPU:* collapsed to **0.37–0.40 GB/s** (`4+ ms` per expert vs `0.18 ms` total on CPU).
- **Separate every workload in receipts.** Plain `B=1` decode (no drafter), cold speculative coding (`EXTENSA_SUFFIX_CACHE=0`), and multi-turn suffix-cached code editing (`EXTENSA_SUFFIX_CACHE=1`) are always reported on separate rows. Never mix warm-cache peaks into cold generation headlines.

---

## 3. Hard Numerical & Exactness Gates

A faster engine that quietly corrupts logits or alters sampling distributions is broken.

- **Frozen decode fidelity gate (`KLD <= 0.025`):** Every quantized decode path must pass `tools/eval_kld.py` against the `EXTENSA_DENSE_BF16=1` reference (BF16 dense weights + INT8 KV, routed experts kept in upstream NVFP4), reporting `mean`, `p95`, `max`, `top-1`, and `top-5` across 3,321 rows (see [`docs/STABILITY.md`](docs/STABILITY.md#numerical-fidelity-gate)). When quantizing both `hc.down` and `hc.up` pushed KLD to `0.0272`, we rejected it immediately and kept `hc.down` in `Q6_32`.
- **Two-part prefill fidelity gate:** Batched all-VRAM prefill must be bitwise repeatable (`mean KLD <= 1e-6` between runs) and stay within the frozen accuracy bound against the same reference.
- **Exact speculative verification by default:** `--spec-relaxed` is strictly OFF by default. Verification accepts or rejects against exact target probabilities so the drafter accelerates output without distorting the model's distribution.
- **Honest model evaluations:** Fine-tuned adapters and drafters are evaluated with statistical rigor (Fisher exact / paired cluster bootstrap `p`-values, general retention checks, and honesty canaries), stating flat metrics plainly alongside gains.

---

## 4. TigerStyle Invariants & Zero-Overhead Structure

- **Release-active assertions (`EXTENSA_ASSERT`):** Check invariants at memory boundaries, graph keys, and state transitions in release builds — crash loudly rather than silently producing garbage tokens.
- **Explicit memory arenas, zero hot-path allocations:** Pre-bind workspaces deterministically (`kit::WorkspaceBinder`) and forbid hidden heap or `cudaMalloc` calls inside the decode loop.
- **Zero virtual dispatch in the token loop:** Model geometry is selected at configure time (`configure.py --models=...`) and shared primitives in `include/extensa/kit/` use templates, concepts, and POD tensor views rather than virtual calls or `std::function`.
- **Clean compilation & sanitizers:** Zero warnings under `--werror`, standalone header hygiene (`scripts/check_headers.py`), kernel stack/lmem resource checks (`scripts/check_kernel_resources.py`), and zero data races or UB under Linux `ASan`/`UBSan`/`TSan` and Windows MSVC CI.

---

## 5. Raw Safetensors, Zero Python at Runtime

- **No proprietary repacking tax:** Users already have Hugging Face `.safetensors` checkpoints on disk. Extensa loads them directly, packing dense projections (`Q6_32`, `MXFP8`) and lossless 6-bit expert scales (`SC6`, saving 48 KiB/expert) on load while streaming multi-gigabyte per-layer embedding tables straight from NVMe (`io_uring O_DIRECT` on Linux, IOCP on Windows).
- **Zero Python in the inference binary:** `python3` is used only at configure time (`configure.py`) and in optional offline evaluation/benchmark scripts under `tools/`. Shipping a single native binary eliminates venv rot, driver mismatches, and startup bloat.

---

## 6. Delete Aggressively

Every dead switch, unused kernel variant, or speculative abstraction taxes compile times, review bandwidth, and bug surface forever.

- **Retire losers completely:** When a path fails `A/B/B/A` or is superseded, delete the code and document *why* it failed instead of leaving it behind a dead flag. Before `v1.0.0`, we purged over 19,000 lines of retired kernels and nearly 100 obsolete environment toggles.
- **Every knob is documented and enforced by CI:** Any `EXTENSA_*` variable read in `src/` must be parsed through `RuntimeConfig` and documented in [`docs/ENV.md`](docs/ENV.md) (checked automatically by `scripts/check_env_docs.py`).

---

## 7. Co-Design the Whole Local Stack

Engine speed, adapter behavior, and speculative draft acceptance compound when built together:

- **Zero-VRAM LoRA merging:** Adapters target BF16 dense projections (full-attention and shared-expert layers, leaving recurrent DeltaNet layers and routed MoE experts untouched) and merge on load for **0 MiB extra persistent VRAM** and zero decode overhead.
- **Runtime-aligned drafters:** Distilling and QAT-polishing the drafter on hidden states dumped from the live quantized runtime (`extensa dump-hidden`) prevents train/inference mismatch and keeps lossless acceptance high.
- **Fix real agent friction at the protocol layer:** Handle OpenAI, Anthropic, and Gemini (`main`) streaming tool calls cleanly — including fixing real-world cache killers like Claude Code's rotating `x-anthropic-billing-header` (`cch=`) prefix nonce.

---

## 8. Respect the Host Machine

A local inference engine shares one computer with a human's browser, editor, and desktop compositor.

- **Give the GPU back when idle:** `--lazy-start --idle-sleep 300` binds at `0 MiB` VRAM, loads on the first request, persists shared prompt prefixes in a lazy NVMe radix cache, and frees 100% of VRAM back to `0 MiB` when idle.
- **Protect tight-RAM laptops:** `--expert-store mmap` keeps 16 GB Linux machines out of OOM, and live `MemAvailable` checks guard every pinned host slab during wake.
- **Safe, transparent CLI defaults:** `extensa setup` previews edits (`--dry-run`) before writing atomically with `0600` permissions, refuses to clobber conflicting keys without `--force`, and binds strictly to loopback (`127.0.0.1`) by default.
