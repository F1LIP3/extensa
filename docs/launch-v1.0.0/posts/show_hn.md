<!-- Draft Show HN post for Extensa v1.0.0. Replace all [TBD: ...] placeholders with verified release-binary receipts before posting. -->

# Title

Show HN: Extensa – Native CUDA inference for Qwen4-35B-A3B

# URL

https://github.com/dialectmaterial/extensa

---

# Author Comment

Hi HN — I wrote Extensa (`v1.0.0`, Apache-2.0), a single native C++20/CUDA binary that runs Qwen4-35B-A3B from about **44 GB of raw Hugging Face safetensors on disk**, with zero Python at runtime. It exposes OpenAI (`/v1/chat/completions`, `/v1/responses`) and Anthropic (`/v1/messages`) endpoints for local coding agents.

**Tradeoffs and limits upfront:**
- **Single-client only (`c=1`).** Requests serialize by design. If you need multi-tenant continuous batching, use vLLM or SGLang.
- **NVIDIA CUDA only (`sm_61`–`sm_121a`, `>= 8 GB` VRAM).** Prebuilt Linux x86_64 binaries target `sm_86`, `sm_89`, and `sm_120a` (glibc 2.39+); older cards and Windows (MSVC) build from source. No Metal or ROCm.
- **One model target (`qwen4_moe`).** Model sources are picked at configure time with no runtime plugin abstraction or virtual dispatch inside the token loop.

**Architecture notes:**
1. **Auto-tiered memory layout:** On 8–16 GB GPUs, dense projections (`Q6_32`), KV pages, DFlash2 (`154 MiB`), and hot NVFP4 routed experts live in VRAM; all 10,240 experts stay in pinned host RAM (or `mmap` on 16 GB Linux hosts); and the 19.1 GiB per-layer embedding (PLE) table streams from NVMe over `io_uring` (falling back to synchronous `pread()` when containers block `io_uring`, or IOCP on Windows). VRAM hits run on CUDA Tensor Cores while cold expert misses run concurrently on AVX2/AVX-VNNI CPU workers. On 24–32 GB GPUs, all 10,240 experts fit in VRAM, the host expert arena is released, and decode runs inside CUDA graphs.
2. **Elastic KV + 0 MiB idle VRAM:** KV pages allocate in 1,024-token chunks (`int4` auto-selected on `<= 10 GiB` GPUs at `--ctx >= 32768`, else `int8`) and spill cold pages to RAM/NVMe instead of taking VRAM slots from experts. With `--lazy-start --idle-sleep 300`, the server holds `0 MiB` VRAM before the first request and drops back to `0 MiB` after 300 s idle, while persisting shared prefixes in a content-addressed lazy NVMe radix cache (zero SSD writes during active turns).
3. **Lossless `B=8` speculation + 0-VRAM attention-only LoRA:** Optional DFlash2 drafting proposes up to 8 tokens verified against exact target probabilities (`--spec-relaxed` is off by default; 0% TVD bias). The companion `v05` coding LoRA (`13.1 MiB` BF16, Apache-2.0) touches only the 40 full-attention projection pairs (leaving all 30 Gated DeltaNet layers and all MoE blocks untouched to keep KL tight) and merges into BF16 dense weights on load for `0 MiB` runtime VRAM overhead.

**Measured numbers (`v1.0.0`, lossless, cold fresh prompts with `EXTENSA_SUFFIX_CACHE=0`):**
- **RTX 5090 (32 GB, all-VRAM):** `[TBD: FINAL_5090_PLAIN_TOKS]` tok/s plain `B=1` decode · `[TBD: FINAL_5090_FRESH_SAMPLED_TOKS]` tok/s fresh sampled coding (`T=0.7`, `--dflash`) · `[TBD: FINAL_5090_GREEDY_TOKS]` tok/s greedy coding · `[TBD: FINAL_5090_KLD_DECODE]` mean decode KLD vs BF16-dense + INT8 KV gold (`EXTENSA_DENSE_BF16=1` on `Qwen4-35B-A3B-NVFP4`; routed experts remain NVFP4; `<= 0.025` gate) · `0 MiB` idle VRAM.
- **RTX 5060 Laptop (8 GB, hybrid):** `[TBD: FINAL_5060_PLAIN_TOKS]` tok/s plain `B=1` decode · `[TBD: FINAL_5060_FRESH_SAMPLED_TOKS]` tok/s fresh sampled coding (`T=0.7`, `--dflash`) · `[TBD: FINAL_5060_GREEDY_TOKS]` tok/s greedy coding · INT8 `[TBD: FINAL_5060_KLD_DECODE_INT8]` / INT4 `[TBD: FINAL_5060_KLD_DECODE_INT4]` against BF16-dense + INT8 KV gold (`EXTENSA_DENSE_BF16=1`; routed experts remain NVFP4) · `0 MiB` idle VRAM.

Because there is no hosted GPU CI runner, the repo includes a zero-dependency bash verifier (`scripts/reproduce_v1.sh`) that checks plain decode, DFlash2 speedup, KLD vs BF16-dense + INT8 KV gold, and `nvidia-smi` 0 MiB sleep/wake on your own GPU. For decode, compare measured bytes streamed per generated token with advertised GPU memory bandwidth and publish both inputs with the receipt; Day-1 measurements belong in a receipt-backed PR to [lifeidle/qwen4-35b-a3b-benchmarks](https://github.com/lifeidle/qwen4-35b-a3b-benchmarks). The repo documents the frozen `v1.0.0` CLI/HTTP/KLD contract in `docs/STABILITY.md`.

Happy to dig into any part of the CUDA kernels, hybrid CPU/GPU scheduling, or the KLD gating setup.
