<!-- Draft r/LocalLLaMA post for Extensa v1.0.0. Replace all [TBD: ...] placeholders with verified release-binary receipts before posting. -->

# Title

Extensa v1.0.0: Single-binary C++20/CUDA engine for Qwen4-35B-A3B from raw safetensors (8 GB hybrid to 32 GB all-VRAM, zero Python, reproducible KLD + speed script)

---

# Body

I built **Extensa** (`v1.0.0`, Apache-2.0) to run **Qwen4-35B-A3B** from about **44 GB of raw safetensors on disk** locally for coding agents without Python at runtime and without converting checkpoints to GGUF.

Before the numbers, the real scope and limits so nobody wastes time:

- **Single-client local inference (`c=1`) only.** Concurrent requests queue and run one at a time. If you want multi-tenant continuous batching, use vLLM or SGLang.
- **NVIDIA CUDA only for `v1.0.0`.** Prebuilt Linux x86_64 binaries cover `sm_86`, `sm_89`, and `sm_120a` (glibc 2.39+). Older cards (`sm_61`–`sm_80`), datacenter Blackwell/Hopper, and Windows (native MSVC) build from source. No Metal or ROCm.
- **Qwen4-35B-A3B (`qwen4_moe`) only.** No runtime plugin layer—model sources are selected at compile time so there is no virtual dispatch in the token loop.
- **No hosted GPU CI.** GitHub Actions builds CUDA 12.8/13.1, ASan/UBSan, and Windows MSVC and runs CPU/loopback tests, while all GPU numbers come from local hardware runs. That is why the repo ships `scripts/reproduce_v1.sh` so you can check speed, KLD, and sleep/wake on your own card.

---

### Receipts (`v1.0.0`, release binary `[TBD: FINAL_RELEASE_COMMIT_SHA]`)

Every headline coding row below uses **lossless verification** (`--spec-relaxed` OFF, 0% TVD bias) and **cold fresh prompts** (`EXTENSA_SUFFIX_CACHE=0`, `--prefix-cache-disk-mib 0`). Multi-turn suffix-cache editing (`EXTENSA_SUFFIX_CACHE=1`) is listed on its own row and never mixed into fresh prompt numbers.

**RTX 5090 (32 GB, `sm_120a`, all 10,240 experts in VRAM + CUDA graphs):**
- Plain `B=1` decode (no drafter): **`[TBD: FINAL_5090_PLAIN_TOKS]` tok/s**
- Fresh sampled coding (`T=0.7`, cold, `--dflash`): **`[TBD: FINAL_5090_FRESH_SAMPLED_TOKS]` tok/s**
- Greedy coding (`T=0.0`, paired ABBA, `--dflash`): **`[TBD: FINAL_5090_GREEDY_TOKS]` tok/s** (`tau=[TBD: FINAL_5090_DFLASH_TAU]`)
- 2-turn code edit (`EXTENSA_SUFFIX_CACHE=1`, separate track): **`[TBD: FINAL_5090_2TURN_EDIT_TOKS]` tok/s**
- Cold prefill (`[TBD: FINAL_5090_PREFILL_CTX]` tok): **`[TBD: FINAL_5090_PREFILL_TOKS]` tok/s**
- Decode KLD vs BF16-dense + INT8 KV gold (`EXTENSA_DENSE_BF16=1` on `Qwen4-35B-A3B-NVFP4`, routed experts remain NVFP4; `<= 0.025` gate): **`[TBD: FINAL_5090_KLD_DECODE]`** (`[TBD: FINAL_5090_KLD_P95_MAX]`)
- Idle VRAM (`--lazy-start` / `--idle-sleep`): **`0 MiB`** (wake `[TBD: FINAL_5090_SLEEP_WAKE_SECS]` s)

**RTX 5060 Laptop (8 GB, `sm_120a`, hybrid VRAM + host RAM + NVMe `io_uring` PLE):**
- Plain `B=1` decode (no drafter): **`[TBD: FINAL_5060_PLAIN_TOKS]` tok/s**
- Fresh sampled coding (`T=0.7`, cold, `--dflash`): **`[TBD: FINAL_5060_FRESH_SAMPLED_TOKS]` tok/s**
- Greedy coding (`T=0.0`, paired ABBA, `--dflash`): **`[TBD: FINAL_5060_GREEDY_TOKS]` tok/s** (`tau=[TBD: FINAL_5060_DFLASH_TAU]`)
- 2-turn code edit (`EXTENSA_SUFFIX_CACHE=1`, separate track): **`[TBD: FINAL_5060_2TURN_EDIT_TOKS]` tok/s**
- Cold prefill (`[TBD: FINAL_5060_PREFILL_CTX]` tok): **`[TBD: FINAL_5060_PREFILL_TOKS]` tok/s**
- Long-context NIAH (`--kv-mode int4`, 3/3 passkeys): **`[TBD: FINAL_5060_NIAH_RESULT]`**
- Decode KLD vs BF16-dense + INT8 KV gold (`EXTENSA_DENSE_BF16=1` on `Qwen4-35B-A3B-NVFP4`, routed experts remain NVFP4; `<= 0.025` gate): **INT8 `[TBD: FINAL_5060_KLD_DECODE_INT8]` · INT4 `[TBD: FINAL_5060_KLD_DECODE_INT4]`** (`[TBD: FINAL_5060_KLD_P95_MAX]`)
- Idle VRAM (`--lazy-start` / `--idle-sleep`): **`0 MiB`** (wake `[TBD: FINAL_5060_SLEEP_WAKE_SECS]` s)

---

### What is actually in the stack

1. **Three-tier memory hierarchy (auto-tiered by VRAM):**
   - On 8 GB cards: packs dense layers (`Q6_32`), KV pages, DFlash2 (`154 MiB`), and hot NVFP4 routed experts into VRAM; keeps all 10,240 experts in pinned host RAM (or `--expert-store mmap` on 16 GB Linux machines); and reads the 19.1 GiB per-layer embedding (PLE) table directly from NVMe via `io_uring` (with automatic `pread()` fallback in restricted containers and IOCP on Windows). Hot GPU hits and cold AVX2/AVX-VNNI CPU misses run concurrently per layer.
   - On 24–32 GB cards: puts all 10,240 experts in VRAM, frees the host expert arena, and captures whole-step decode CUDA graphs.
2. **Elastic 1K-token paged KV + zero-idle VRAM:**
   - `--kv-mode auto` picks INT4 KV on `<= 10 GiB` GPUs at `--ctx >= 32768`, else INT8. Pages allocate on demand and cold pages spill to host RAM and NVMe instead of stealing VRAM expert slots.
   - `--lazy-start --idle-sleep 300` holds `0 MiB` VRAM before the first request and drops back to `0 MiB` VRAM when idle, while keeping a content-addressed lazy NVMe radix prefix cache (zero SSD writes during active turns).
3. **`v05` Attention-Only Coding LoRA + Matched `B=8` DFlash2 Drafter (Apache-2.0):**
   - `v05` LoRA (`13.1 MiB` BF16, `r=32, alpha=64`) touches **only** the 40 full-attention projection pairs (`layers.{3,7,...,39}.self_attn.{q,k,v,o}_proj`), leaving Qwen4's 30 Gated DeltaNet layers and all MoE blocks untouched so policy KL stays tight (`[TBD: FINAL_LORA_V05_POLICY_KLD]`) and merges into BF16 dense weights on load (`0 MiB` persistent VRAM). The release comparison is the 60-task Showdown plus a separate 20-task general/math retention set; report wall-clock seconds per solve beside solve rate. A100 training compute was provided by Leiden University ALICE HPC.
   - Matched `B=8` DFlash2 (`81` BF16 tensors) is distilled directly on Extensa's live NVFP4 + `Q6_32` + LoRA hidden taps (`extensa dump-hidden`, W4A16 parity-checked against decode) with NVFP4 4/6 QAT.
4. **Drop-in coding agent setup (zero Python):**
   - Serves OpenAI `/v1/chat/completions`, `/v1/responses`, and Anthropic `/v1/messages` with streaming tool calls, `<think>` separation, effort control, and JSON Schema grammar constraints.
   - `extensa setup <claude-code|codex|pi|omp|opencode> --ctx 131072` previews config diffs first and writes atomically (`0600`) with `--apply`.

---

### Try it or fact-check it on your own GPU

```bash
# Zero-Python Linux install (downloads verified binary + raw safetensors via hf or curl)
curl -fsSL https://raw.githubusercontent.com/dialectmaterial/extensa/v1.0.0/install.sh | bash
extensa doctor

# Reproduce plain decode, DFlash2 speed, KLD vs BF16-dense + INT8 KV gold, and 0 MiB sleep/wake yourself:
./scripts/reproduce_v1.sh \
  --bin ~/.local/bin/extensa \
  --model ~/.local/share/extensa/base \
  --dflash ~/.local/share/extensa/dflash2-b8
```

For decode, compare measured bytes streamed per generated token with advertised GPU memory bandwidth; publish the inputs and receipt together. Day-1 measurements belong in a receipt-backed PR to [lifeidle/qwen4-35b-a3b-benchmarks](https://github.com/lifeidle/qwen4-35b-a3b-benchmarks), not an unmatched third-party speed comparison.

- GitHub: `https://github.com/dialectmaterial/extensa`
- Frozen `v1.0.0` CLI / HTTP / KLD contract: `docs/STABILITY.md`
- Target weights: `RadixArk/Qwen4-35B-A3B-NVFP4`
- Coding LoRA: `dialectmaterial/Qwen4-35B-A3B-Extensa-Coding-LoRA`
- Matched Drafter: `dialectmaterial/Qwen4-35B-A3B-Extensa-DFlash2`

Happy to answer questions on the hybrid GPU/CPU MoE overlap, Q6_32 dense packing, KLD gating, or why we locked the LoRA to 40 full-attention pairs.
