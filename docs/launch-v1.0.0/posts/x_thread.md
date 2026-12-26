<!-- Draft X thread for Extensa v1.0.0 (5 posts). Replace all [TBD: ...] placeholders with verified release-binary receipts before posting. -->

### Post 1 / 5

Extensa v1.0.0 is out (Apache-2.0).

One C++20/CUDA binary, zero Python at runtime. Runs Qwen4-35B-A3B from about 44 GB of raw HF safetensors on disk—scaling from an 8 GB laptop GPU to a 32 GB RTX 5090—serving OpenAI & Anthropic APIs for local coding agents.

Scope upfront: single-client (`c=1`), NVIDIA CUDA only, Qwen4-35B-A3B only.

Repo: https://github.com/dialectmaterial/extensa

---

### Post 2 / 5

Measured receipts (`v1.0.0`, lossless `--spec-relaxed` OFF, cold prompts with `EXTENSA_SUFFIX_CACHE=0`):

RTX 5090 (32 GB, all-VRAM + CUDA graphs):
- Plain B=1: `[TBD: FINAL_5090_PLAIN_TOKS]` tok/s
- Fresh sampled coding (`T=0.7`, `--dflash`): `[TBD: FINAL_5090_FRESH_SAMPLED_TOKS]` tok/s
- Greedy coding (`T=0.0`): `[TBD: FINAL_5090_GREEDY_TOKS]` tok/s
- Decode KLD vs BF16-dense + INT8 KV gold (`EXTENSA_DENSE_BF16=1` on `Qwen4-35B-A3B-NVFP4`; routed experts remain NVFP4): `[TBD: FINAL_5090_KLD_DECODE]` (`<= 0.025` gate)

---

### Post 3 / 5

RTX 5060 Laptop (8 GB, hybrid VRAM + RAM + NVMe `io_uring` PLE):
- Plain B=1: `[TBD: FINAL_5060_PLAIN_TOKS]` tok/s
- Fresh sampled coding (`T=0.7`, `--dflash`): `[TBD: FINAL_5060_FRESH_SAMPLED_TOKS]` tok/s
- Greedy coding (`T=0.0`): `[TBD: FINAL_5060_GREEDY_TOKS]` tok/s
- Decode KLD vs BF16-dense + INT8 KV gold (`EXTENSA_DENSE_BF16=1`; routed experts remain NVFP4): INT8 `[TBD: FINAL_5060_KLD_DECODE_INT8]` / INT4 `[TBD: FINAL_5060_KLD_DECODE_INT4]`
- Idle VRAM (`--lazy-start --idle-sleep 300`): `0 MiB`

---

### Post 4 / 5

Also shipping the optional Apache-2.0 coding stack:

- `v05` Coding LoRA (`13.1 MiB` BF16): strictly 40 full-attention pairs only (zero DeltaNet/MoE edits), merges on load for `0 MiB` runtime VRAM. Held-out coding: `[TBD: FINAL_LORA_BASE_SOLVE]` -> `[TBD: FINAL_LORA_V05_SOLVE]`. A100 compute via Leiden University ALICE HPC.
- Matched `B=8` DFlash2 drafter (`154 MiB` VRAM on 8 GB): distilled on live NVFP4+LoRA hidden taps with exact target verification.

---

### Post 5 / 5

Don't take benchmark screenshots on faith. Check the bytes-streamed-per-token / advertised-memory-bandwidth roofline, reproduce locally with `scripts/reproduce_v1.sh`, and publish receipt-backed Day-1 results as a PR to [lifeidle/qwen4-35b-a3b-benchmarks](https://github.com/lifeidle/qwen4-35b-a3b-benchmarks).

Zero-Python Linux install + agent wiring:
```
curl -fsSL https://raw.githubusercontent.com/dialectmaterial/extensa/v1.0.0/install.sh | bash
extensa doctor
extensa setup claude-code --ctx 131072 --apply
```

Reproduce plain decode, DFlash2 speed, KLD vs BF16-dense + INT8 KV gold, and 0 MiB sleep/wake on your own GPU:
```
./scripts/reproduce_v1.sh --bin ./extensa --model ~/.local/share/extensa/base --dflash ~/.local/share/extensa/dflash2-b8
```
