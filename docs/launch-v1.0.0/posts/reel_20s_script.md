<!-- Draft 20-second terminal demo reel shot list for Extensa v1.0.0. Replace all [TBD: ...] placeholders with verified release-binary recordings before export. -->

# Extensa `v1.0.0` — 20-Second Terminal Visual Shot List

**Format:** 1080×1920 vertical (9:16) or 1920×1080 landscape, 60 fps, dark monospace terminal (`#0D0F12` background, crisp high-contrast foreground, subtle accent on status lines only). Zero hype captions, zero floating emojis, zero synthetic progress bars—real terminal output only.

**Audio / Voiceover:** Optional dry voiceover (or clean terminal keyclicks + silence). Keep spoken copy under ~45 words total so the terminal output carries the proof.

| Time | Duration | Screen Layout | Exact On-Screen Command / Output | Subtle Lower-Third Label |
|---|---:|---|---|---|
| **0:00 – 0:04** | 4 s | Full-screen terminal (top pane: `extensa doctor`; bottom pane: `nvidia-smi` showing **0 MiB** before first request) | `$ extensa doctor`<br>`Extensa 1.0.0 (git [TBD: FINAL_RELEASE_COMMIT_SHA])`<br>`GPU 0: NVIDIA GeForce RTX 5060 Laptop GPU (sm_120), 8151 MiB VRAM`<br>`Libraries: liburing OK, PCRE2 OK`<br>`$ extensa serve ~/.local/share/extensa/base --lora ~/.local/share/extensa/lora --dflash ~/.local/share/extensa/dflash2 --ctx 131072 --lazy-start --idle-sleep 15`<br>`[extensa-srv] READY http://127.0.0.1:8087 (0 MiB VRAM)` | `35B MoE · 8 GB GPU · zero Python` |
| **0:04 – 0:09** | 5 s | Split screen: left pane `extensa generate` live streaming C++20 code; right pane live `nvidia-smi` VRAM meter | `$ EXTENSA_SUFFIX_CACHE=0 extensa generate ~/.local/share/extensa/base --dflash ~/.local/share/extensa/dflash2 --prompt-file prompt.txt --effort off --temp 0.0 --max-tokens 256`<br>*(tokens stream cleanly in real time)*<br>`[extensa] decode: 256 tok in [TBD: FINAL_5060_GREEDY_ELAPSED]s ([TBD: FINAL_5060_GREEDY_TOKS] tok/s \| dflash2=[TBD: FINAL_5060_DFLASH_TAU] tok/round)` | `Raw safetensors · lossless B=8 DFlash2` |
| **0:09 – 0:13** | 4 s | Hard cut to RTX 5090 (32 GB, all-VRAM CUDA graphs) running the exact same command | `[extensa] ready: vram_cache=10240/10240 slots [KV=INT8]`<br>*(tokens stream in ~0.3 s)*<br>`[extensa] decode: 256 tok in [TBD: FINAL_5090_GREEDY_ELAPSED]s ([TBD: FINAL_5090_GREEDY_TOKS] tok/s \| dflash2=[TBD: FINAL_5090_DFLASH_TAU] tok/round)` | `Same binary on 32 GB · all-VRAM graphs` |
| **0:13 – 0:17** | 4 s | Two stacked terminal panes: top = KLD gate output; bottom = `--idle-sleep` releasing VRAM back to `0 MiB` | Top: `$ python3 tools/eval_kld.py gold.f32 cand.f32`<br>`{"kld": [TBD: FINAL_5090_KLD_DECODE], "limit": 0.025, "top5_pct": 100.0}` *(exit 0)*<br>Bottom: `[extensa] idle-sleep triggered: releasing VRAM...`<br>`$ nvidia-smi --query-compute-apps=pid,used_gpu_memory`<br>`(0 MiB allocated)` | `KLD <= 0.025 vs BF16 gold · 0 MiB idle` |
| **0:17 – 0:20** | 3 s | Clean dark end-card with two monospace commands centered | `extensa setup claude-code --ctx 131072 --apply`<br>`./scripts/reproduce_v1.sh`<br><br>`github.com/dialectmaterial/extensa · Apache-2.0` | `Single-client local CUDA · verify yourself` |

## Optional 40-Word Dry Voiceover (fits 0:00–0:19)

- **0:00–0:04:** "One C++ binary, no Python. Qwen4 35B straight from raw safetensors, starting at zero megabytes of VRAM."
- **0:04–0:09:** "On an eight-gigabyte laptop GPU with lossless DFlash2: `[TBD: FINAL_5060_GREEDY_TOKS]` tokens a second."
- **0:09–0:13:** "Same binary on a 5090 with all experts in VRAM: `[TBD: FINAL_5090_GREEDY_TOKS]`."
- **0:13–0:17:** "Under the 0.025 KLD gate against BF16 gold, and back to zero VRAM when idle."
- **0:17–0:20:** "Reproduce every line on your own GPU."

## Recording Checklist

- Hide personal shell prompts (`PS1='$ '`) and directory paths (export `EXTENSA_MODEL_DIR=~/.local/share/extensa`) before recording so no local usernames or hostnames appear on screen.
- Record all timings directly from the tagged `v1.0.0` release binary with `EXTENSA_SUFFIX_CACHE=0` and `--spec-relaxed` OFF.
- Verify the final exported clip has zero mismatched numbers against the `tools/verify_v1.py` receipt.
