# Extensa v1.0.0 — 20-Second Live Telemetry Reel

**Format:** 1080×1920 or 1920×1080, 60 fps. Record real terminal output; use clean cuts, not simulated meters or fabricated benchmark values. Keep shell prompts as `$ ` and do not expose local usernames, hostnames, or model paths.

## Capture setup

Set these in the recording shell before capture. Their values stay out of the recorded command history and on-screen output:

```bash
export PS1='$ '
export EXTENSA_BIN=./build/extensa
export EXTENSA_MODEL_DIR=/path/to/local/model
export EXTENSA_DFLASH_DIR=/path/to/local/dflash2-b8
```

Record the full reproduction run once; it captures the measured prefill/decode rates, DFlash2 mean accepted tokens per round, parity gate, and lazy-start/sleep VRAM values in its final Markdown receipt:

```bash
./scripts/reproduce_v1.sh \
  --bin "$EXTENSA_BIN" \
  --model "$EXTENSA_MODEL_DIR" \
  --dflash "$EXTENSA_DFLASH_DIR" \
  --skip-kld \
  --idle-sleep 1
```

The built-in `generate` telemetry reports the DFlash2 **mean accepted tokens per round** and acceptance percentage after each generation. Keep that actual summary visible after the live token stream; do not stage invented per-round samples or rates. For the sleep/wake close-up, use the same one-second `--idle-sleep` setting and record the `nvidia-smi` snapshots from this run.

## Second-by-second edit

| Time | Picture and actual capture |
|---|---|
| 0:00–0:01 | Clean terminal, `$ "$EXTENSA_BIN" --version`; hold the actual version and compiled model line. |
| 0:01–0:02 | Cut to `$ nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader`; show the detected card, VRAM, and driver. |
| 0:02–0:03 | `$ "$EXTENSA_BIN" doctor`; frame the real local runtime checks. |
| 0:03–0:04 | Start the recorded reproduction command; show `Track 1 (plain B=1)` beginning. |
| 0:04–0:05 | Keep the prompt out of frame; show generated tokens streaming. |
| 0:05–0:06 | Keep streaming output on screen; no speed overlay. |
| 0:06–0:07 | Cut to `Track 2` starting the DFlash2 greedy run. |
| 0:07–0:08 | Show actual streamed output with a small live `nvidia-smi` query in a second pane. |
| 0:08–0:09 | Hold the measured `[extensa] prefill:` and `[extensa] decode:` lines when emitted. |
| 0:09–0:10 | Hold the real `dflash2=… tok/round (accept …%, … rounds)` line: average accepted tokens per round plus acceptance rate. |
| 0:10–0:11 | Briefly show the sampled DFlash2 track and its own emitted rate; no comparison number unless captured. |
| 0:11–0:12 | Cut to the script's lazy-start server check; show `--lazy-start --idle-sleep 1`. |
| 0:12–0:13 | Show the actual `nvidia-smi --query-compute-apps=pid,used_gpu_memory` output before the request (0 MiB only if measured). |
| 0:13–0:14 | Trigger the script's first local request; show the live wake, without exposing the request path or model directory. |
| 0:14–0:15 | Show actual post-request VRAM use from the script receipt. |
| 0:15–0:16 | Let the one-second idle timer elapse; use a hard cut only to remove dead time. |
| 0:16–0:17 | Show the measured idle-sleep VRAM query; label `0 MiB` only if the capture reports zero. |
| 0:17–0:18 | Trigger the post-sleep request; show successful automatic wake and measured wake time. |
| 0:18–0:19 | End on the receipt rows for prefill, decode, mean accepted tokens/round, peak/idle VRAM, and parity/gate. |
| 0:19–0:20 | Minimal end card: `Extensa · Qwen4 MoE · reproduce_v1.sh`; no performance claim. |

## Exact close-up commands

Use these in separate terminal panes when recording the focused telemetry shots:

```bash
nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits
```

```bash
./scripts/reproduce_v1.sh \
  --bin "$EXTENSA_BIN" \
  --model "$EXTENSA_MODEL_DIR" \
  --dflash "$EXTENSA_DFLASH_DIR" \
  --skip-kld \
  --idle-sleep 1
```

Use real output from the tagged release binary and retain its actual KV mode, DFlash2 mode, and gate status in the receipt. If a GPU metric is unavailable or a check is skipped, leave that state visible; never replace it with a claimed measurement.
