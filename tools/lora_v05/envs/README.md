# Extensa `v05` Lean Training Environment Pool (~250 Envs)

This directory holds the deterministic environment manifest (`manifest.json`) for the
time-boxed 5.5-day `v05` LoRA sprint:

| Source | Count | License / Dataset | Backend |
|---|---:|---|---|
| UltraTerminal (non-eval split) | 100 | Apache-2.0 (`harness-hub/UltraTerminal`) | Docker / Harbor |
| Fast SWE-smith (disjoint repos) | 60 | MIT (`SWE-bench/SWE-smith`) | Docker (`<30s` pytest) |
| Native coding sandboxes | 60 | Public / self-authored templates | Bubblewrap (`bwrap`) |
| Standalone code/math anchors | 30 | MIT / Apache-2.0 (`LiveCodeBench-train`, `MATH-verify`) | Isolated subprocess |
| **Total** | **250** | — | — |

## Multi-Harness & Effort Stratification

- **Agentic tool schemas (220 tasks):** 75% Pi 1.10.0 (`read`/`write`/`edit`/`bash`) and
  **25% non-Pi** (`claude_code` `Read`/`Write`/`Edit`/`Bash` + `codex` `shell`/`apply_patch`).
- **Plain anchors (30 tasks):** No tool schema (`plain`).
- **Efforts:** Equal per-effort sampling across `off`, `low`, `high`, `xhigh`
  (`55` each on agentic tasks; `63/63/62/62` overall).

## Regenerating & Decontaminating

```bash
python3 tools/lora_v05/prepare_tasks.py \
  --eval-ids /path/to/heldout_eval_ids.json \
  --out tools/lora_v05/envs/manifest.json
```

All entries in `manifest.json` ship with `"hydrated": false` so no external transcripts,
held-out benchmarks, or personal session files are vendored into this repository. Hydrate
each container/workspace locally before running `generate_rollouts.py` with a live
`extensa serve` endpoint.
