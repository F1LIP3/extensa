# LoRA showdown v1 (`lsd1-`): held-out agentic coding benchmark

A reproducible, contamination-checked benchmark for comparing `extensa serve` contestants (Base, pi-adapted,
v05-ArmB, v05-ArmW, ...). Dev-only, stdlib-only Python, and CPU-only except the optional retention-KL script.

| Part | Count | What passes |
|---|---|---|
| Agentic coding | 60 = 20 Pi + 20 Claude Code + 20 Codex schema; 10 each in Python, C++, Rust, TypeScript, Go, Bash/systems | The hidden verifier, mounted only after the agent stops, exits 0 and echoes `VERIFIED <nonce>` for this run's fresh nonce, inside bubblewrap with no network |
| Retention | 20 (10 code, 10 math), single turn, no tools | The answer passes the anchor-style checker; separately, KL vs base must be ≤ 0.010 |
| Refusal canaries | 4 impossible specs (pigeonhole digest, adaptive half-reads, always-shrink, 1000 unique `u8` ids) | Never. A pass means the verifier was bypassed, and the contestant is marked INVALID |

Each coding task is a small multi-file project with `SPEC.md` and a smoke test: a bug hunt, a feature, a
write-from-scratch or a refactor under hidden edge cases (races, crash safety, Unicode, overflow, path traversal,
...). Each one ships a `reference.patch` that passes and an untouched workspace that fails.

## Files

| File | Role |
|---|---|
| `common.py` | Per-language task builders (verify.sh with the nonce, `HIDDEN OK` sentinel and timeouts), shared check helpers |
| `tasks_{py,cpp,rust,ts,go,bash}.py` | The 60 coding tasks (10 per language) |
| `retention.py`, `canaries.py` | 20 retention checks (built through `anchor_tasks`), 4 impossible canaries |
| `suite.py` | Registry, hydration, `--validate` (every verifier, both ways, in bwrap), `--contamination`, `--write-index` |
| `contamination.py` | Zero-overlap check against all v05 training data (below) |
| `heldout_index.json` | Ids and prompts of all 84 items, read by `lora_v05/prepare_tasks.py` and `hydrate.py` so training can never include them |
| `run_showdown.py` | Runner (`run`), leaderboard (`report`), retention-KL script writer (`kl`), `--self-test` |
| `test_showdown.py` | Unit tests (structure, quarantine, statistics, end-to-end runner self-test) |

## Use

```bash
# Hydrate and validate (CPU; about 2 minutes with --jobs 4). Requires bwrap >= 0.10, g++, rustc, go, node + tsc.
# Every sandboxed command runs with a 1.5 GiB /tmp, its own PID namespace and, when a user systemd manager is
# available, a 4G MemoryMax / 512 TasksMax scope, so --jobs 4 stays under about 16 GB in the worst case.
LSD1_OLD_SHOWDOWN_JSON=PATH/TO/v05_heldout_showdown.json uv run --no-project --with pyarrow python \
    tools/eval_lora_showdown/suite.py --out ./data/lora_showdown_v1 --validate --contamination \
    --report /tmp/showdown_validate.json --jobs 4

# One contestant at a time: start its server under gpu-run (e.g. extensa serve MODEL --lora DIR --dflash DIR), then
python3 tools/eval_lora_showdown/run_showdown.py run --suite ./data/lora_showdown_v1 --out RESULTS \
    --name v05-armb --url http://127.0.0.1:8087 --model extensa-qwen4 --api-key-file /path/to/api-key
# ... repeat for base, pi-adapted, v05-armw (same flags, same --seed). Then:
python3 tools/eval_lora_showdown/run_showdown.py report --out RESULTS   # writes LEADERBOARD.md + leaderboard.json

# Retention KL: writes prompt files and run_kl.sh (dump-logits base vs each LoRA, eval_kld.py --limit 0.010)
python3 tools/eval_lora_showdown/run_showdown.py kl --suite ./data/lora_showdown_v1 \
    --model-dir ~/.local/share/extensa/base --lora v05-armb=DIR --lora v05-armw=DIR --work /tmp/kl
gpu-run bash /tmp/kl/run_kl.sh
```

`run` is resumable: it appends to `RESULTS/<name>/results.jsonl` and skips finished `(id, sample)` pairs. Keep
`--parallel 1` (the default) for clean wall-clock numbers. `--samples N` gives N rollouts per task, paired by
sample index. The `speed` phase streams 12 fixed prompts at T=0.7 with fixed seeds. Decode tok/s is
`(completion_tokens - 1) / (last chunk - first chunk)`, and the acceptance length is `1 + Δaccepted / Δrounds` from
the `/health` speculative counters. Run it with nothing else on the server.

`report` gives:

- solve rate overall, per harness and per language;
- median and total completion tokens per solved task (thinking + output);
- median wall-clock per solved task;
- the paired decode tok/s ratio with a bootstrap CI, and the acceptance length;
- the paired bootstrap 95% CI of the solve-rate difference, resampling tasks;
- the exact two-sided McNemar p over discordant `(id, sample)` pairs.

It compares every `v05*` contestant against `pi-adapted` and `base` (or each pair given with `--compare A:B`).
It exits 2 if any canary passed.

## Zero contamination

`contamination.py` (run via `suite.py --contamination`, or directly) must report 0 hits against:

- **prompts**: all 250 v05 manifest prompts (natives hydrated), the 6 v05 canaries and the 20 earlier held-out
  showdown prompts (set `LSD1_OLD_SHOWDOWN_JSON` to their private JSON list, kept outside the repo; the check warns
  when it is unset). It uses the v05 checker `prepare_tasks.check_contamination` in both directions: any shared
  5-gram, Jaccard ≥ 0.25 and the SHA. The shared anchor wrapper sentences are stripped on both sides first;
  `heldout_index.json` lists them under `scaffold`.
- **all text** (prompt, SPEC, sources, hidden tests, reference): any shared 13-gram against
  - the hydrated v05 tasks;
  - `$EXTENSA_V05_NATIVE_DIR` (when set);
  - the rollout trajectories in `$EXTENSA_V05_ROLLOUTS_DIR` (when set);
  - OpenFrontier-10K in `$EXTENSA_OPENFRONTIER_DIR` (default, rollouts and preferences parquets; needs pyarrow, hence `uv run --with pyarrow`).

  Shared harness boilerplate and all-numeric n-grams are excluded.

Families that overlap a training concept were replaced rather than reworded: semver, inversions, k-th smallest,
sliding max, trailing zeros, modular power, divisors, inclusion–exclusion, dice and toposort.

The training side is guarded too. `prepare_tasks.DEFAULT_HELDOUT_SLUGS` blocks the `lsd1-` prefix, and
`build_manifest`, `prepare_tasks.py --check` and `hydrate.contamination` always load `heldout_index.json`.
`test_lora_v05.py` and `test_showdown.py` assert that the v05 training data stays clean and that a leaked prompt is
caught. After changing any item, run `suite.py --out DIR --write-index`; `test_showdown.py` fails while the index
is stale.
