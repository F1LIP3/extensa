#!/usr/bin/env bash
# Extensa v1.0.0 independent verification script (inference is zero-Python;
# Track 3 KLD scoring uses python3 stdlib or NumPy, or pass --skip-kld).
# Reproduces on your own NVIDIA GPU:
#   1. Plain B=1 decode throughput (no drafter, cold prompt)
#   2. Lossless DFlash2 speculative decode speed (T=0.0 greedy + T=0.7 sampled, --spec-relaxed OFF)
#   3. Numerical fidelity (mean/p95/max KLD vs BF16-dense + INT8 KV gold,
#      EXTENSA_DENSE_BF16=1 on Qwen4-35B-A3B-NVFP4; gate <= 0.025)
#   4. 0 MiB idle VRAM under --lazy-start + --idle-sleep and automatic wake on request
set -euo pipefail
export LC_ALL=C

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd -P)

EXTENSA_BIN=""
MODEL_DIR=""
DFLASH_DIR=""
LORA_DIR=""
CTX=131072
KV_MODE="auto"
MAX_TOKENS=256
PORT=18087
IDLE_SLEEP=8
KLD_LIMIT="0.025"
KLD_PROMPT_FILE=""
KLD_QUICK=0
SKIP_KLD=0
SKIP_SLEEP=0
DRY_RUN=0
KEEP_WORKDIR=0
WORK_DIR=""
SERVER_PID=""
PEAK_VRAM_MIB=0
PREFILL_TOKS="n/a"
RECEIPT_ROW=0
BYTES_PER_TOK_GB=""
MEM_BW_GBS=""
KLD_MEAN="n/a"
KLD_P95="n/a"
KLD_MAX="n/a"
NVIDIA_SMI_ARGS=()
if [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then
    NVIDIA_SMI_ARGS=(-i "$CUDA_VISIBLE_DEVICES")
fi

usage() {
    cat <<'HELP'
Usage: ./scripts/reproduce_v1.sh --model <model_dir> [options]

Reproduces Extensa v1.0.0 claims on your local NVIDIA GPU: plain decode,
lossless DFlash2 speedup, KLD vs BF16-dense + INT8 KV gold (EXTENSA_DENSE_BF16=1
on Qwen4-35B-A3B-NVFP4; uses python3 stdlib or NumPy, or pass --skip-kld)
and 0 MiB sleep/wake VRAM release.

Required (unless --dry-run):
  --model DIR              Path to raw Qwen4-35B-A3B-NVFP4 safetensors directory

Options:
  --bin PATH               Path to extensa binary (default: ./build/extensa, ./extensa, or PATH)
  --dflash DIR             Path to DFlash2 drafter directory (enables Track 2)
  --lora DIR               Path to optional PEFT LoRA adapter directory
  --ctx N                  Context length (default: 131072)
  --kv-mode MODE           KV mode for candidate runs: auto|int8|int4 (default: auto)
  --max-tokens N           Decode tokens for speed checks (default: 256)
  --port N                 Local TCP port for sleep/wake test (default: 18087)
  --idle-sleep SEC         Idle-sleep timeout in seconds for Track 4 (default: 8)
  --kld-prompt-file PATH   Custom prompt file for KLD dump-logits
  --kld-quick              Use compact built-in prompt (~200 tok) instead of full KLD gate corpus
  --skip-kld               Skip Track 3 (KLD accuracy check)
  --skip-sleep             Skip Track 4 (0 MiB sleep/wake check)
  --receipt-row            Print one redacted Markdown leaderboard row
  --bytes-per-tok-gb NUM   Optional decode bytes streamed per token (GB) for roofline receipt
  --mem-bw-gbs NUM         Optional advertised GPU memory bandwidth (GB/s) for roofline receipt
  --keep-workdir           Keep temporary logs and logit dumps on exit
  --dry-run                Print exact commands and exit 0 without touching GPU or weights
  --print-receipt-sample   Print a Markdown receipt with unmeasured sample fields and exit
  -h, --help               Show this help text
HELP
}

print_receipt() {
    local model_name=$1 spec_mode=$2 prefill=$3 plain_decode=$4 dflash_decode=$5 accepted=$6
    local dflash_sampled=$7 peak_vram=$8 idle_vram=$9 sleep_vram=${10} gate=${11}
    printf '\n| %-30s | %-74s |\n' "Field" "Result"
    printf '|%s|%s|\n' '--------------------------------' '----------------------------------------------------------------------------'
    printf '| %-30s | %-74s |\n' "GPU / VRAM" "$GPU_LINE"
    printf '| %-30s | %-74s |\n' "CUDA / Driver" "$CUDA_VERSION / $DRIVER_VERSION"
    printf '| %-30s | %-74s |\n' "Extensa / Git SHA" "$EXTENSA_VERSION / $GIT_SHA"
    printf '| %-30s | %-74s |\n' "Model / KV / Speculative" "$model_name / $KV_MODE / $spec_mode"
    printf '| %-30s | %-74s |\n' "Prefill" "$prefill tok/s"
    printf '| %-30s | %-74s |\n' "Decode (B=1)" "$plain_decode tok/s"
    printf '| %-30s | %-74s |\n' "Decode (DFlash2)" "$dflash_decode tok/s"
    printf '| %-30s | %-74s |\n' "Decode (DFlash2 T=0.7)" "$dflash_sampled tok/s"
    printf '| %-30s | %-74s |\n' "Mean accepted tokens/round" "$accepted"
    printf '| %-30s | %-74s |\n' "Peak VRAM" "$peak_vram MiB"
    printf '| %-30s | %-74s |\n' "Lazy-start / idle-sleep VRAM" "$idle_vram / $sleep_vram MiB"
    printf '| %-30s | %-74s |\n' "Parity / gate" "$gate"
    printf '| %-30s | %-74s |\n' "KLD mean / p95 / max" "$KLD_MEAN / $KLD_P95 / $KLD_MAX"
    local bytes_disp=${BYTES_PER_TOK_GB:+${BYTES_PER_TOK_GB} GB/tok}
    local bw_disp=${MEM_BW_GBS:+${MEM_BW_GBS} GB/s}
    bytes_disp=${bytes_disp:-n/a}
    bw_disp=${bw_disp:-n/a}
    printf '| %-30s | %-74s |\n' "Roofline (bytes/tok / mem BW)" "$bytes_disp / $bw_disp"
    if (( RECEIPT_ROW )); then
        printf '\n| %s | %s | %s | %s | %s / %s | %s / %s / %s | %s |\n' \
            "$GPU_LINE" "$EXTENSA_VERSION" "$plain_decode" "$dflash_sampled" \
            "$bytes_disp" "$bw_disp" "$KLD_MEAN" "$KLD_P95" "$KLD_MAX" "$sleep_vram"
    fi
}

json_number() {
    local key=$1
    sed -n "s/.*\"${key}\":[[:space:]]*\\([-+0-9.eE]*\\).*/\\1/p" <<< "$KLD_JSON" | head -n 1
}

# Sample this Extensa process's peak VRAM while a benchmark command runs.
run_capture() {
    local stdout_path=$1 stderr_path=$2
    shift 2
    local child_pid current_vram
    "$@" > "$stdout_path" 2> "$stderr_path" &
    child_pid=$!
    while kill -0 "$child_pid" 2>/dev/null; do
        if (( NVIDIA_SMI_AVAILABLE )); then
            current_vram=$(pid_vram_mib "$child_pid")
            (( current_vram > PEAK_VRAM_MIB )) && PEAK_VRAM_MIB=$current_vram
        fi
        sleep 0.2
    done
    wait "$child_pid"
}

die() {
    printf 'reproduce_v1: error: %s\n' "$*" >&2
    exit 1
}

note() {
    printf '[reproduce_v1] %s\n' "$*"
}

need_cmd() {
    command -v "$1" >/dev/null 2>&1 || die "missing required command: $1"
}

cleanup() {
    if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
    if [[ -n "$WORK_DIR" && -d "$WORK_DIR" ]]; then
        if (( KEEP_WORKDIR )); then
            note "kept workdir: $WORK_DIR"
        else
            rm -rf "$WORK_DIR"
        fi
    fi
}
trap cleanup EXIT

while (( $# > 0 )); do
    case "$1" in
        --bin)             [[ $# -ge 2 ]] || die "--bin requires a value"; EXTENSA_BIN=$2; shift 2 ;;
        --model)           [[ $# -ge 2 ]] || die "--model requires a value"; MODEL_DIR=$2; shift 2 ;;
        --dflash)          [[ $# -ge 2 ]] || die "--dflash requires a value"; DFLASH_DIR=$2; shift 2 ;;
        --lora)            [[ $# -ge 2 ]] || die "--lora requires a value"; LORA_DIR=$2; shift 2 ;;
        --ctx)             [[ $# -ge 2 ]] || die "--ctx requires a value"; CTX=$2; shift 2 ;;
        --kv-mode)         [[ $# -ge 2 ]] || die "--kv-mode requires a value"; KV_MODE=$2; shift 2 ;;
        --max-tokens)      [[ $# -ge 2 ]] || die "--max-tokens requires a value"; MAX_TOKENS=$2; shift 2 ;;
        --port)            [[ $# -ge 2 ]] || die "--port requires a value"; PORT=$2; shift 2 ;;
        --idle-sleep)      [[ $# -ge 2 ]] || die "--idle-sleep requires a value"; IDLE_SLEEP=$2; shift 2 ;;
        --kld-prompt-file) [[ $# -ge 2 ]] || die "--kld-prompt-file requires a value"; KLD_PROMPT_FILE=$2; shift 2 ;;
        --kld-quick)       KLD_QUICK=1; shift ;;
        --skip-kld)        SKIP_KLD=1; shift ;;
        --skip-sleep)      SKIP_SLEEP=1; shift ;;
        --receipt-row)      RECEIPT_ROW=1; shift ;;
        --bytes-per-tok-gb) [[ $# -ge 2 ]] || die "--bytes-per-tok-gb requires a value"; BYTES_PER_TOK_GB=$2; shift 2 ;;
        --mem-bw-gbs)       [[ $# -ge 2 ]] || die "--mem-bw-gbs requires a value"; MEM_BW_GBS=$2; shift 2 ;;
        --keep-workdir)     KEEP_WORKDIR=1; shift ;;
        --dry-run)         DRY_RUN=1; shift ;;
        --print-receipt-sample) DRY_RUN=1; shift ;;
        -h|--help)         usage; exit 0 ;;
        *)                 die "unknown argument: $1 (try --help)" ;;
    esac
done

case "$KV_MODE" in
    auto|int8|int4) ;;
    *) die "invalid --kv-mode '$KV_MODE' (expected auto, int8, or int4)" ;;
esac

for num_name in CTX MAX_TOKENS PORT IDLE_SLEEP; do
    num_val=${!num_name}
    [[ "$num_val" =~ ^[0-9]+$ ]] && (( num_val > 0 )) || die "$num_name must be a positive integer"
done
for flt_name in BYTES_PER_TOK_GB MEM_BW_GBS; do
    flt_val=${!flt_name}
    if [[ -n "$flt_val" ]]; then
        [[ "$flt_val" =~ ^[0-9]+([.][0-9]+)?$ ]] || die "$flt_name must be a positive number"
    fi
done

# Auto-locate binary if not explicitly provided.
if [[ -z "$EXTENSA_BIN" ]]; then
    if [[ -x "$REPO_ROOT/build/extensa" ]]; then
        EXTENSA_BIN="$REPO_ROOT/build/extensa"
    elif [[ -x "$REPO_ROOT/extensa" ]]; then
        EXTENSA_BIN="$REPO_ROOT/extensa"
    elif command -v extensa >/dev/null 2>&1; then
        EXTENSA_BIN=$(command -v extensa)
    elif (( DRY_RUN )); then
        EXTENSA_BIN="./extensa"
    else
        die "could not find extensa binary; pass --bin PATH"
    fi
fi

if (( DRY_RUN )); then
    [[ -n "$MODEL_DIR" ]] || MODEL_DIR="MODEL_DIR"
else
    [[ -n "$MODEL_DIR" ]] || die "--model DIR is required (or pass --dry-run)"
    [[ -x "$EXTENSA_BIN" ]] || die "extensa binary is not executable: $EXTENSA_BIN"
    [[ -d "$MODEL_DIR" ]] || die "model directory not found: $MODEL_DIR"
    if [[ -n "$DFLASH_DIR" && ! -d "$DFLASH_DIR" ]]; then
        die "dflash directory not found: $DFLASH_DIR"
    fi
    if [[ -n "$LORA_DIR" && ! -d "$LORA_DIR" ]]; then
        die "lora directory not found: $LORA_DIR"
    fi
    for tool in awk curl date grep head mktemp sed wc; do
        need_cmd "$tool"
    done
fi

MODEL_NAME=${MODEL_DIR%/}
MODEL_NAME=${MODEL_NAME##*/}
GPU_LINE="unavailable (nvidia-smi not found)"
CUDA_VERSION="n/a"
DRIVER_VERSION="n/a"
NVIDIA_SMI_AVAILABLE=0
if (( DRY_RUN )); then
    GPU_LINE="not queried (dry-run)"
elif command -v nvidia-smi >/dev/null 2>&1; then
    GPU_META=$(nvidia-smi "${NVIDIA_SMI_ARGS[@]}" --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null | head -n 1 || true)
    if [[ -n "$GPU_META" ]]; then
        NVIDIA_SMI_AVAILABLE=1
        GPU_NAME=$(awk -F',' '{gsub(/^[[:space:]]+|[[:space:]]+$/, "", $1); print $1}' <<< "$GPU_META")
        GPU_VRAM=$(awk -F',' '{gsub(/^[[:space:]]+|[[:space:]]+$/, "", $2); print $2}' <<< "$GPU_META")
        DRIVER_VERSION=$(awk -F',' '{gsub(/^[[:space:]]+|[[:space:]]+$/, "", $3); print $3}' <<< "$GPU_META")
        GPU_LINE="$GPU_NAME / $GPU_VRAM"
        CUDA_VERSION=$(nvidia-smi "${NVIDIA_SMI_ARGS[@]}" 2>/dev/null | sed -n \
            -e 's/.*CUDA Version: \([^, ]*\).*/\1/p' \
            -e 's/.*CUDA UMD Version: \([^, ]*\).*/\1/p' | head -n 1 || true)
        [[ -n "$CUDA_VERSION" ]] || CUDA_VERSION="n/a"
    fi
fi
GIT_SHA=$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || printf 'n/a')
if (( DRY_RUN )); then
    EXTENSA_VERSION="not captured (dry-run)"
else
    EXTENSA_VERSION=$("$EXTENSA_BIN" --version 2>/dev/null | head -n 1 || printf 'unknown')
fi

LORA_ARGS=()
if [[ -n "$LORA_DIR" ]]; then
    LORA_ARGS=(--lora "$LORA_DIR")
fi

DFLASH_ARGS=()
if [[ -n "$DFLASH_DIR" ]]; then
    DFLASH_ARGS=(--dflash "$DFLASH_DIR")
fi

# Format a command array cleanly for dry-run / logging.
fmt_cmd() {
    local out="" arg
    for arg in "$@"; do
        if (( DRY_RUN )); then
            if [[ "$arg" == "$REPO_ROOT" ]]; then
                arg="."
            elif [[ "$arg" == "$REPO_ROOT"/* ]]; then
                arg="./${arg#"$REPO_ROOT"/}"
            fi
        fi
        out+=$(printf '%q ' "$arg")
    done
    printf '%s\n' "${out% }"
}

# Extract decode tok/s from an extensa generate stderr log (POSIX awk).
parse_decode_toks() {
    local logfile=$1
    awk '
        /\[extensa\] decode:/ {
            if (match($0, /\([0-9]+(\.[0-9]+)? tok\/s/)) {
                s = substr($0, RSTART + 1, RLENGTH - 1)
                sub(/ tok\/s$/, "", s)
                val = s
            }
        }
        END { print (val != "" ? val : "n/a") }
    ' "$logfile"
}

# Extract prefill tok/s from an extensa generate stderr log.
parse_prefill_toks() {
    local logfile=$1
    awk '
        /\[extensa\] prefill:/ {
            if (match($0, /\([0-9]+(\.[0-9]+)? tok\/s/)) {
                s = substr($0, RSTART + 1, RLENGTH - 1)
                sub(/ tok\/s$/, "", s)
                val = s
            }
        }
        END { print (val != "" ? val : "n/a") }
    ' "$logfile"
}

# Extract dflash2 tok/round and acceptance % from stderr log.
parse_dflash_stats() {
    local logfile=$1
    awk '
        /\[extensa\] decode:/ {
            if (match($0, /dflash2=[0-9]+(\.[0-9]+)? tok\/round \(accept [0-9]+(\.[0-9]+)?%/)) {
                val = substr($0, RSTART, RLENGTH) ")"
            }
        }
        END { print (val != "" ? val : "n/a") }
    ' "$logfile"
}

# Return the mean accepted tokens per speculative round from a decode log.
parse_mean_accepted() {
    local logfile=$1
    awk '
        /\[extensa\] decode:/ {
            if (match($0, /dflash2=[0-9]+(\.[0-9]+)? tok\/round/)) {
                val = substr($0, RSTART + 8, RLENGTH - 18)
            }
        }
        END { print (val != "" ? val : "n/a") }
    ' "$logfile"
}

# Query VRAM MiB currently held by one compute PID via nvidia-smi.
pid_vram_mib() {
    local pid=$1
    local out
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        printf 'n/a\n'
        return 0
    fi
    out=$(nvidia-smi "${NVIDIA_SMI_ARGS[@]}" --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits 2>/dev/null || true)
    awk -F',' -v p="$pid" '
        {
            gsub(/[[:space:]]/, "", $1)
            gsub(/[[:space:]]/, "", $2)
            if ($1 == p && $2 ~ /^[0-9]+$/) sum += $2
        }
        END { print (sum + 0) }
    ' <<< "$out"
}

# Wait until /health matches a regex or timeout elapses.
wait_health_pattern() {
    local url=$1 pattern=$2 timeout_s=$3
    local deadline body
    deadline=$(( $(date +%s) + timeout_s ))
    while (( $(date +%s) <= deadline )); do
        if [[ -n "$SERVER_PID" ]] && ! kill -0 "$SERVER_PID" 2>/dev/null; then
            return 2
        fi
        body=$(curl -fsS --max-time 2 "$url" 2>/dev/null || true)
        if [[ -n "$body" ]] && grep -Eq "$pattern" <<< "$body"; then
            printf '%s\n' "$body"
            return 0
        fi
        sleep 1
    done
    return 1
}

# Evaluate KLD between headerless float32 gold and candidate dumps.
evaluate_kld() {
    local gold=$1 cand=$2
    local eval_py="$REPO_ROOT/tools/eval_kld.py"

    if command -v python3 >/dev/null 2>&1 && python3 -c 'import numpy' >/dev/null 2>&1; then
        if [[ -f "$eval_py" ]]; then
            python3 "$eval_py" "$gold" "$cand" --limit "$KLD_LIMIT"
            return $?
        fi
        python3 - "$gold" "$cand" "$KLD_LIMIT" <<'PYEOF'
import json, math, sys
import numpy as np

gold_p, cand_p, limit = sys.argv[1], sys.argv[2], float(sys.argv[3])
vocab = 248320
row_bytes = 4 * vocab
with open(gold_p, "rb") as fg, open(cand_p, "rb") as fc:
    fg.seek(0, 2); sg = fg.tell(); fg.seek(0)
    fc.seek(0, 2); sc = fc.tell(); fc.seek(0)
    if sg == 0 or sg != sc or sg % row_bytes != 0:
        raise SystemExit(f"size mismatch: gold={sg} cand={sc}")
    n_rows = sg // row_bytes
    kls = []
    top1 = top5 = 0
    for _ in range(n_rows):
        p = np.fromfile(fg, dtype="=f4", count=vocab).astype(np.float64)
        q = np.fromfile(fc, dtype="=f4", count=vocab).astype(np.float64)
        w = int(p.argmax())
        rank = int(np.count_nonzero(q > q[w]) + np.count_nonzero(q[:w] == q[w]))
        top1 += int(rank == 0)
        top5 += int(rank < 5)
        p -= p.max()
        q -= q.max()
        prob = np.exp(p)
        z = float(prob.sum())
        kl = float((prob * (p - q)).sum() / z + (math.log(float(np.exp(q).sum())) - math.log(z)))
        kls.append(max(0.0, kl))
arr = np.array(kls)
res = {
    "rows": n_rows,
    "vocab": vocab,
    "kld": float(arr.mean()),
    "p95": float(np.percentile(arr, 95)),
    "max": float(arr.max()),
    "top1_pct": 100.0 * top1 / n_rows,
    "top5_pct": 100.0 * top5 / n_rows,
    "limit": limit,
}
print(json.dumps(res))
sys.exit(int(res["kld"] > limit))
PYEOF
        return $?
    fi

    if command -v python3 >/dev/null 2>&1; then
        note "numpy not found; using pure-stdlib python3 KLD evaluator (slower on large dumps)"
        python3 - "$gold" "$cand" "$KLD_LIMIT" <<'PYEOF'
import array, json, math, os, sys

gold_p, cand_p, limit = sys.argv[1], sys.argv[2], float(sys.argv[3])
vocab = 248320
row_bytes = 4 * vocab
sg, sc = os.path.getsize(gold_p), os.path.getsize(cand_p)
if sg == 0 or sg != sc or sg % row_bytes != 0:
    raise SystemExit(f"size mismatch: gold={sg} cand={sc}")
n_rows = sg // row_bytes
kls = []
top1 = top5 = 0
with open(gold_p, "rb") as fg, open(cand_p, "rb") as fc:
    for _ in range(n_rows):
        p = array.array("f"); p.frombytes(fg.read(row_bytes))
        q = array.array("f"); q.frombytes(fc.read(row_bytes))
        if sys.byteorder != "little":
            p.byteswap(); q.byteswap()
        pmax = max(p); qmax = max(q)
        w = p.index(pmax)
        qw = q[w]
        rank = 0
        for idx, qv in enumerate(q):
            if qv > qw or (idx < w and qv == qw):
                rank += 1
        if rank == 0:
            top1 += 1
        if rank < 5:
            top5 += 1
        z_p = 0.0; z_q = 0.0; dot = 0.0
        for pv, qv in zip(p, q):
            dp = pv - pmax
            dq = qv - qmax
            ep = math.exp(dp)
            z_p += ep
            z_q += math.exp(dq)
            dot += ep * (dp - dq)
        kl = dot / z_p + (math.log(z_q) - math.log(z_p))
        kls.append(max(0.0, kl))
kls_sorted = sorted(kls)
pos = 0.95 * (len(kls_sorted) - 1)
lo = int(math.floor(pos)); hi = int(math.ceil(pos))
p95 = kls_sorted[lo] + (pos - lo) * (kls_sorted[hi] - kls_sorted[lo])
res = {
    "rows": n_rows,
    "vocab": vocab,
    "kld": sum(kls) / n_rows,
    "p95": p95,
    "max": kls_sorted[-1],
    "top1_pct": 100.0 * top1 / n_rows,
    "top5_pct": 100.0 * top5 / n_rows,
    "limit": limit,
}
print(json.dumps(res))
sys.exit(int(res["kld"] > limit))
PYEOF
        return $?
    fi

    # Without python3, numeric KLD cannot be verified; never report a false PASS.
    local sg sc
    sg=$(wc -c < "$gold")
    sc=$(wc -c < "$cand")
    if (( sg == 0 || sg != sc || sg % 993280 != 0 )); then
        printf '{"error":"dump size mismatch","gold_bytes":%s,"cand_bytes":%s}\n' "$sg" "$sc"
        return 1
    fi
    printf '{"error":"python3 required for KLD scoring (install python3 or pass --skip-kld)","rows":%d,"gold_bytes":%s,"cand_bytes":%s}\n' \
        "$(( sg / 993280 ))" "$sg" "$sc"
    return 2
}

# Prepare workdir and deterministic prompts.
if (( ! DRY_RUN )); then
    WORK_DIR=$(mktemp -d "${TMPDIR:-/tmp}/extensa-repro.XXXXXXXX")
    SPEED_PROMPT="$WORK_DIR/speed_prompt.txt"
    cat > "$SPEED_PROMPT" <<'PROMPT'
Write a clean C++20 lock-free single-producer single-consumer ring buffer using acquire-release atomics. Enforce a power-of-two capacity at compile time, separate head and tail onto distinct 64-byte cache lines, implement try_push and try_pop, and briefly explain why each memory ordering is sufficient.
PROMPT

    if [[ -n "$KLD_PROMPT_FILE" ]]; then
        [[ -f "$KLD_PROMPT_FILE" ]] || die "KLD prompt file not found: $KLD_PROMPT_FILE"
        KLD_INPUT="$KLD_PROMPT_FILE"
    elif (( ! KLD_QUICK )) && [[ -f "$REPO_ROOT/tools/suites/kld_gate_corpus.txt" ]]; then
        KLD_INPUT="$REPO_ROOT/tools/suites/kld_gate_corpus.txt"
    else
        KLD_INPUT="$WORK_DIR/kld_quick_prompt.txt"
        cat > "$KLD_INPUT" <<'KLDPROMPT'
### Systems C++20
Write a small fixed-capacity SPSC ring buffer in C++20 with acquire-release atomics and no heap allocations. Explain why relaxed loads of the owned index are safe and why acquire-release pairs prevent tearing on weakly ordered CPUs.

### SQL Windowing
Given job_runs(id bigint, queue text, status text, started_at timestamptz, finished_at timestamptz), compute each queue's p95 runtime over the last 24 hours and its longest consecutive failure streak using standard PostgreSQL CTEs and window functions.
KLDPROMPT
    fi
else
    SPEED_PROMPT="<WORKDIR>/speed_prompt.txt"
    if [[ -n "$KLD_PROMPT_FILE" ]]; then
        KLD_INPUT="$KLD_PROMPT_FILE"
    elif (( ! KLD_QUICK )) && [[ -f "$REPO_ROOT/tools/suites/kld_gate_corpus.txt" ]]; then
        KLD_INPUT="$REPO_ROOT/tools/suites/kld_gate_corpus.txt"
    else
        KLD_INPUT="<WORKDIR>/kld_quick_prompt.txt"
    fi
fi

# Build exact commands for every track.
CMD_PLAIN=(
    "$EXTENSA_BIN" generate "$MODEL_DIR"
    "${LORA_ARGS[@]+"${LORA_ARGS[@]}"}"
    --prompt-file "$SPEED_PROMPT"
    --ctx "$CTX" --kv-mode "$KV_MODE"
    --effort off --temp 0.0 --max-tokens "$MAX_TOKENS" --seed 42
    --prefix-cache-disk-mib 0
)

CMD_DFLASH_GREEDY=(
    "$EXTENSA_BIN" generate "$MODEL_DIR"
    "${LORA_ARGS[@]+"${LORA_ARGS[@]}"}"
    "${DFLASH_ARGS[@]+"${DFLASH_ARGS[@]}"}"
    --prompt-file "$SPEED_PROMPT"
    --ctx "$CTX" --kv-mode "$KV_MODE"
    --effort off --temp 0.0 --max-tokens "$MAX_TOKENS" --seed 42
    --prefix-cache-disk-mib 0
)

CMD_DFLASH_SAMPLED=(
    "$EXTENSA_BIN" generate "$MODEL_DIR"
    "${LORA_ARGS[@]+"${LORA_ARGS[@]}"}"
    "${DFLASH_ARGS[@]+"${DFLASH_ARGS[@]}"}"
    --prompt-file "$SPEED_PROMPT"
    --ctx "$CTX" --kv-mode "$KV_MODE"
    --effort off --temp 0.7 --max-tokens "$MAX_TOKENS" --seed 42
    --prefix-cache-disk-mib 0
)

CMD_KLD_GOLD=(
    "$EXTENSA_BIN" dump-logits "$MODEL_DIR"
    "${LORA_ARGS[@]+"${LORA_ARGS[@]}"}"
    --prompt-file "$KLD_INPUT"
    --kv-mode int8
    --out "${WORK_DIR:-<WORKDIR>}/gold.f32"
)

CMD_KLD_CAND=(
    "$EXTENSA_BIN" dump-logits "$MODEL_DIR"
    "${LORA_ARGS[@]+"${LORA_ARGS[@]}"}"
    --prompt-file "$KLD_INPUT"
    --kv-mode "$KV_MODE"
    --out "${WORK_DIR:-<WORKDIR>}/cand.f32"
)

CMD_SERVE=(
    "$EXTENSA_BIN" serve "$MODEL_DIR"
    "${LORA_ARGS[@]+"${LORA_ARGS[@]}"}"
    "${DFLASH_ARGS[@]+"${DFLASH_ARGS[@]}"}"
    --host 127.0.0.1 --port "$PORT"
    --ctx "$CTX" --kv-mode "$KV_MODE"
    --lazy-start --idle-sleep "$IDLE_SLEEP"
    --prefix-cache-disk-mib 0
)

if (( DRY_RUN )); then
    printf '=== Extensa v1.0.0 Reproduce Plan (--dry-run) ===\n'
    printf 'Track 0 (doctor):         %s\n' "$(fmt_cmd "$EXTENSA_BIN" doctor)"
    printf 'Track 1 (plain B=1):      EXTENSA_SUFFIX_CACHE=0 %s\n' "$(fmt_cmd "${CMD_PLAIN[@]}")"
    if [[ -n "$DFLASH_DIR" ]]; then
        printf 'Track 2a (dflash T=0.0):  EXTENSA_SUFFIX_CACHE=0 %s\n' "$(fmt_cmd "${CMD_DFLASH_GREEDY[@]}")"
        printf 'Track 2b (dflash T=0.7):  EXTENSA_SUFFIX_CACHE=0 %s\n' "$(fmt_cmd "${CMD_DFLASH_SAMPLED[@]}")"
    else
        printf 'Track 2 (dflash):         SKIPPED (pass --dflash DIR to enable)\n'
    fi
    if (( ! SKIP_KLD )); then
        printf 'Track 3a (KLD gold):      EXTENSA_DENSE_BF16=1 %s\n' "$(fmt_cmd "${CMD_KLD_GOLD[@]}")"
        printf 'Track 3b (KLD cand):      %s\n' "$(fmt_cmd "${CMD_KLD_CAND[@]}")"
        printf 'Track 3c (KLD gate):      mean KLD <= %s (tools/eval_kld.py or inline evaluator)\n' "$KLD_LIMIT"
    else
        printf 'Track 3 (KLD):            SKIPPED (--skip-kld)\n'
    fi
    if (( ! SKIP_SLEEP )); then
        printf 'Track 4 (sleep/wake):     %s\n' "$(fmt_cmd "${CMD_SERVE[@]}")"
        printf '                          check 0 MiB before 1st POST -> wake -> sleep (%ss) -> 0 MiB -> auto-wake\n' "$IDLE_SLEEP"
    else
        printf 'Track 4 (sleep/wake):     SKIPPED (--skip-sleep)\n'
    fi
    DFLASH_SAMPLED_TOKS="not measured"
    print_receipt "$MODEL_NAME" \
        "$([[ -n "$DFLASH_DIR" ]] && printf 'DFlash2; Suffix Cache off' || printf 'off; Suffix Cache off')" \
        "not measured" "not measured" "not measured" "not measured" "not measured" \
        "not measured" "not measured" "not measured" "NOT RUN (dry-run)"
    exit 0
fi

# ---------------------------------------------------------------------------
# Track 0: System & GPU snapshot
# ---------------------------------------------------------------------------
note "=== Track 0: System & GPU Snapshot ==="
"$EXTENSA_BIN" doctor || true
note "GPU snapshot: $GPU_LINE (CUDA $CUDA_VERSION, driver $DRIVER_VERSION)"

# ---------------------------------------------------------------------------
# Track 1: Plain B=1 decode (no drafter, cold)
# ---------------------------------------------------------------------------
note "=== Track 1: Plain B=1 Decode (no drafter, cold, T=0.0) ==="
PLAIN_LOG="$WORK_DIR/track1_plain.stderr"
run_capture "$WORK_DIR/track1_plain.stdout" "$PLAIN_LOG" env EXTENSA_SUFFIX_CACHE=0 "${CMD_PLAIN[@]}"
PREFILL_TOKS=$(parse_prefill_toks "$PLAIN_LOG")
PLAIN_TOKS=$(parse_decode_toks "$PLAIN_LOG")
note "plain B=1 decode: ${PLAIN_TOKS} tok/s"

# ---------------------------------------------------------------------------
# Track 2: Lossless DFlash2 decode (greedy T=0.0 & sampled T=0.7)
# ---------------------------------------------------------------------------
DFLASH_GREEDY_TOKS="skipped"
DFLASH_GREEDY_STATS="skipped"
DFLASH_SAMPLED_TOKS="skipped"
DFLASH_SAMPLED_STATS="skipped"
DFLASH_SPEEDUP="n/a"

if [[ -n "$DFLASH_DIR" ]]; then
    note "=== Track 2: Lossless DFlash2 Decode (--spec-relaxed OFF, cold) ==="
    DF_G_LOG="$WORK_DIR/track2_dflash_greedy.stderr"
    run_capture "$WORK_DIR/track2_dflash_greedy.stdout" "$DF_G_LOG" env EXTENSA_SUFFIX_CACHE=0 "${CMD_DFLASH_GREEDY[@]}"
    DFLASH_GREEDY_TOKS=$(parse_decode_toks "$DF_G_LOG")
    DFLASH_GREEDY_STATS=$(parse_dflash_stats "$DF_G_LOG")
    note "dflash2 greedy  (T=0.0): ${DFLASH_GREEDY_TOKS} tok/s (${DFLASH_GREEDY_STATS})"

    DF_S_LOG="$WORK_DIR/track2_dflash_sampled.stderr"
    run_capture "$WORK_DIR/track2_dflash_sampled.stdout" "$DF_S_LOG" env EXTENSA_SUFFIX_CACHE=0 "${CMD_DFLASH_SAMPLED[@]}"
    DFLASH_SAMPLED_TOKS=$(parse_decode_toks "$DF_S_LOG")
    DFLASH_SAMPLED_STATS=$(parse_dflash_stats "$DF_S_LOG")
    note "dflash2 sampled (T=0.7): ${DFLASH_SAMPLED_TOKS} tok/s (${DFLASH_SAMPLED_STATS})"
    [[ "$PREFILL_TOKS" != "n/a" ]] || PREFILL_TOKS=$(parse_prefill_toks "$DF_G_LOG")

    DFLASH_SPEEDUP=$(awk -v a="$PLAIN_TOKS" -v b="$DFLASH_GREEDY_TOKS" '
        BEGIN {
            if (a + 0 > 0 && b + 0 > 0) printf "%.2fx", b / a
            else print "n/a"
        }
    ')
else
    note "=== Track 2: DFlash2 Decode SKIPPED (pass --dflash DIR to enable) ==="
fi

# ---------------------------------------------------------------------------
# Track 3: Numerical Fidelity (KLD vs BF16-dense + INT8 KV gold)
# ---------------------------------------------------------------------------
KLD_STATUS="skipped"
KLD_JSON=""
OVERALL_FAIL=0

if (( ! SKIP_KLD )); then
    note "=== Track 3: KLD Fidelity vs BF16-dense + INT8 KV Gold (gate <= ${KLD_LIMIT}) ==="
    if ! command -v python3 >/dev/null 2>&1; then
        KLD_STATUS="UNVERIFIED (python3 required)"
        KLD_JSON='{"error":"python3 required for KLD scoring; install python3 or pass --skip-kld"}'
        OVERALL_FAIL=1
        note "KLD result ($KLD_STATUS): $KLD_JSON"
    else
        note "dumping BF16-dense + INT8 KV gold logits (EXTENSA_DENSE_BF16=1 on Qwen4-35B-A3B-NVFP4) from: $KLD_INPUT"
        note "Both gold and candidate use the optional --lora adapter when supplied; this measures the engine quantization delta, not LoRA policy KL."
        EXTENSA_DENSE_BF16=1 "${CMD_KLD_GOLD[@]}" 2> "$WORK_DIR/track3_gold.stderr"
        note "dumping candidate logits (--kv-mode ${KV_MODE})..."
        "${CMD_KLD_CAND[@]}" 2> "$WORK_DIR/track3_cand.stderr"

        if KLD_JSON=$(evaluate_kld "$WORK_DIR/gold.f32" "$WORK_DIR/cand.f32"); then
            KLD_STATUS="PASS"
        else
            KLD_STATUS="FAIL"
            OVERALL_FAIL=1
        fi
        KLD_MEAN=$(json_number kld)
        KLD_P95=$(json_number p95)
        KLD_MAX=$(json_number max)
        [[ -n "$KLD_MEAN" ]] || KLD_MEAN="n/a"
        [[ -n "$KLD_P95" ]] || KLD_P95="n/a"
        [[ -n "$KLD_MAX" ]] || KLD_MAX="n/a"
        note "KLD result ($KLD_STATUS): $KLD_JSON"
    fi
else
    note "=== Track 3: KLD Fidelity SKIPPED (--skip-kld) ==="
fi

# ---------------------------------------------------------------------------
# Track 4: 0 MiB Idle-Sleep & Auto-Wake Proof
# ---------------------------------------------------------------------------
SLEEP_STATUS="skipped"
VRAM_LAZY="n/a"
VRAM_AWAKE="n/a"
VRAM_ASLEEP="n/a"
WAKE_SECS="n/a"

if (( ! SKIP_SLEEP )); then
    note "=== Track 4: 0 MiB Idle-Sleep & Auto-Wake (--lazy-start --idle-sleep ${IDLE_SLEEP}) ==="
    SRV_LOG="$WORK_DIR/track4_serve.stderr"
    BASE_URL="http://127.0.0.1:${PORT}"

    "${CMD_SERVE[@]}" > "$WORK_DIR/track4_serve.stdout" 2> "$SRV_LOG" &
    SERVER_PID=$!

    if ! wait_health_pattern "${BASE_URL}/health" '"sleeping"[[:space:]]*:[[:space:]]*true' 30 >/dev/null; then
        die "server did not enter lazy-start ready state on ${BASE_URL} (see $SRV_LOG)"
    fi
    VRAM_LAZY=$(pid_vram_mib "$SERVER_PID")
    if (( NVIDIA_SMI_AVAILABLE )); then
        (( VRAM_LAZY > PEAK_VRAM_MIB )) && PEAK_VRAM_MIB=$VRAM_LAZY
    fi
    note "lazy-start VRAM before first request: ${VRAM_LAZY} MiB"

    REQ_BODY='{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":16,"temperature":0.0,"reasoning_effort":"off"}'
    RESP1=$(curl -fsS --max-time 300 -H 'Content-Type: application/json' -d "$REQ_BODY" "${BASE_URL}/v1/chat/completions")
    grep -q '"choices"' <<< "$RESP1" || die "first chat completion response missing choices"
    VRAM_AWAKE=$(pid_vram_mib "$SERVER_PID")
    if (( NVIDIA_SMI_AVAILABLE )); then
        (( VRAM_AWAKE > PEAK_VRAM_MIB )) && PEAK_VRAM_MIB=$VRAM_AWAKE
    fi
    note "awake VRAM after first request: ${VRAM_AWAKE} MiB"

    note "waiting for --idle-sleep ${IDLE_SLEEP}s..."
    if ! wait_health_pattern "${BASE_URL}/health" '"sleeping"[[:space:]]*:[[:space:]]*true' $(( IDLE_SLEEP + 60 )) >/dev/null; then
        die "server did not enter idle-sleep within $(( IDLE_SLEEP + 60 ))s"
    fi
    sleep 1
    VRAM_ASLEEP=$(pid_vram_mib "$SERVER_PID")
    note "idle-sleep VRAM released: ${VRAM_ASLEEP} MiB"

    T_WAKE0=$(date +%s)
    RESP2=$(curl -fsS --max-time 300 -H 'Content-Type: application/json' -d "$REQ_BODY" "${BASE_URL}/v1/chat/completions")
    T_WAKE1=$(date +%s)
    grep -q '"choices"' <<< "$RESP2" || die "post-sleep wake chat completion missing choices"
    WAKE_SECS=$(( T_WAKE1 - T_WAKE0 ))
    note "auto-wake succeeded in ~${WAKE_SECS}s"

    if (( NVIDIA_SMI_AVAILABLE )); then
        if (( VRAM_LAZY == 0 && VRAM_AWAKE > 0 && VRAM_ASLEEP == 0 )); then
            SLEEP_STATUS="PASS"
        else
            SLEEP_STATUS="FAIL"
            OVERALL_FAIL=1
        fi
    else
        SLEEP_STATUS="UNVERIFIED (nvidia-smi unavailable)"
    fi

    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
else
    note "=== Track 4: 0 MiB Sleep/Wake SKIPPED (--skip-sleep) ==="
fi

# ---------------------------------------------------------------------------
# Summary Receipt
# ---------------------------------------------------------------------------
printf '\n================ Extensa v1.0.0 Verification Receipt ================\n'
printf 'GPU:                     %s\n' "$GPU_LINE"
printf 'Binary:                  %s\n' "$EXTENSA_BIN"
printf 'Context / KV mode:       ctx=%s, kv_mode=%s\n' "$CTX" "$KV_MODE"
printf 'Plain B=1 decode:        %s tok/s (T=0.0, cold, no drafter)\n' "$PLAIN_TOKS"
printf 'DFlash2 greedy  (T=0.0): %s tok/s (%s, speedup %s)\n' "$DFLASH_GREEDY_TOKS" "$DFLASH_GREEDY_STATS" "$DFLASH_SPEEDUP"
printf 'DFlash2 sampled (T=0.7): %s tok/s (%s)\n' "$DFLASH_SAMPLED_TOKS" "$DFLASH_SAMPLED_STATS"
printf 'KLD vs BF16-dense + INT8 KV gold: %s %s\n' "$KLD_STATUS" "$KLD_JSON"
printf 'Sleep/Wake VRAM proof:   %s (lazy=%s MiB, awake=%s MiB, asleep=%s MiB, wake~%ss)\n' \
    "$SLEEP_STATUS" "$VRAM_LAZY" "$VRAM_AWAKE" "$VRAM_ASLEEP" "$WAKE_SECS"
printf '=====================================================================\n'

if (( NVIDIA_SMI_AVAILABLE )); then
    PEAK_RECEIPT=$PEAK_VRAM_MIB
    IDLE_RECEIPT=$VRAM_LAZY
    SLEEP_RECEIPT=$VRAM_ASLEEP
else
    PEAK_RECEIPT="n/a"
    IDLE_RECEIPT="n/a"
    SLEEP_RECEIPT="n/a"
fi
if [[ -n "$DFLASH_DIR" ]]; then
    SPEC_MODE="DFlash2; Suffix Cache off"
    ACCEPTED=$(parse_mean_accepted "$DF_G_LOG")
else
    SPEC_MODE="off; Suffix Cache off"
    ACCEPTED="n/a"
fi
[[ "$DFLASH_GREEDY_TOKS" != "skipped" ]] || DFLASH_GREEDY_TOKS="n/a"
GATE_STATUS="KLD $KLD_STATUS; sleep/wake $SLEEP_STATUS"
print_receipt "$MODEL_NAME" "$SPEC_MODE" "$PREFILL_TOKS" "$PLAIN_TOKS" \
    "$DFLASH_GREEDY_TOKS" "$ACCEPTED" "$DFLASH_SAMPLED_TOKS" "$PEAK_RECEIPT" \
    "$IDLE_RECEIPT" "$SLEEP_RECEIPT" "$GATE_STATUS"

exit "$OVERALL_FAIL"
