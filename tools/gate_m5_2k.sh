#!/usr/bin/env bash
# Reusable M1 2K Long-Context Precision Gate for Mistral 5 Nano (RTX 5090).
#
# Runs dump-logits on real2200.ids (rows 1950..2199, ctx=4096, --no-mtp) and scores
# against a persisted reference .f32 (GOLD2K) and same-binary native+bf16kv.
#
# Usage:
#   MODEL=/path/to/model GOLD2K=/path/to/m5-long-gold.f32 IDS2K=/path/to/real2200.ids bash tools/gate_m5_2k.sh
#   CHECK_DP4A1=1 bash tools/gate_m5_2k.sh    # Also gate EXTENSA_Q6_DP4A=1 (~77s)
#   bash tools/gate_m5_2k.sh --full           # Full 2x2 + KEEP_BF16 + mxfp8 ablation (~3 min)
#
# Usage from an outer runner that already holds GPU_LOCK:
#   EXTENSA_BIN=./build/extensa SKIP_LOCK=1 bash tools/gate_m5_2k.sh
#
# Environment overrides:
#   EXTENSA_BIN / BIN       Path to extensa binary (default: <repo>/build/extensa)
#   MODEL                   Path to model dir (required; default placeholder: /path/to/model)
#   GOLD2K                  Path to 2K reference .f32 (default placeholder: /path/to/m5-long-gold.f32)
#   IDS2K                   Path to 2200-tok prompt ids (default placeholder: /path/to/real2200.ids)
#   PY                      Python with numpy (default: python3)
#   GPU_LOCK                Lock file path (default: /tmp/extensa-gpu.lock)
#   SKIP_LOCK               Set to 1 if caller already holds GPU_LOCK & stopped extensa.service
#   CHECK_DP4A1             Set to 1 to also gate EXTENSA_Q6_DP4A=1 default hybrid+fp8kv
#   EXTENSA_Q6_DP4A         DP4A setting for the primary default arm (default: 0)
set -uo pipefail

FULL_MODE=0
while [ $# -gt 0 ]; do
    case "$1" in
        --full) FULL_MODE=1; shift ;;
        --dp4a1) CHECK_DP4A1=1; shift ;;
        -h|--help)
            sed -n '2,24p' "$0"
            exit 0
            ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DEFAULT_BIN="$REPO_ROOT/build/extensa"
DEFAULT_PY="$(command -v python3 || echo python3)"

BIN="${EXTENSA_BIN:-${BIN:-$DEFAULT_BIN}}"
MODEL="${MODEL:-/path/to/model}"
GOLD2K="${GOLD2K:-/path/to/m5-long-gold.f32}"
IDS2K="${IDS2K:-/path/to/real2200.ids}"
PY="${PY:-$DEFAULT_PY}"
GPU_LOCK="${GPU_LOCK:-/tmp/extensa-gpu.lock}"
SKIP_LOCK="${SKIP_LOCK:-0}"
CHECK_DP4A1="${CHECK_DP4A1:-0}"
PRIMARY_DP4A="${EXTENSA_Q6_DP4A:-0}"

OUT="/tmp/m5-2k-gate-$$"
mkdir -p "$OUT"

WAS_ACTIVE=""
cleanup() {
    rm -rf "$OUT"
    if [ "$SKIP_LOCK" != "1" ] && [ "$WAS_ACTIVE" = "active" ]; then
        sudo systemctl start extensa.service 2>/dev/null || true
    fi
}
trap cleanup EXIT

for req in "$BIN" "$MODEL" "$GOLD2K" "$IDS2K" "$PY"; do
    if [ ! -e "$req" ]; then
        echo "[gate-2k] FATAL: missing required path: $req" >&2
        exit 2
    fi
done

if [ "$SKIP_LOCK" != "1" ]; then
    echo "[gate-2k] Acquiring $GPU_LOCK at $(date -Is)"
    exec 9>"$GPU_LOCK"
    flock 9
    WAS_ACTIVE=$(systemctl is-active extensa.service 2>/dev/null || true)
    sudo systemctl stop extensa.service extensa-nemochonk.service 2>/dev/null || true
    sleep 1
fi

run_arm() {
    local name="$1"
    local env_str="$2"
    shift 2
    local outf="$OUT/${name}.f32"
    local t0 t1 rc
    t0=$(date +%s)
    # shellcheck disable=SC2086
    env EXTENSA_M5_Q2_LMHEAD=0 $env_str \
        timeout -k 5 300 "$BIN" dump-logits "$MODEL" \
        --prompt-ids-file "$IDS2K" --ctx 4096 --rows-from 1950 --no-mtp "$@" \
        --out "$outf" > "$OUT/${name}.log" 2>&1
    rc=$?
    t1=$(date +%s)
    if [ "$rc" -ne 0 ] || [ ! -s "$outf" ]; then
        echo "[gate-2k] FAIL: $name dump-logits rc=$rc wall=$((t1-t0))s"
        tail -n 20 "$OUT/${name}.log"
        return 1
    fi
    echo "[gate-2k] ran $name rc=0 wall=$((t1-t0))s"
}

echo "=== [gate-2k] M1 2K Long-Context Precision Gate (rows 1950..2199 of real2200.ids) ==="
echo "[gate-2k] bin=$BIN dp4a=$PRIMARY_DP4A check_dp4a1=$CHECK_DP4A1 full=$FULL_MODE"

run_arm native_bf16kv "EXTENSA_Q6_DP4A=0" --dense-mode native --kv-mode bf16 || exit 1
run_arm default_hybrid_fp8kv "EXTENSA_Q6_DP4A=${PRIMARY_DP4A}" --dense-mode hybrid --kv-mode fp8 || exit 1

if [ "$CHECK_DP4A1" = "1" ] && [ "$PRIMARY_DP4A" != "1" ]; then
    run_arm hybrid_fp8kv_dp4a1 "EXTENSA_Q6_DP4A=1" --dense-mode hybrid --kv-mode fp8 || exit 1
fi

if [ "$FULL_MODE" = "1" ]; then
    run_arm native_fp8kv          "EXTENSA_Q6_DP4A=0" --dense-mode native --kv-mode fp8 || exit 1
    run_arm hybrid_bf16kv         "EXTENSA_Q6_DP4A=0" --dense-mode hybrid --kv-mode bf16 || exit 1
    run_arm hybrid_keepbf16_fp8kv "EXTENSA_Q6_DP4A=0 EXTENSA_M5_HYBRID_KEEP_BF16=1" --dense-mode hybrid --kv-mode fp8 || exit 1
    run_arm mxfp8_fp8kv           "EXTENSA_Q6_DP4A=0" --dense-mode mxfp8  --kv-mode fp8 || exit 1
fi

"$PY" - "$GOLD2K" "$OUT" "$CHECK_DP4A1" "$PRIMARY_DP4A" "$FULL_MODE" << 'PYEOF'
import numpy as np, sys, os

V = 262144
gold_path, out_dir = sys.argv[1], sys.argv[2]
check_dp4a1 = sys.argv[3] == "1"
primary_dp4a = sys.argv[4]
full_mode = sys.argv[5] == "1"

# Gate thresholds vs persisted R3 gold (m5-long-gold.f32)
# Baseline on main@c37adc6:
#   native_bf16kv:        mean=0.0343 med=0.0043 p95=0.0880 top1=95.20% top5=99.20%
#   default_hybrid_fp8kv: mean=0.1576 med=0.0541 p95=0.7890 top1=82.00% top5=98.00%
LIMITS = {
    "native_bf16kv":        {"kld": 0.065, "med": 0.010, "top1": 90.0, "top5": 98.0},
    "default_hybrid_fp8kv": {"kld": 0.185, "med": 0.065, "top1": 78.0, "top5": 95.0},
    "hybrid_fp8kv_dp4a1":   {"kld": 0.185, "med": 0.065, "top1": 78.0, "top5": 95.0},
}

def lp(x):
    x = x.astype(np.float64)
    m = x.max(1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))

def score(g, G, c):
    if not np.isfinite(c).all():
        return {"finite": False, "kld": float("nan"), "med": float("nan"), "p95": float("nan"),
                "max": float("nan"), "top1": 0.0, "top5": 0.0}
    C = lp(c)
    k = (np.exp(G) * (G - C)).sum(1)
    top1 = 100.0 * (g.argmax(1) == c.argmax(1)).mean()
    top5_c = np.argpartition(c, -5, axis=1)[:, -5:]
    top5 = 100.0 * (top5_c == g.argmax(1)[:, None]).any(1).mean()
    return {
        "finite": bool(np.isfinite(k).all()),
        "kld": float(k.mean()),
        "med": float(np.median(k)),
        "p95": float(np.percentile(k, 95)),
        "max": float(k.max()),
        "top1": float(top1),
        "top5": float(top5),
    }

gold = np.fromfile(gold_path, np.float32).reshape(-1, V)
G_gold = lp(gold)

arms = ["native_bf16kv", "default_hybrid_fp8kv"]
if check_dp4a1 and primary_dp4a != "1":
    arms.append("hybrid_fp8kv_dp4a1")
if full_mode:
    arms.extend(["native_fp8kv", "hybrid_bf16kv", "hybrid_keepbf16_fp8kv", "mxfp8_fp8kv"])

loaded = {a: np.fromfile(os.path.join(out_dir, f"{a}.f32"), np.float32).reshape(-1, V) for a in arms}
base = loaded["native_bf16kv"]
G_base = lp(base)

all_ok = True
print("--- VS PERSISTED R3 GOLD (m5-long-gold.f32) ---")
for a in arms:
    s = score(gold, G_gold, loaded[a])
    lim = LIMITS.get(a)
    if lim:
        ok = (s["finite"] and s["kld"] <= lim["kld"] and s["med"] <= lim["med"]
              and s["top1"] >= lim["top1"] and s["top5"] >= lim["top5"])
        if not ok:
            all_ok = False
        verdict = "PASS" if ok else "FAIL"
    else:
        verdict = "INFO"
    print(f"GATE2K {a:<22} kld={s['kld']:.5f} med={s['med']:.5f} p95={s['p95']:.5f} max={s['max']:.5f} top1={s['top1']:.2f}% top5={s['top5']:.2f}% {verdict}")

print("--- VS SAME-BINARY native_bf16kv ---")
for a in arms:
    if a == "native_bf16kv":
        continue
    s = score(base, G_base, loaded[a])
    print(f"REL2K  {a:<22} kld={s['kld']:.5f} med={s['med']:.5f} p95={s['p95']:.5f} max={s['max']:.5f} top1={s['top1']:.2f}% top5={s['top5']:.2f}%")

print(f">>> GATE2K OVERALL: {'PASS' if all_ok else 'FAIL'} <<<")
sys.exit(0 if all_ok else 1)
PYEOF
