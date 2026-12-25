#!/bin/bash
# Manual Slurm submission script for Extensa v05 LoRA on Leiden University ALICE HPC.
#
# Hardware: 2x NVIDIA A100 80GB, ~160 GiB host RAM (CPU-PLE offload).
# ZERO hardcoded user paths: configure via environment variables before sbatch.
# ZERO automated polling: Slurm sends email alerts on END,FAIL and chains stages
# via --dependency=afterok:<JOB_ID>.
#
# Usage (example chaining — run manually from login node):
#   export ALICE_WORKDIR=/data/$USER/extensa-v05
#   export MODEL_DIR=$ALICE_WORKDIR/models/Qwen4-35B-A3B
#   export DATA_DIR=$ALICE_WORKDIR/rollouts_v05
#   export OUT_DIR=$ALICE_WORKDIR/runs
#
#   J0=$(STAGE=gate0 sbatch --parsable submit_v05_alice.slurm)
#   J1=$(STAGE=dpo   sbatch --parsable --dependency=afterok:$J0 submit_v05_alice.slurm)
#   J2=$(STAGE=grpo  sbatch --parsable --dependency=afterok:$J0 submit_v05_alice.slurm)
#   J3=$(STAGE=soup  sbatch --parsable --dependency=afterok:$J1:$J2 submit_v05_alice.slurm)
#
# 3 parallel arms after a mandatory 5-min real-GPU Gate-0 job:
#   G0=$(STAGE=gate0 sbatch --parsable --time=00:15:00 submit_v05_alice.slurm)
#   A=$(STAGE=opsd sbatch --parsable --dependency=afterok:$G0 submit_v05_alice.slurm)
#   B=$(STAGE=dapo sbatch --parsable --dependency=afterok:$G0 submit_v05_alice.slurm)
#   C=$(STAGE=dpo  sbatch --parsable --dependency=afterok:$G0 submit_v05_alice.slurm)
#   STAGE=bundle sbatch --dependency=afterok:$A:$B:$C submit_v05_alice.slurm
#
# Acknowledgment: Uses Leiden University ALICE HPC compute resources.

#SBATCH --job-name=extensa-v05
#SBATCH --partition=gpu-medium
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --signal=B:USR1@180
#SBATCH --mail-type=END,FAIL
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail

STAGE="${STAGE:-gate0}"
ALICE_WORKDIR="${ALICE_WORKDIR:?Set ALICE_WORKDIR before submitting}"
MODEL_DIR="${MODEL_DIR:-$ALICE_WORKDIR/models/Qwen4-35B-A3B}"
DATA_DIR="${DATA_DIR:-$ALICE_WORKDIR/rollouts_v05}"
OUT_DIR="${OUT_DIR:-$ALICE_WORKDIR/runs}"
SCRIPT_DIR="${SCRIPT_DIR:-$ALICE_WORKDIR/tools/lora_v05/alice}"
CONDA_ENV="${CONDA_ENV:-extensa-lora}"

echo "[alice-v05] host=$(hostname) job=${SLURM_JOB_ID:-local} stage=${STAGE}"
echo "[alice-v05] ack: Leiden University ALICE HPC (2x A100 80GB)"

if command -v module >/dev/null 2>&1; then
    module load Miniforge3 2>/dev/null || true
fi
if command -v conda >/dev/null 2>&1; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV"
fi

export MODEL_DIR
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# `--signal=B:USR1@180` only signals this batch shell. Run each trainer in the background,
# forward USR1/TERM to it, and keep waiting until it has written its atomic checkpoint and exited.
TRAINER_PID=""
forward_signal() {
    local sig="$1"
    echo "[alice-v05] received SIG${sig}; forwarding to trainer pid=${TRAINER_PID:-none}"
    if [ -n "$TRAINER_PID" ] && kill -0 "$TRAINER_PID" 2>/dev/null; then
        kill -s "$sig" "$TRAINER_PID" 2>/dev/null || true
    fi
}
trap 'forward_signal USR1' USR1
trap 'forward_signal TERM' TERM

run_trainer() {
    "$@" &
    TRAINER_PID=$!
    local rc=0
    while true; do
        set +e
        wait "$TRAINER_PID"
        rc=$?
        set -e
        # wait returns >128 when interrupted by a trapped signal; keep waiting while the child lives.
        if kill -0 "$TRAINER_PID" 2>/dev/null; then
            continue
        fi
        break
    done
    TRAINER_PID=""
    return "$rc"
}

sanitize_latest() {
    local ckpt
    ckpt=$(find "$1" -maxdepth 1 -type d -name 'ckpt-*' | sort | tail -n1)
    if [[ -z "$ckpt" ]]; then
        echo "[alice-v05] ERROR: no ckpt-* directory found under $1" >&2
        return 1
    fi
    python3 "$SCRIPT_DIR/sanitize_adapter.py" --fix "$ckpt"
}

case "$STAGE" in
    gate0)
        echo "[alice-v05] Gate 0: validate 40-pair attention-only spec & 3-arm dry-run plans"
        run_trainer python3 "$SCRIPT_DIR/train_entropo_dpo.py" \
            --data "$DATA_DIR/dpo_pairs.jsonl" \
            --out-dir "$OUT_DIR/gate0_dpo" \
            --global-batch 16 --max-seq-len "${MAX_SEQ_LEN:-16384}" \
            --kl-chunk "${KL_CHUNK_TOKENS:-128}" \
            --max-pairs 16 --dry-run
        run_trainer python3 "$SCRIPT_DIR/train_drgrpo_challenger.py" \
            --data "$DATA_DIR/grpo_groups.jsonl" \
            --out-dir "$OUT_DIR/gate0_dapo" \
            --global-batch 24 --max-seq-len "${MAX_SEQ_LEN:-16384}" \
            --kl-chunk "${KL_CHUNK_TOKENS:-128}" \
            --max-groups 4 --dry-run
        run_trainer python3 "$SCRIPT_DIR/train_opsd.py" \
            --data "${OPSD_DATA:-$DATA_DIR/opsd_reflections.jsonl}" \
            --out-dir "$OUT_DIR/gate0_opsd" \
            --vocab-size 248320 --max-seq-len "${MAX_SEQ_LEN:-16384}" \
            --kl-chunk-tokens "${KL_CHUNK_TOKENS:-128}" --dry-run-vram
        echo "[alice-v05] Gate 0: trainer rendering must match the server's prompt tokens on 4 real rollouts"
        python3 "$SCRIPT_DIR/chat_encoding.py" --model-dir "$MODEL_DIR" \
            --trajectories "$DATA_DIR/trajectories.jsonl" -n 4
        ;;
    dpo)
        echo "[alice-v05] ARM C: 40-pair attention-only Iterative EntroPO-DPO + RPO"
        run_trainer python3 "$SCRIPT_DIR/train_entropo_dpo.py" \
            --data "$DATA_DIR/dpo_pairs.jsonl" \
            --model-dir "$MODEL_DIR" \
            --out-dir "$OUT_DIR/v05_entropo_dpo" \
            --beta-dpo 4.0 --alpha-rpo 0.25 --lambda-h 0.01 \
            --lr 1.5e-5 --target-kl 0.006 --kl-ceiling 0.010 \
            --global-batch 16 --epochs 1.5 \
            --max-seq-len "${MAX_SEQ_LEN:-16384}" \
            --kl-chunk "${KL_CHUNK_TOKENS:-128}"
        sanitize_latest "$OUT_DIR/v05_entropo_dpo"
        ;;
    grpo)
        echo "[alice-v05] CHALLENGER: 1-epoch 40-pair attention-only Dr.GRPO + DAPO Clip-Higher"
        run_trainer python3 "$SCRIPT_DIR/train_drgrpo_challenger.py" \
            --data "$DATA_DIR/grpo_groups.jsonl" \
            --model-dir "$MODEL_DIR" \
            --out-dir "$OUT_DIR/v05_drgrpo_1ep" \
            --eps-low 0.20 --eps-high 0.28 --l-const 4096 \
            --thinking-lambda 0.0001 \
            --lr 2.0e-5 --target-kl 0.006 --kl-ceiling 0.010 \
            --global-batch 24 --max-seq-len "${MAX_SEQ_LEN:-16384}" \
            --kl-chunk "${KL_CHUNK_TOKENS:-128}"
        sanitize_latest "$OUT_DIR/v05_drgrpo_1ep"
        ;;
    opsd)
        echo "[alice-v05] ARM A: OPSD with frozen step-0 teacher and chunked clipped forward-KL"
        run_trainer python3 "$SCRIPT_DIR/train_opsd.py" \
            --data "${OPSD_DATA:-$DATA_DIR/opsd_reflections.jsonl}" \
            --model-dir "$MODEL_DIR" --out-dir "$OUT_DIR/v05_opsd" \
            --tau "${OPSD_TAU:-5.0}" --kl-chunk-tokens "${KL_CHUNK_TOKENS:-128}" \
            --vocab-size 248320 --max-seq-len "${MAX_SEQ_LEN:-16384}" \
            --fail-on-stop
        sanitize_latest "$OUT_DIR/v05_opsd"
        ;;
    dapo)
        echo "[alice-v05] ARM B: DAPO token normalization and thinking-token shaping"
        run_trainer python3 "$SCRIPT_DIR/train_drgrpo_challenger.py" \
            --data "$DATA_DIR/grpo_groups.jsonl" --model-dir "$MODEL_DIR" \
            --out-dir "$OUT_DIR/v05_dapo" --eps-low 0.20 --eps-high 0.28 --l-const 4096 \
            --thinking-lambda "${THINKING_LAMBDA:-0.0001}" \
            --thinking-target-budget "${THINKING_TARGET_BUDGET:-0}" \
            --thinking-cap "${THINKING_TOKEN_CAP:-0}" \
            --lr 2.0e-5 --target-kl 0.006 --kl-ceiling 0.010 \
            --global-batch 24 --max-seq-len "${MAX_SEQ_LEN:-16384}" \
            --kl-chunk "${KL_CHUNK_TOKENS:-128}"
        sanitize_latest "$OUT_DIR/v05_dapo"
        ;;
    qat)
        echo "[alice-v05] CONDITIONAL post-winner polish only (swapped out of 3-arm sweep)"
        run_trainer python3 "$SCRIPT_DIR/train_qat_distill.py" \
            --data "$DATA_DIR/grpo_groups.jsonl" --model-dir "$MODEL_DIR" \
            --out-dir "$OUT_DIR/v05_qat" --coef "${QAT_COEF:-1.0}" \
            --temperature "${QAT_TEMPERATURE:-1.0}" \
            --kl-chunk-tokens "${KL_CHUNK_TOKENS:-128}"
        sanitize_latest "$OUT_DIR/v05_qat"
        ;;
    bundle)
        echo "[alice-v05] Preflight 3-arm plans (OPSD, DAPO, EntroPO-DPO+RPO) before packaging"
        run_trainer python3 "$SCRIPT_DIR/train_opsd.py" \
            --data "${OPSD_DATA:-$DATA_DIR/opsd_reflections.jsonl}" \
            --out-dir "$OUT_DIR/bundle_preflight_opsd" \
            --vocab-size 248320 --max-seq-len "${MAX_SEQ_LEN:-16384}" --dry-run-vram
        run_trainer python3 "$SCRIPT_DIR/train_drgrpo_challenger.py" \
            --data "$DATA_DIR/grpo_groups.jsonl" \
            --out-dir "$OUT_DIR/bundle_preflight_dapo" \
            --global-batch 24 --max-seq-len "${MAX_SEQ_LEN:-16384}" --dry-run
        run_trainer python3 "$SCRIPT_DIR/train_entropo_dpo.py" \
            --data "$DATA_DIR/dpo_pairs.jsonl" \
            --out-dir "$OUT_DIR/bundle_preflight_dpo" \
            --global-batch 16 --max-seq-len "${MAX_SEQ_LEN:-16384}" --dry-run
        mkdir -p "$OUT_DIR"
        tar -czf "$OUT_DIR/alice_v05_ready.tar.gz" \
            -C "$ALICE_WORKDIR" tools/lora_v05/alice tools/lora_v05/alice_3arm
        echo "[alice-v05] packaged $OUT_DIR/alice_v05_ready.tar.gz"
        ;;
    soup)
        echo "[alice-v05] Intra-basin SVD-denoised rank-32 soup + privacy sanitizer"
        if [ -z "${SOUP_CKPTS:-}" ]; then
            echo "[alice-v05] Set SOUP_CKPTS=\"ckpt_a ckpt_b\" from the SAME training basin" >&2
            exit 1
        fi
        # shellcheck disable=SC2086
        run_trainer python3 "$SCRIPT_DIR/svd_soup.py" \
            --ckpts $SOUP_CKPTS \
            --out-dir "$OUT_DIR/v05_soup_r32" \
            --rank 32 --alpha 64 --min-cosine 0.35 --dtype BF16
        python3 "$SCRIPT_DIR/sanitize_adapter.py" --fix "$OUT_DIR/v05_soup_r32"
        ;;
    *)
        echo "[alice-v05] Unknown STAGE=$STAGE (expected gate0|dpo|grpo|soup|opsd|dapo|qat|bundle)" >&2
        exit 2
        ;;
esac

echo "[alice-v05] stage=${STAGE} finished cleanly"
