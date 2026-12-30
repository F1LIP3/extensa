#!/usr/bin/env bash
# Slurm job script for $0 Mistral 5 / NemoChonk Native MTP FastMTP training on ALICE.
#
# Primary target: idle `gpu-l4-24g` (4x NVIDIA L4 24GB, ~25 min for 10M tok x 2 epochs).
# Fallback target (override on sbatch CLI if gpu-l4-24g is busy):
#   sbatch --partition=gpu-mig-40g --gres=gpu:3g.40gb:1 --cpus-per-task=8 --mem=96G \
#          --time=03:00:00 tools/mtp_train/submit_alice_mtp.sh
#
# Environment overrides:
#   MTP_MODEL_DIR   Path to Mistral 5 checkpoint on ALICE
#   MTP_DATA_DIR    Path to EXTMTP01 hidden-state shard(s) (default: /zfsstore/user/$USER/mtp-train/hidden-states)
#   MTP_SAVE_DIR    Output directory for trained weights & 151 MiB overlay
#   MTP_VENV        Python venv with torch + vllm-project/speculators
#   SKIP_PARITY=1   Skip pre-flight 256-step parity gate (only if already passed)

#SBATCH --job-name=m5-mtp-fastmtp
#SBATCH --partition=gpu-l4-24g
#SBATCH --gres=gpu:l4:4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --output=/zfsstore/user/%u/mtp-train/logs/%x-%j.out
#SBATCH --error=/zfsstore/user/%u/mtp-train/logs/%x-%j.err

set -euo pipefail

USER_BASE="${MTP_BASE_DIR:-/zfsstore/user/${USER}/mtp-train}"
VENV="${MTP_VENV:-${USER_BASE}/venv}"
REPO_DIR="${MTP_REPO_DIR:-${SLURM_SUBMIT_DIR:-${USER_BASE}/repo}}"
if [ ! -f "${REPO_DIR}/tools/mtp_train/train_mtp_speculators.py" ] && [ -f "${USER_BASE}/repo/tools/mtp_train/train_mtp_speculators.py" ]; then
    REPO_DIR="${USER_BASE}/repo"
fi
MODEL_DIR="${MTP_MODEL_DIR:-${USER_BASE}/slim-ckpt}"
DATA_DIR="${MTP_DATA_DIR:-${USER_BASE}/hidden-states}"
SAVE_DIR="${MTP_SAVE_DIR:-${USER_BASE}/checkpoints/run-${SLURM_JOB_ID:-local}}"
mkdir -p "${USER_BASE}/logs" "${SAVE_DIR}"

# Prefer /data1 if user explicitly staged data there and it exists
if [ ! -e "${DATA_DIR}" ] && [ -d "/data1/${USER}/mtp-hidden-states" ]; then
    DATA_DIR="/data1/${USER}/mtp-hidden-states"
fi

echo "[alice-mtp] host=$(hostname) job=${SLURM_JOB_ID:-none} partition=${SLURM_JOB_PARTITION:-local}"
echo "[alice-mtp] venv=${VENV} model=${MODEL_DIR} data=${DATA_DIR} save=${SAVE_DIR}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true

export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

PY="${VENV}/bin/python"
TORCHRUN="${VENV}/bin/torchrun"
NGPUS="${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')}"
NGPUS="${NGPUS:-1}"

# 1. MANDATORY 256-step parity gate BEFORE any training starts
if [ "${SKIP_PARITY:-0}" != "1" ]; then
    FIRST_SHARD="$(find "${DATA_DIR}" -maxdepth 2 -name '*.extmtp' | sort | head -n 1)"
    if [ -z "${FIRST_SHARD}" ]; then
        echo "[alice-mtp] ERROR: no .extmtp hidden-state shards found in ${DATA_DIR}" >&2
        exit 1
    fi
    echo "[alice-mtp] Running mandatory 256-step parity gate on ${FIRST_SHARD}..."
    "${PY}" "${REPO_DIR}/tools/mtp_train/parity_check.py" \
        --model-dir "${MODEL_DIR}" \
        --extmtp "${FIRST_SHARD}" \
        --device cuda \
        --steps 256 \
        --max-depth 3 \
        --min-cos 0.9999 \
        --max-logit-diff 0.05
fi

# 2. FastMTP training via vllm-project/speculators (79.07M BF16 dense trainable, 512 MXFP4 experts frozen)
echo "[alice-mtp] Launching FastMTP training across ${NGPUS} GPU(s)..."
"${TORCHRUN}" --standalone --nproc_per_node="${NGPUS}" \
    "${REPO_DIR}/tools/mtp_train/train_mtp_speculators.py" \
    --model-dir "${MODEL_DIR}" \
    --data-dir "${DATA_DIR}" \
    --save-dir "${SAVE_DIR}" \
    --seq-len "${MTP_SEQ_LEN:-2048}" \
    --epochs "${MTP_EPOCHS:-2}" \
    --grad-accum "${MTP_GRAD_ACCUM:-4}" \
    --lr "${MTP_LR:-2e-4}" \
    --num-steps 3 \
    --step-weight-beta 0.6 \
    --kl-weight "${MTP_KL_WEIGHT:-0.5}" \
    --kl-temp "${MTP_KL_TEMP:-0.7}" \
    --router-freeze-epochs 0.5 \
    --router-lr-scale 0.2 \
    --log-freq "${MTP_LOG_FREQ:-25}" \
    --predequant-experts

# 3. Export standalone ~151 MiB BF16 overlay + recomputed UE8M0 qscale_weights (+ optional SVD LoRA)
echo "[alice-mtp] Exporting 151 MiB BF16 MTP overlay + recomputed qscale_weights..."
"${PY}" "${REPO_DIR}/tools/mtp_train/export_mtp_overlay.py" \
    --base-model-dir "${MODEL_DIR}" \
    --trained-ckpt "${SAVE_DIR}/mtp_trained.safetensors" \
    --overlay-out "${SAVE_DIR}/mtp_overlay_export.safetensors" \
    --lora-out "${SAVE_DIR}/mtp_lora_r128" \
    --lora-rank 128

echo "[alice-mtp] DONE: artifacts written to ${SAVE_DIR}"
