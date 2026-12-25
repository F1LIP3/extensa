#!/bin/bash
#SBATCH --job-name=v05-three-arm
#SBATCH --partition=gpu-medium
#SBATCH --gres=gpu:a100:2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --signal=B:USR1@180
#SBATCH --mail-type=END,FAIL
#SBATCH --output=%x-%j.out

set -euo pipefail

CONDA_ENV="${CONDA_ENV:-extensa-lora}"
if command -v module >/dev/null 2>&1; then
    module load Miniforge3 2>/dev/null || true
fi
if command -v conda >/dev/null 2>&1; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV"
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "${SLURM_SUBMIT_DIR:?}"

CHILD_PID=""
forward_signal() {
    local sig="$1"
    if [ -n "$CHILD_PID" ] && kill -0 "$CHILD_PID" 2>/dev/null; then
        kill -s "$sig" "$CHILD_PID" 2>/dev/null || true
    fi
}
trap 'forward_signal USR1' USR1
trap 'forward_signal TERM' TERM

python3 tools/lora_v05/alice_3arm/run.py --stage "${1:?}" &
CHILD_PID=$!
rc=0
while true; do
    set +e
    wait "$CHILD_PID"
    rc=$?
    set -e
    if kill -0 "$CHILD_PID" 2>/dev/null; then
        continue
    fi
    break
done
exit "$rc"
