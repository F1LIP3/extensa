#!/bin/bash
#SBATCH --job-name=v05-three-arm
#SBATCH --partition=gpu-medium
#SBATCH --gres=gpu:a100:2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --output=%x-%j.out

set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "${SLURM_SUBMIT_DIR:?}"
exec python3 tools/lora_v05/alice_3arm/run.py --stage "${1:?}"
