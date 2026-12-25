#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
bundle=tools/lora_v05/alice_3arm
python3 "$bundle/run.py" --dry-run
job() {
    local id
    id=$(sbatch --parsable "$@")
    id=${id%%;*}
    [[ $id =~ ^[0-9]+$ ]] || return 1
    printf '%s\n' "$id"
}
script=$bundle/job.slurm
gate0=$(job --job-name=v05-gate0 --time=00:15:00 "$script" gate0)
echo "GATE0 $gate0"
a=$(job --job-name=v05-arm-a-opsd --dependency=afterok:"$gate0" "$script" opsd)
echo "A OPSD $a"
b=$(job --job-name=v05-arm-b-dapo --dependency=afterok:"$gate0" "$script" dapo)
echo "B DAPO $b"
c=$(job --job-name=v05-arm-c-dpo --dependency=afterok:"$gate0" "$script" dpo)
echo "C DPO $c"
