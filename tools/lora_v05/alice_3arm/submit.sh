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
a=$(job "$script" opsd)
echo "A OPSD $a"
b=$(job --dependency=afterok:"$a" "$script" dapo)
echo "B DAPO $b"
c=$(job --dependency=afterok:"$b" "$script" qat)
echo "C QAT $c"
