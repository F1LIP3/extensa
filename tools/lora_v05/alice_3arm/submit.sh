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
a=$(job "$script" dpo)
echo "A DPO $a"
r=$(job --dependency=afterok:"$a" "$script" rlvr)
echo "A RLVR $r"
b=$(job --dependency=afterok:"$r" "$script" warm)
echo "B warm $b"
c=$(job --dependency=afterok:"$b" "$script" sweep)
echo "C sweep $c"
