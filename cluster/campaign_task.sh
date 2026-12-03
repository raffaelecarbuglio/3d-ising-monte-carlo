#!/usr/bin/env bash
# Slurm starts each task in the shared campaign directory.
set -euo pipefail

model=ising
if (( $# == 2 )); then
    model=$1
    shift
fi
list=${1:?Expected an array task list}
line=$((${SLURM_ARRAY_TASK_ID:?Expected a Slurm array index} + 1))
name=$(sed -n "${line}{p;q;}" "$list")
[[ -n "$name" ]] || { echo "No replica at line $line of $list" >&2; exit 1; }
status="slurm/status/$name.exit"

# A duplicate submission must not overwrite a completed or running replica.
exec 9>"slurm/status/$name.lock"
flock -x 9
if [[ -f "$status" && $(<"$status") == 0 ]]; then
    exit 0
fi

data="results/${name}_data.dat"
args=("inputs/$name.in")
if [[ "$model" == z2 && -f "$data.checkpoint" ]]; then
    args+=(--resume)
else
    # Keep the previous attempt when there is no saved state to resume.
    archive=
    for file in "$data" "results/${name}_config.dat" "results/$name.log"; do
        if [[ -e "$file" ]]; then
            if [[ -z "$archive" ]]; then
                mkdir -p slurm/attempts
                archive=$(mktemp -d "slurm/attempts/$name.XXXXXX")
            fi
            mv -- "$file" "$archive/"
        fi
    done
fi

exit_code=0
"./$model" "${args[@]}" >> "results/$name.log" 2>&1 || exit_code=$?
printf '%s\n' "$exit_code" > "$status.tmp"
mv -- "$status.tmp" "$status"
exit "$exit_code"
