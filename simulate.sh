#!/usr/bin/env bash
# Run a campaign from the project directory; paths in the config are relative to it.
set -Eeuo pipefail
export LC_ALL=C

prepare_only=false
if [[ ${1:-} == --prepare-only ]]; then
    prepare_only=true
    shift
fi
CONF=$(realpath "${1:?Usage: bash simulate.sh [--prepare-only] campaign.conf}")
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$ROOT"
BETA_GRID=()
MODEL=ising
unset PROPOSAL_PROBABILITY
source "$CONF"

fail() { echo "ERROR: $*" >&2; exit 1; }
[[ "$MODEL" == ising || "$MODEL" == z2 ]] || fail "Choose MODEL=ising or z2."
for field in N_THERM N_SWEEPS MEASURE_EVERY BASE_SEED MAX_JOBS; do
    value=${!field:-}
    [[ "$value" =~ ^(0|[1-9][0-9]{0,9})$ ]] || fail "$field must be a nonnegative C integer."
    (( value <= 2147483647 )) || fail "$field is too large."
    if [[ "$field" != N_THERM && "$field" != BASE_SEED ]]; then
        (( value > 0 )) || fail "$field must be positive."
    fi
done
if [[ "$MODEL" == ising ]]; then
    [[ ! -v PROPOSAL_PROBABILITY ]] || fail "PROPOSAL_PROBABILITY requires MODEL=z2."
    max_size=1290
    [[ "${ALGORITHM:-}" == metropolis || "${ALGORITHM:-}" == wolff ]] || fail "Choose ALGORITHM=metropolis or wolff."
    SIGMA=${SIGMA:-0}
    LAMBDA=${LAMBDA:-0}
    NOISE_MODE=${NOISE_MODE:-independent}
    [[ "$NOISE_MODE" == independent || "$NOISE_MODE" == shared_sweep ]] || fail "Choose NOISE_MODE=independent or shared_sweep."
    awk -v s="$SIGMA" -v l="$LAMBDA" -v a="$ALGORITHM" 'BEGIN {
        number="^[0-9]+([.][0-9]*)?([eE][+-]?[0-9]+)?$|^[.][0-9]+([eE][+-]?[0-9]+)?$";
        exit !(s ~ number && l ~ number && s+0 < 1e308 && l+0 < 1e307 &&
               !(s>0 && l>0) && !(a=="wolff" && (s>0 || l>0)));
    }' || fail "Invalid SIGMA/LAMBDA: use one finite nonnegative perturbation; Wolff requires both zero."
    if [[ "$NOISE_MODE" == shared_sweep ]]; then
        [[ "$ALGORITHM" == metropolis ]] && awk -v l="$LAMBDA" 'BEGIN { exit !(l == 0) }' || fail "shared_sweep requires Metropolis and LAMBDA=0."
    fi
else
    max_size=512
    [[ ${ALGORITHM:-metropolis} == metropolis && ${SIGMA:-0} == 0 && ${LAMBDA:-0} == 0 ]] ||
        fail "MODEL=z2 currently supports clean Metropolis runs (SIGMA=0 and LAMBDA=0)."
    if [[ -v PROPOSAL_PROBABILITY ]]; then
        awk -v p="$PROPOSAL_PROBABILITY" 'BEGIN {
            exit !(p ~ /^([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$/ && p+0 > 0 && p+0 <= 1)
        }' || fail "Require 0 < PROPOSAL_PROBABILITY <= 1."
    fi
    START=${START:-random}
    case "$START" in
        random|ordered|alternating|balanced) ;;
        *) fail "Choose START=random, ordered, alternating or balanced." ;;
    esac
fi
[[ ${#BETA_GRID[@]} -gt 0 ]] || fail "BETA_GRID is empty."

declare -A therm_by_size=()
for setting in ${N_THERM_BY_L:-}; do
    [[ "$setting" =~ ^([1-9][0-9]{0,3}):(0|[1-9][0-9]{0,9})$ ]] ||
        fail 'Use N_THERM_BY_L="32:100000 48:200000".'
    size=${BASH_REMATCH[1]}
    therm=${BASH_REMATCH[2]}
    (( therm <= 2147483647 )) || fail "Thermalization for L=$size is too large."
    therm_by_size[$size]=$therm
done

# Size defaults can be overridden by beta:replicas in BETA_GRID.
declare -A replicas_by_size=()
for specification in ${REPLICAS_BY_L:-}; do
    [[ "$specification" =~ ^([1-9][0-9]{0,3}):([1-9][0-9]{0,8})$ ]] || fail "Use REPLICAS_BY_L=\"48:2 64:4\"."
    size=${BASH_REMATCH[1]}; count=${BASH_REMATCH[2]}
    [[ -z ${replicas_by_size[$size]+x} ]] || fail "Repeated replica setting for L=$size."
    replicas_by_size[$size]=$count
done

OUTPUT_DIR=${OUTPUT_DIR:-runs}
mkdir -p "$OUTPUT_DIR"
OUTPUT_DIR=$(realpath "$OUTPUT_DIR")
[[ ! "$OUTPUT_DIR" =~ [[:space:],] ]] || fail "Output paths cannot contain whitespace or commas (input/CSV format)."
name=$(basename "$CONF" .conf)
[[ "$name" =~ ^[a-zA-Z0-9_-]+$ ]] || fail "Use letters, digits, underscores or hyphens for the campaign filename."
BATCH=$(mktemp -d "$OUTPUT_DIR/${name}_$(date +%Y%m%d_%H%M%S)_XXXXXX")
# Failed preparation leaves no unused .in files that would reserve seeds.
trap 'rm -rf -- "$BATCH"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
mkdir "$BATCH/inputs" "$BATCH/results"
cp "$CONF" "$BATCH/campaign.conf"
printf 'name,L,beta,seed,n_therm,n_sweeps,measure_every,input_file,data_file,config_file,log_file,status,exit_code\n' > "$BATCH/runs.csv"
if ! $prepare_only; then
    echo "Batch directory: $BATCH"
fi

# Prepare every input before starting any simulation.
run_id=0
declare -A seen seen_size
for row in "${BETA_GRID[@]}"; do
    read -r -a values <<< "$row"
    L=${values[0]:-}
    # Each executable has its own signed integer index limit.
    [[ "$L" =~ ^[1-9][0-9]{0,3}$ ]] && (( L >= 2 && L <= max_size )) || fail "Invalid lattice size: $L."
    (( ${#values[@]} >= 2 )) || fail "Missing beta values for L=$L."
    seen_size[$L]=1
    therm=${therm_by_size[$L]:-$N_THERM}
    for point in "${values[@]:1}"; do
        beta=${point%%:*}
        replicas=${replicas_by_size[$L]:-1}
        if [[ "$point" == *:* ]]; then
            replicas=${point#*:}
            [[ "$replicas" =~ ^[1-9][0-9]{0,8}$ ]] || fail "Invalid replica count for L=$L, point $point."
        fi
        awk -v b="$beta" 'BEGIN { exit !(b ~ /^([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$/ && b+0 < 1e308) }' || fail "Invalid beta: $beta."
        if [[ "$point" == *:* || -n ${replicas_by_size[$L]+x} ]]; then
            (( N_SWEEPS % (replicas * MEASURE_EVERY) == 0 )) ||
                fail "N_SWEEPS must be divisible by replicas * MEASURE_EVERY for L=$L beta=$beta."
        fi
        sweeps=$((N_SWEEPS / replicas))
        if [[ "$MODEL" == z2 ]] && (( MEASURE_EVERY > sweeps )); then
            fail "MEASURE_EVERY exceeds the production sweeps per replica for L=$L."
        fi
        if [[ "$MODEL" == z2 ]]; then
            awk -v b="$beta" -v p="${PROPOSAL_PROBABILITY:-0.5}" 'BEGIN { exit (b+0 == 0 && p+0 == 1) }' ||
                fail "At beta=0, proposing every link freezes the plaquettes."
            if [[ "$START" == balanced ]]; then
                (( replicas % 2 == 0 )) || fail "START=balanced requires an even replica count."
                # Sample the ordered half reproducibly before assigning the simulation seeds.
                ordered_ids=$(python3 -c '
import random, sys
n, seed = map(int, sys.argv[1:])
print(*random.Random(seed).sample(range(n), n // 2))' "$replicas" "$((BASE_SEED + run_id))")
            fi
        fi
        beta_name=$(printf '%.9f' "$beta" | tr '.' p)
        prefix="L${L}_b${beta_name}"
        [[ -z ${seen[$prefix]+x} ]] || fail "Repeated point or filename collision: $prefix."
        seen[$prefix]=1
        for (( replica=0; replica<replicas; replica++ )); do
            seed=$((BASE_SEED + run_id))
            (( seed <= 2147483647 )) || fail "Seed range exceeds the C integer limit."
            name=$prefix
            if (( replicas > 1 )); then name+="_r$replica"; fi
            input="$BATCH/inputs/$name.in"
            data="$BATCH/results/${name}_data.dat"
            config="$BATCH/results/${name}_config.dat"
            start=random
            if [[ "$MODEL" == z2 ]]; then
                if [[ "$START" == balanced ]]; then
                    if [[ " $ordered_ids " == *" $replica "* ]]; then start=ordered; fi
                elif [[ "$START" != alternating ]]; then
                    start=$START
                elif (( replica % 2 == 0 )); then
                    start=ordered
                fi
            fi
            log="$BATCH/results/$name.log"
            (( ${#config} <= 511 && ${#data} <= 511 )) || fail "Output path exceeds the C input format's 511-character limit."
            cat > "$input" <<EOF
L = $L
beta = $beta
n_therm = $therm
n_sweeps = $sweeps
measure_every = $MEASURE_EVERY
seed = $seed
start = $start
EOF
            if [[ "$MODEL" == z2 ]]; then
                printf 'config_file = %s\ndata_file = %s\n' "$config" "$data" >> "$input"
                if [[ -v PROPOSAL_PROBABILITY ]]; then
                    printf 'proposal_probability = %s\n' "$PROPOSAL_PROBABILITY" >> "$input"
                fi
            else
                cat >> "$input" <<EOF
algorithm = $ALGORITHM
config_file = $config
data_file = $data
sigma = $SIGMA
lambda = $LAMBDA
noise_mode = $NOISE_MODE
EOF
            fi
            printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,PENDING,\n' "$name" "$L" "$beta" "$seed" "$therm" "$sweeps" "$MEASURE_EVERY" "$input" "$data" "$config" "$log" >> "$BATCH/runs.csv"
            run_id=$((run_id + 1))
        done
    done
done
for size in "${!replicas_by_size[@]}"; do
    [[ -n ${seen_size[$size]+x} ]] || fail "REPLICAS_BY_L contains L=$size, absent from BETA_GRID."
done
SEED_HISTORY=("${SEED_HISTORY[@]:-$ROOT}")
if $prepare_only; then
    python3 cluster/check_seeds.py "$BATCH/inputs" --against "${SEED_HISTORY[@]}" >&2
    trap - EXIT
    printf '%s\n' "$BATCH"
    exit 0
fi
python3 cluster/check_seeds.py "$BATCH/inputs" --against "${SEED_HISTORY[@]}"
make "$MODEL"
echo "Prepared $run_id simulations; at most $MAX_JOBS run together."

pids=()
names=()
cleanup() {
    for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
    for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

wait_batch() {
    local failed=0 i code status
    for i in "${!pids[@]}"; do
        if wait "${pids[$i]}"; then code=0; status=OK;
        else code=$?; status=FAILED; failed=1; fi
        echo "$status ${names[$i]} (exit $code)"
        awk -F, -v OFS=, -v n="${names[$i]}" -v s="$status" -v c="$code" \
            '$1==n {$12=s; $13=c} {print}' "$BATCH/runs.csv" > "$BATCH/runs.csv.tmp"
        mv "$BATCH/runs.csv.tmp" "$BATCH/runs.csv"
    done
    pids=(); names=()
    return "$failed"
}

# Larger lattices go first; seeds retain their order in BETA_GRID.
while IFS=, read -r name L beta seed therm sweeps every input data config log status code; do
    echo "START $name"
    "./$MODEL" "$input" > "$log" 2>&1 &
    pids+=("$!"); names+=("$name")
    if (( ${#pids[@]} >= MAX_JOBS )); then wait_batch; fi
done < <(tail -n +2 "$BATCH/runs.csv" | sort -t, -k2,2nr)
wait_batch
echo "All $run_id simulations completed successfully."
if [[ "$MODEL" == ising ]]; then
    echo "Inspect blocking plateaus, then set BLOCK_SIZES in $BATCH/campaign.conf."
    echo "Analyse with: bash analyse.sh $BATCH"
else
    echo "See z2_gauge/README.md for energy cumulant analysis."
fi
