#!/bin/bash
# The proposal's configuration sweep at 16 workers: 16x1, 8x2, 4x4, 2x8, 1x16.
# The test laptop has 14 logical CPUs, so 16 workers are slightly oversubscribed.
# usage: bash scripts/sweep16.sh data/file.bin K ITERS REPS SEED
DATA=$1; K=$2; ITERS=${3:-10}; REPS=${4:-3}; SEED=${5:-1}
export OMP_SCHEDULE="dynamic,100"
echo "ranks,threads,loop_s,comm_s,inertia"
for cfg in "16 1" "8 2" "4 4" "2 8" "1 16"; do
    set -- $cfg
    best=999999; bcomm=""
    for r in $(seq $REPS); do
        out=$(OMP_NUM_THREADS=$2 mpirun -np $1 --oversubscribe --bind-to none ./kmeans_hybrid $DATA $K $ITERS 0 $SEED results/c.bin 2>/dev/null)
        t=$(echo "$out" | awk '/loop time/{print $4}')
        c=$(echo "$out" | awk '/loop time/{print $7}')
        inertia=$(echo "$out" | awk '/inertia/{print $3}')
        if awk "BEGIN{exit !($t < $best)}"; then best=$t; bcomm=$c; fi
    done
    echo "$1,$2,$best,$bcomm,$inertia"
done
