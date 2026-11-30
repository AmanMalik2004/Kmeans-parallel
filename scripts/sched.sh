#!/bin/bash
# usage: bash scripts/sched.sh data/file.bin K ITERS SEED
DATA=$1; K=$2; ITERS=${3:-10}; SEED=${4:-1}
echo "ranks,threads,schedule,loop_s,inertia"
for cfg in "1 14" "7 2"; do
    set -- $cfg
    for sch in "static" "dynamic,100" "dynamic,1000" "dynamic,10000" "guided"; do
        best=999999
        for r in 1 2 3 4 5; do
            out=$(OMP_NUM_THREADS=$2 OMP_SCHEDULE="$sch" mpirun -np $1 --oversubscribe --bind-to none ./kmeans_hybrid $DATA $K $ITERS 0 $SEED results/c.bin)
            t=$(echo "$out" | awk '/loop time/{print $4}')
            best=$(echo "$t $best" | awk '{print ($1<$2)?$1:$2}')
        done
        inertia=$(echo "$out" | awk '/inertia/{print $3}')
        echo "$1,$2,${sch/,/:},$best,$inertia"
    done
done
