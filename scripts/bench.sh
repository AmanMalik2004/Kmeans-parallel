#!/bin/bash
export OMP_SCHEDULE="dynamic,100"
# usage: bash scripts/bench.sh data/file.bin K ITERS REPS SEED
DATA=$1; K=$2; ITERS=${3:-10}; REPS=${4:-3}; SEED=${5:-1}
echo "version,ranks,threads,loop_s,inertia"

bench() {
    local label=$1; shift
    local best=999999 inertia=""
    for r in $(seq $REPS); do
        out=$("$@")
        t=$(echo "$out" | awk '/loop time/{print $4}')
        inertia=$(echo "$out" | awk '/inertia/{print $3}')
        best=$(echo "$t $best" | awk '{print ($1<$2)?$1:$2}')
    done
    echo "$label,$best,$inertia"
}

bench "seq,1,1" ./kmeans_seq $DATA $K $ITERS 0 $SEED results/c.bin

for p in 1 2 4 8 14; do
    bench "mpi,$p,1" mpirun -np $p --oversubscribe --bind-to none ./kmeans_mpi $DATA $K $ITERS 0 $SEED results/c.bin
done

for cfg in "1 14" "2 7" "7 2" "14 1"; do
    set -- $cfg
    bench "hybrid,$1,$2" env OMP_NUM_THREADS=$2 mpirun -np $1 --oversubscribe --bind-to none ./kmeans_hybrid $DATA $K $ITERS 0 $SEED results/c.bin
done
