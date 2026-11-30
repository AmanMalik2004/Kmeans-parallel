#!/bin/bash
# weak scaling: 100K points per worker, D=50, K=16
export OMP_SCHEDULE=dynamic,100
PER=100000; D=50; K=16; ITERS=10; SEED=1
echo "workers,N,mode,loop_s,inertia"
for p in 1 2 4 7 14; do
    N=$((PER*p))
    f=data/weak_${N}_d${D}
    [ -f $f.bin ] || ./gen_data $N $D $K 1.0 42 $f > /dev/null
    for mode in mpi hybrid; do
        best=999999
        for r in 1 2 3; do
            if [ $mode = mpi ]; then
                out=$(mpirun -np $p --oversubscribe --bind-to none ./kmeans_mpi $f.bin $K $ITERS 0 $SEED results/c.bin)
            else
                out=$(OMP_NUM_THREADS=$p mpirun -np 1 --bind-to none ./kmeans_hybrid $f.bin $K $ITERS 0 $SEED results/c.bin)
            fi
            t=$(echo "$out" | awk '/loop time/{print $4}')
            best=$(echo "$t $best" | awk '{print ($1<$2)?$1:$2}')
        done
        inertia=$(echo "$out" | awk '/inertia/{print $3}')
        echo "$p,$N,$mode,$best,$inertia"
    done
done
