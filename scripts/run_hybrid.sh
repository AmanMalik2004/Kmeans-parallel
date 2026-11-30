#!/bin/bash
for cfg in "1 1" "1 4" "2 4" "4 2" "8 1"; do
    set -- $cfg
    echo "== ranks=$1 threads=$2 =="
    OMP_NUM_THREADS=$2 mpirun -np $1 --oversubscribe --bind-to none ./kmeans_hybrid data/blobs_100k_d50.bin 8 50 0 1 results/cent_hyb.bin | grep -E "loop|inertia"
done
