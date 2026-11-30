#!/bin/bash
for s in 1 2 3 4 5 6 7 8; do
    echo -n "seed $s: "
    mpirun -np 8 --oversubscribe --bind-to none ./kmeans_mpi data/blobs_500k_d300.bin 16 30 0 $s results/c.bin | grep inertia
done
