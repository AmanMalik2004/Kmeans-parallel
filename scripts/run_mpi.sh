#!/bin/bash
for p in 1 2 4 8; do
    echo "=== ranks: $p ==="
    mpirun -np $p --oversubscribe ./kmeans_mpi data/blobs_100k_d50.bin 8 50 0 1 results/cent_mpi.bin
done
