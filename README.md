# Parallel K-Means Clustering: Hybrid MPI + OpenMP

Sequential, MPI-only, and hybrid MPI + OpenMP versions of Lloyd's K-Means in plain C (C11).
Course: Parallel and Distributed Computing.
Team: Aman Malik (23K-0871), Muhammad Maarij (23K-0527), Muhammad Ahsan Shykh (23K-0541)

## Requirements
Ubuntu (tested on WSL2), a C compiler, OpenMPI, and Python 3 with NumPy, Matplotlib, scikit-learn.

    sudo apt update
    sudo apt install -y build-essential openmpi-bin libopenmpi-dev python3-numpy python3-matplotlib python3-sklearn

## Layout
    src/gen_data.c       synthetic Gaussian-blob generator
    src/common.h         shared helpers (file I/O, timer, PRNG, K-Means++, distance)
    src/kmeans_seq.c     sequential baseline
    src/kmeans_mpi.c     MPI-only version
    src/kmeans_hybrid.c  MPI + OpenMP version
    src/kmeans_diag.c    MPI version with per-rank compute/wait timing (load-imbalance diagnosis)
    scripts/             bench.sh, sched.sh, weak.sh, plot.py, plot_extra.py, check.py
    data/ results/       generated datasets and outputs

## Build
    gcc -O2 -std=gnu11 src/gen_data.c -o gen_data -lm
    gcc -O2 -std=gnu11 src/kmeans_seq.c -o kmeans_seq -lm
    mpicc -O2 -std=gnu11 src/kmeans_mpi.c -o kmeans_mpi -lm
    mpicc -fopenmp -O2 -std=gnu11 src/kmeans_hybrid.c -o kmeans_hybrid -lm

## Generate data
Usage: ./gen_data N D K sigma seed out_prefix

    mkdir -p data results
    ./gen_data 1000000 50 16 1.0 42 data/blobs_1m_d50       # Dataset A
    ./gen_data 500000 300 16 1.0 42 data/blobs_500k_d300    # Dataset B
    ./gen_data 100000 50 8 1.0 42 data/blobs_100k_d50       # correctness test

File format: 16-byte header (int64 N, int64 D) followed by N*D float32 values.
Labels are written to out_prefix.labels (int32).

## Run one version
Usage: <program> data.bin K max_iter tol seed out_centroids

    ./kmeans_seq data/blobs_100k_d50.bin 8 50 0 1 results/c.bin
    mpirun -np 4 --oversubscribe --bind-to none ./kmeans_mpi data/blobs_100k_d50.bin 8 50 0 1 results/c.bin
    OMP_NUM_THREADS=4 OMP_SCHEDULE="dynamic,100" mpirun -np 2 --oversubscribe --bind-to none ./kmeans_hybrid data/blobs_100k_d50.bin 8 50 0 1 results/c.bin

Each prints iterations, init time, loop time, and final inertia. Use tol=0 for a fixed
number of iterations (what the benchmarks do). K-Means++ is seeded, so the same seed gives
identical starting centroids in all three versions. Some seeds land in a poor local minimum;
the benchmarks use seed 1 for Dataset A and seed 2 for Dataset B.

## Reproduce the experiments
Strong scaling (args: data K iters reps seed). Close other programs and plug in the laptop.

    bash scripts/bench.sh data/blobs_1m_d50.bin 16 10 5 1 | tee results/final_1m_d50.csv
    bash scripts/bench.sh data/blobs_500k_d300.bin 16 10 5 2 | tee results/final_500k_d300.csv
    python3 scripts/plot.py results/final_1m_d50.csv final_1m_d50
    python3 scripts/plot.py results/final_500k_d300.csv final_500k_d300

OpenMP schedule study and weak scaling:

    bash scripts/sched.sh data/blobs_1m_d50.bin 16 10 1 | tee results/sched_1m_d50.csv
    bash scripts/weak.sh | tee results/weak_d50.csv

Correctness check against scikit-learn and the ground-truth labels:

    ./kmeans_seq data/blobs_100k_d50.bin 8 50 0 1 results/cent_seq.bin
    mpirun -np 4 --oversubscribe --bind-to none ./kmeans_mpi data/blobs_100k_d50.bin 8 50 0 1 results/cent_mpi.bin
    OMP_NUM_THREADS=4 OMP_SCHEDULE="dynamic,100" mpirun -np 2 --oversubscribe --bind-to none ./kmeans_hybrid data/blobs_100k_d50.bin 8 50 0 1 results/cent_hyb.bin
    python3 scripts/check.py data/blobs_100k_d50.bin 8 data/blobs_100k_d50.labels results/cent_seq.bin results/cent_mpi.bin results/cent_hyb.bin

## Notes
- The scripts assume a 14-logical-CPU machine. On other hardware, edit the rank/thread
  lists in scripts/bench.sh and scripts/weak.sh.
- All results in the report were measured on one laptop (Intel Core Ultra 7 155U, WSL2),
  with MPI ranks oversubscribed. Timings varied by roughly 10-30% between runs.
- The timed region is the Lloyd loop only; file input and initialization are excluded.
