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
    scripts/             bench.sh, sched.sh, weak.sh, sweep16.sh, memory.sh, profile.sh,
                         multinode.sh, job.slurm, convert_glove.py, convert_covtype.py,
                         glove_clusters.py, check.py, plot.py, plot_extra.py, get_data.sh
    cluster/             Dockerfile + run_cluster.sh: emulated 4-node cluster on one machine
    data/ results/       datasets (not in git, see "Get the data") and measured outputs
    report/              final report (PDC_PROJECT_REPORT_v2.docx)

## Build
    gcc -O2 -std=gnu11 src/gen_data.c -o gen_data -lm
    gcc -O2 -std=gnu11 src/kmeans_seq.c -o kmeans_seq -lm
    mpicc -O2 -std=gnu11 src/kmeans_mpi.c -o kmeans_mpi -lm
    mpicc -fopenmp -O2 -std=gnu11 src/kmeans_hybrid.c -o kmeans_hybrid -lm

## Get the data
The datasets (about 10.5 GB) are too big for git, so they are attached to the
[`data-v1` release](https://github.com/AmanMalik2004/Kmeans-parallel/releases/tag/data-v1).
Download all of them, or only some, and verify their checksums:

    bash scripts/get_data.sh                          # everything
    bash scripts/get_data.sh glove_300d covtype_d54   # only the real datasets

| File | Points x dims | Source |
|------|---------------|--------|
| blobs_100k_d50 | 100K x 50 | synthetic, correctness test |
| blobs_1m_d50 (Dataset A) | 1M x 50 | synthetic |
| blobs_500k_d300 (Dataset B) | 500K x 300 | synthetic |
| blobs_5m_d50, blobs_10m_d50 | 5M / 10M x 50 | synthetic |
| blobs_1m_d768 | 1M x 768 | synthetic (3 parts on the release) |
| weak_*_d50 | 100K-1.4M x 50 | synthetic, weak scaling |
| glove_300d (+ .words) | 400K x 300 | GloVe 6B word embeddings (Stanford NLP, PDDL) |
| glove42b_300d (+ .words) | 1,917,495 x 300 | GloVe 42B (Common Crawl, PDDL; 2 parts on the release) |
| covtype_d54 | 581,012 x 54 | UCI Covertype (CC BY 4.0), standardized |

You can also rebuild everything yourself: every synthetic file regenerates bit-for-bit with
`gen_data` (below), and the real ones come from their public sources via
`scripts/convert_glove.py` and `scripts/convert_covtype.py`.

## Generate data
Usage: ./gen_data N D K sigma seed out_prefix

    mkdir -p data results
    ./gen_data 1000000 50 16 1.0 42 data/blobs_1m_d50       # Dataset A
    ./gen_data 500000 300 16 1.0 42 data/blobs_500k_d300    # Dataset B
    ./gen_data 100000 50 8 1.0 42 data/blobs_100k_d50       # correctness test
    ./gen_data 5000000  50  16 1.0 42 data/blobs_5m_d50      # large scale
    ./gen_data 10000000 50  16 1.0 42 data/blobs_10m_d50
    ./gen_data 1000000  768 16 1.0 42 data/blobs_1m_d768

Real data (needs internet; GloVe 6B is an 862 MB download, GloVe 42B 1.9 GB):

    mkdir -p raw
    wget -O raw/glove.6B.zip https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip
    python3 scripts/convert_glove.py raw/glove.6B.zip data/glove_300d
    wget -O raw/glove.42B.300d.zip https://huggingface.co/stanfordnlp/glove/resolve/main/glove.42B.300d.zip
    python3 scripts/convert_glove.py raw/glove.42B.300d.zip data/glove42b_300d
    python3 scripts/convert_covtype.py data/covtype_d54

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

Pass `-` instead of a labels file for data without ground truth (GloVe).

Real data and large scale (same bench.sh, 3 repetitions):

    bash scripts/bench.sh data/glove_300d.bin 16 10 3 1  > results/real_glove_300d.csv
    bash scripts/bench.sh data/covtype_d54.bin 16 10 3 1 > results/real_covtype_d54.csv
    bash scripts/bench.sh data/blobs_5m_d50.bin 16 10 3 1  > results/big_5m_d50.csv
    bash scripts/bench.sh data/blobs_10m_d50.bin 16 10 3 1 > results/big_10m_d50.csv
    bash scripts/bench.sh data/blobs_1m_d768.bin 16 10 3 2 > results/big_1m_d768.csv
    python3 scripts/glove_clusters.py data/glove_300d results/glove_hyb.bin 16 > results/glove_clusters.csv

The proposal's 16-worker sweep, memory footprint per layout, and a gprof profile:

    bash scripts/sweep16.sh data/blobs_1m_d50.bin 16 10 3 1 > results/sweep16_1m_d50.csv
    bash scripts/memory.sh data/blobs_1m_d768.bin 16 2      > results/memory_1m_d768.csv
    bash scripts/profile.sh data/blobs_1m_d50.bin 16 10     > results/gprof_seq_1m_d50.txt

## Multi-node
On real machines (lab PCs on one network): same user, same project path, same Open MPI
version and passwordless SSH on every node; generate the data on each node (gen_data is
deterministic) and list the machines in `hosts` as `IP slots=N`. Then:

    bash scripts/multinode.sh data/blobs_10m_d50.bin 16 1 8 1 2 4 > results/multinode_10m_d50.csv

On a Slurm cluster: `sbatch --nodes=2 scripts/job.slurm`.

Without physical machines, `cluster/run_cluster.sh` builds an emulated 4-node cluster with
Docker (each node: 3 pinned CPUs, its own memory limit and disk, a 1 Gbit/s + 0.1 ms link via
tc netem) and runs the same multinode.sh over SSH, plus a memory test where the dataset does
not fit in one node. Run it from a shell with Docker available:

    bash cluster/run_cluster.sh      # results in cluster/out/

All emulated nodes share one CPU package and memory bus, so it shows the multi-node code path,
the network cost and the memory distribution, not the speed of a real cluster.

## Notes
- The scripts assume a 14-logical-CPU machine. On other hardware, edit the rank/thread
  lists in scripts/bench.sh and scripts/weak.sh.
- All results in the report were measured on one laptop (Intel Core Ultra 7 155U, WSL2),
  with MPI ranks oversubscribed. Timings varied by roughly 10-30% between runs.
- The timed region is the Lloyd loop only; file input and initialization are excluded.
