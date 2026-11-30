#!/bin/bash
# gprof profile of the sequential baseline (where does the time go?).
# Inlining is disabled so sq_dist and the update step show up as separate functions;
# that makes this build slower than the -O2 build used for timing.
# usage: bash scripts/profile.sh data/file.bin K ITERS
DATA=$(realpath $1); K=$2; ITERS=${3:-10}
B=$(mktemp -d)
gcc -O2 -std=gnu11 -pg -fno-inline -fno-inline-small-functions src/kmeans_seq.c -o $B/kmeans_seq_pg -lm
( cd $B && ./kmeans_seq_pg $DATA $K $ITERS 0 1 $B/c.bin > /dev/null )
gprof -b -p $B/kmeans_seq_pg $B/gmon.out | head -20
rm -rf $B
