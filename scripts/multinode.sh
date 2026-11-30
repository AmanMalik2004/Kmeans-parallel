#!/bin/bash
# Multi-node strong-scaling run over a hostfile (lab PCs on one network).
# usage:   bash scripts/multinode.sh DATA K SEED CORES_PER_NODE NODES...
# example: bash scripts/multinode.sh data/blobs_10m_d50.bin 16 1 8 1 2 4
# Needs: ./hosts (one "IP slots=N" line per machine), passwordless SSH from this
# machine, the same Open MPI version, project path and data file on every node.
# Optional: HOSTFILE=other_file, NET="--mca btl_tcp_if_include 192.168.1.0/24 --prtemca oob_tcp_if_include 192.168.1.0/24"
DATA=$1; K=$2; SEED=$3; CPN=$4; shift 4
HOSTFILE=${HOSTFILE:-hosts}
NET=${NET:-}
REPS=${REPS:-3}
export OMP_SCHEDULE="dynamic,100"
echo "nodes,mode,ranks,threads,loop_s,comm_s,inertia"

run() {  # label, then command
    local label=$1; shift
    local best=999999 bcomm="" inertia=""
    for r in $(seq $REPS); do
        out=$("$@")
        t=$(echo "$out" | awk '/loop time/{print $4}')
        c=$(echo "$out" | awk '/loop time/{print $7}')
        inertia=$(echo "$out" | awk '/inertia/{print $3}')
        if awk "BEGIN{exit !($t < $best)}"; then best=$t; bcomm=$c; fi
    done
    echo "$label,$best,$bcomm,$inertia"
}

for n in "$@"; do
    P=$((n * CPN))
    # use only the first n hosts, so an "n nodes" run really stays on n machines
    HF=$(mktemp); head -n $n $HOSTFILE > $HF
    run "$n,mpi,$P,1" mpirun --hostfile $HF -np $P --map-by slot --bind-to none $NET \
        ./kmeans_mpi $DATA $K 10 0 $SEED results/mn_mpi_${n}n.bin
    run "$n,hybrid,$n,$CPN" mpirun --hostfile $HF -np $n --map-by ppr:1:node --bind-to none \
        -x OMP_NUM_THREADS=$CPN -x OMP_SCHEDULE $NET \
        ./kmeans_hybrid $DATA $K 10 0 $SEED results/mn_hyb_${n}n.bin
    rm -f $HF
done
