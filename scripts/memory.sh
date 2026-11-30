#!/bin/bash
# Total peak memory (sum of every rank's max RSS) for each ranks x threads layout.
# usage: bash scripts/memory.sh data/file.bin K SEED
DATA=$1; K=$2; SEED=${3:-1}
export OMP_SCHEDULE="dynamic,100"
echo "version,ranks,threads,total_rss_mib,max_rank_rss_mib,data_mib"
N_D=$(python3 -c "import numpy as np,sys; n,d=np.fromfile(sys.argv[1],dtype=np.int64,count=2); print(n*d*4/2**20)" $DATA)

measure() {  # label, then command; sums the maxrss lines printed by rss.py
    local label=$1; shift
    "$@" 2>&1 >/dev/null | awk -v l="$label" -v d="$N_D" '
        /^maxrss_kb/ { s += $2; if ($2 > m) m = $2 }
        END { printf "%s,%.0f,%.0f,%.0f\n", l, s/1024, m/1024, d }'
}

measure "seq,1,1" python3 scripts/rss.py ./kmeans_seq $DATA $K 3 0 $SEED results/c.bin
for p in 2 4 7 14; do
    measure "mpi,$p,1" mpirun -np $p --oversubscribe --bind-to none python3 scripts/rss.py ./kmeans_mpi $DATA $K 3 0 $SEED results/c.bin
done
for cfg in "1 14" "2 7" "7 2" "14 1"; do
    set -- $cfg
    measure "hybrid,$1,$2" env OMP_NUM_THREADS=$2 mpirun -np $1 --oversubscribe --bind-to none python3 scripts/rss.py ./kmeans_hybrid $DATA $K 3 0 $SEED results/c.bin
done
