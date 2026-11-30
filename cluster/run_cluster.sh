#!/bin/bash
# Emulated 4-node cluster on one laptop (Docker). Each node: 3 pinned CPUs, own memory
# limit, own filesystem, eth0 shaped to 1 Gbit/s + 0.1 ms one-way delay (tc netem).
# This is an EMULATION: all nodes share one physical CPU package and memory bus.
# Output: $OUT/*.csv / *.txt   Log: $OUT/cluster.log
set -u
export MSYS_NO_PATHCONV=1   # Git Bash on Windows: don't rewrite /home/... container paths
cd "$(dirname "$0")"
docker build -q -t kmeans-node -f Dockerfile .. > /dev/null
OUT=${OUT:-out}; mkdir -p $OUT
LOG=$OUT/cluster.log; : > $LOG
NODES="kn1 kn2 kn3 kn4"
CPUSETS=("0-2" "3-5" "6-8" "9-11")
step() { echo "[$(date +%H:%M:%S)] $*" | tee -a $LOG; }
on() { local n=$1; shift; docker exec -u mpi -w /home/mpi/kmeans-parallel $n bash -c "$*"; }
# between nodes MPI uses TCP over eth0; ranks on the same node keep shared memory (as on a real cluster)
NET="--mca btl_tcp_if_include eth0 --mca oob_tcp_if_include eth0"

step "start cluster"
for n in $NODES; do docker rm -f $n > /dev/null 2>&1; done
docker network rm kmnet > /dev/null 2>&1
docker network create kmnet > /dev/null
i=0
for n in $NODES; do
    docker run -d --name $n --hostname $n --network kmnet --cap-add NET_ADMIN \
        --cpuset-cpus ${CPUSETS[$i]} --memory 3g --memory-swap 3g kmeans-node > /dev/null
    i=$((i+1))
done
sleep 3
for n in $NODES; do docker exec $n tc qdisc add dev eth0 root netem rate 1gbit delay 100us; done
printf "kn1 slots=3\nkn2 slots=3\nkn3 slots=3\nkn4 slots=3\n" > $OUT/hosts
docker cp $OUT/hosts kn1:/home/mpi/kmeans-parallel/hosts
docker exec kn1 chown mpi:mpi /home/mpi/kmeans-parallel/hosts
on kn1 "mpirun --hostfile hosts -np 4 --map-by ppr:1:node hostname" | tee -a $LOG

step "ping (emulated link)"
on kn1 "ping -c 5 -q kn2 2>/dev/null || true" >> $LOG 2>&1
docker exec kn1 bash -c "tc qdisc show dev eth0" | tee -a $LOG

step "generate 10M x 50 on every node (deterministic, same seed)"
for n in $NODES; do on $n "./gen_data 10000000 50 16 1.0 42 data/blobs_10m_d50 > /dev/null" & done; wait
for n in $NODES; do echo "$n $(on $n 'sha256sum data/blobs_10m_d50.bin' | cut -c1-64)"; done | tee $OUT/sha256_nodes.txt | tee -a $LOG

step "scaling over emulated 1 GbE: 1, 2, 4 nodes x 3 cores"
on kn1 "NET='$NET' REPS=3 bash scripts/multinode.sh data/blobs_10m_d50.bin 16 1 3 1 2 4" 2>/dev/null | tee $OUT/multinode_10m_d50.csv | tee -a $LOG

step "same 4-node runs with the link NOT shaped (container bridge only)"
for n in $NODES; do docker exec $n tc qdisc del dev eth0 root; done
on kn1 "NET='$NET' REPS=3 bash scripts/multinode.sh data/blobs_10m_d50.bin 16 1 3 4" 2>/dev/null | tee $OUT/multinode_10m_d50_unshaped.csv | tee -a $LOG
for n in $NODES; do docker exec $n tc qdisc add dev eth0 root netem rate 1gbit delay 100us; done

step "multi-node centroids vs each other (copy out)"
for f in mn_mpi_1n mn_mpi_4n mn_hyb_1n mn_hyb_4n; do docker cp kn1:/home/mpi/kmeans-parallel/results/$f.bin $OUT/$f.bin; done

step "node info"
docker exec kn1 bash -c "nproc; lscpu | grep 'Model name'; cat /sys/fs/cgroup/cpuset.cpus.effective" | tee $OUT/node_info.txt | tee -a $LOG

step "tear down"
for n in $NODES; do docker rm -f $n > /dev/null; done
docker network rm kmnet > /dev/null

step "memory test on fresh nodes (1 GiB per node, 2 GB dataset)"
bash memdemo.sh | tee -a $LOG
step "DONE"
