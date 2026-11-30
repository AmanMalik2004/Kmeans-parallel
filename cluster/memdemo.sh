#!/bin/bash
# "Dataset larger than one node's memory" test on the emulated cluster.
# 4 fresh nodes; data generated under a 3 GiB limit, then every node limited to 1 GiB.
# Peak memory is measured per process with /usr/bin/time (container peaks would include data generation).
set -u
export MSYS_NO_PATHCONV=1
cd "$(dirname "$0")"
OUT=out; mkdir -p $OUT
NODES="kn1 kn2 kn3 kn4"; CPUSETS=("0-2" "3-5" "6-8" "9-11")
on() { local n=$1; shift; docker exec -u mpi -w /home/mpi/kmeans-parallel $n bash -c "$*"; }
NET="--mca btl_tcp_if_include eth0 --mca oob_tcp_if_include eth0"
oomk() { docker exec $1 cat /sys/fs/cgroup/memory.events | grep -E '^oom_kill ' | cut -d' ' -f2; }

for n in $NODES; do docker rm -f $n > /dev/null 2>&1; done
docker network rm kmnet > /dev/null 2>&1; docker network create kmnet > /dev/null
i=0
for n in $NODES; do
    docker run -d --name $n --hostname $n --network kmnet --cap-add NET_ADMIN --cpuset-cpus ${CPUSETS[$i]} \
        --memory 3g --memory-swap 3g kmeans-node > /dev/null; i=$((i+1))
done
sleep 3
for n in $NODES; do docker exec $n tc qdisc add dev eth0 root netem rate 1gbit delay 100us; done
printf "kn1 slots=3\nkn2 slots=3\nkn3 slots=3\nkn4 slots=3\n" > $OUT/hosts
printf "kn1 slots=3\n" > $OUT/hosts1
for f in hosts hosts1; do docker cp $OUT/$f kn1:/home/mpi/kmeans-parallel/$f; docker exec kn1 chown mpi:mpi /home/mpi/kmeans-parallel/$f; done
for n in $NODES; do on $n "./gen_data 10000000 50 16 1.0 42 data/blobs_10m_d50 > /dev/null" & done; wait
for n in $NODES; do docker exec $n sync; docker exec $n sh -c 'echo 1 > /proc/sys/vm/drop_caches' 2>/dev/null; done
for n in $NODES; do docker update --memory 1g --memory-swap 1g $n > /dev/null; done

{
echo "Each node limited to 1 GiB (memory and swap). Dataset: 10M x 50 float32 = 2,000,000,016 bytes (1907 MiB)."
echo
echo "== 1 node: 1 rank x 3 threads =="
before=$(oomk kn1)
on kn1 "OMP_NUM_THREADS=3 timeout 600 mpirun --hostfile hosts1 -np 1 $NET /usr/bin/time -f 'rank peak RSS: %M KiB' ./kmeans_hybrid data/blobs_10m_d50.bin 16 10 0 1 results/mem1.bin 2>&1 | grep -vE 'help|Sorry|^-+\$' | tail -8; echo exit=\${PIPESTATUS[0]}"
after=$(oomk kn1)
echo "kn1 OOM kills during this run: $((after - before))"
echo
echo "== 4 nodes: 4 ranks x 3 threads (one rank per node) =="
for n in $NODES; do eval "b_$n=$(oomk $n)"; done
on kn1 "timeout 600 mpirun --hostfile hosts -np 4 --map-by ppr:1:node -x OMP_NUM_THREADS=3 $NET /usr/bin/time -f 'rank peak RSS: %M KiB' ./kmeans_hybrid data/blobs_10m_d50.bin 16 10 0 1 results/mem4.bin 2>&1 | grep -vE 'help|Sorry|^-+\$'; echo exit=\${PIPESTATUS[0]}"
for n in $NODES; do eval "a=\$(oomk $n); b=\$b_$n"; echo "$n OOM kills during this run: $((a - b))"; done
} 2>&1 | tee $OUT/memory_demo.txt

docker cp kn1:/home/mpi/kmeans-parallel/results/mem4.bin $OUT/mem4.bin 2>/dev/null
for n in $NODES; do docker rm -f $n > /dev/null; done
docker network rm kmnet > /dev/null
echo DONE
