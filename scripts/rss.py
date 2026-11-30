# Runs a command and prints its peak resident memory (KiB) to stderr as "maxrss_kb N".
# Used under mpirun so every rank reports its own peak: mpirun -np 4 python3 scripts/rss.py ./kmeans_mpi ...
import resource, subprocess, sys

rc = subprocess.call(sys.argv[1:])
print("maxrss_kb", resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss, file=sys.stderr, flush=True)
sys.exit(rc)
