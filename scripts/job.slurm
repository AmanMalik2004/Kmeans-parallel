#!/bin/bash
# Slurm job for an HPC cluster: hybrid = 1 rank per node x all cores as threads.
# Submit with: sbatch --nodes=1 scripts/job.slurm   (then --nodes=2, --nodes=4)
# For MPI-only, change to --ntasks-per-node=16 --cpus-per-task=1 and ./kmeans_mpi.
#SBATCH --job-name=kmeans
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:30:00
#SBATCH --output=results/slurm-%j.out
module load openmpi 2>/dev/null   # module name differs per cluster: check `module avail`
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OMP_SCHEDULE=dynamic,100
echo "nodes=$SLURM_JOB_NUM_NODES hosts=$SLURM_JOB_NODELIST"
srun ./kmeans_hybrid data/blobs_10m_d50.bin 16 10 0 1 results/hpc_${SLURM_JOB_NUM_NODES}n.bin
