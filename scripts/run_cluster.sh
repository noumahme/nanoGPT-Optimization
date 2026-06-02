#!/bin/bash
# Example SLURM batch script for an MPI-enabled GPU cluster.

#SBATCH --job-name=hpc-ml-benchmark
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --time=00:15:00
#SBATCH --output=outputs/slurm-%j.out

set -euo pipefail

module purge
# module load cuda
# module load openmpi
# module load python

source .venv/bin/activate

export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"

mpirun -np 4 python -m hpc_ai_benchmark.train --config configs/synthetic.json

