# HPC AI/ML Training Prototype

This repository provides a small MPI-based GPU training benchmark that fits the CS4374 project goals:

- distributed training across MPI ranks
- flexible dataset support (`synthetic`, `mnist`, `fashion_mnist`, `csv`)
- performance metrics such as throughput, time-to-train, loss, accuracy, and GPU utilization snapshots

The code is intentionally compact so it is easy to deploy on an HPC cluster and easy to explain in a project report.

## Project Layout

- `src/hpc_ai_benchmark/train.py` - main MPI training entrypoint
- `src/hpc_ai_benchmark/data.py` - dataset loading and rank-aware partitioning
- `src/hpc_ai_benchmark/distributed.py` - MPI helpers and gradient averaging
- `src/hpc_ai_benchmark/model.py` - configurable MLP baseline
- `configs/` - example experiment configs
- `scripts/run_cluster.sh` - sample cluster launch script

## Environment Setup

Create an environment on the cluster and install the package:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
```

If your cluster already provides PyTorch or CUDA-enabled modules, load those first and then run `pip install -e .`.

## Running Locally

Synthetic benchmark:

```bash
mpirun -np 2 python -m hpc_ai_benchmark.train --config configs/synthetic.json
```

MNIST benchmark:

```bash
mpirun -np 2 python -m hpc_ai_benchmark.train --config configs/mnist.json
```

CSV benchmark:

```bash
mpirun -np 2 python -m hpc_ai_benchmark.train --dataset csv --csv-path data/train.csv --input-dim 128 --num-classes 10
```

Generate a sample CSV dataset first if needed:

```bash
python scripts/make_sample_csv.py --output data/train.csv --samples 5000 --features 32 --classes 4
mpirun -np 2 python -m hpc_ai_benchmark.train --dataset csv --csv-path data/train.csv
```

## Cluster Execution

The sample script in `scripts/run_cluster.sh` assumes:

- MPI is already configured
- each MPI rank should use one GPU
- the cluster scheduler exports rank-local GPU visibility or CUDA is available on all nodes

Typical usage:

```bash
sbatch scripts/run_cluster.sh
```

Or directly:

```bash
mpirun -np 4 python -m hpc_ai_benchmark.train --config configs/synthetic.json
```

## What Gets Reported

Each run writes a JSON file under `outputs/` containing:

- world size and device mapping
- epoch timing
- samples/sec throughput
- training and validation metrics
- GPU memory and utilization snapshots when `nvidia-smi` is available

This gives you a clean starting point for experiments on:

- scalability as ranks increase
- impact of dataset format and size
- training bottlenecks due to I/O or communication
- accuracy vs. time tradeoffs

## Suggested Next Experiments

For the final project, you can compare:

1. `synthetic` vs. `csv` input to show I/O overhead
2. different batch sizes and numbers of MPI ranks
3. `mnist` vs. `fashion_mnist` to test workload portability
4. local SSD vs. network storage for CSV input
