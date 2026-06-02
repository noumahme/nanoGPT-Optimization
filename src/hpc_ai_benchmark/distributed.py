from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass

import numpy as np
import torch
from mpi4py import MPI


@dataclass
class DistributedContext:
    comm: MPI.Comm
    rank: int
    world_size: int
    local_rank: int
    device: torch.device


def initialize_distributed() -> DistributedContext:
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    world_size = comm.Get_size()
    local_rank = int(
        os.environ.get("OMPI_COMM_WORLD_LOCAL_RANK")
        or os.environ.get("MPI_LOCALRANKID")
        or rank
    )

    if torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        device_index = local_rank % max(1, device_count)
        torch.cuda.set_device(device_index)
        device = torch.device(f"cuda:{device_index}")
    else:
        device = torch.device("cpu")

    return DistributedContext(
        comm=comm,
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
        device=device,
    )


def average_gradients(model: torch.nn.Module, comm: MPI.Comm, world_size: int) -> None:
    for parameter in model.parameters():
        if parameter.grad is None:
            continue
        grad = parameter.grad.detach().cpu().numpy()
        reduced = np.zeros_like(grad)
        comm.Allreduce(grad, reduced, op=MPI.SUM)
        reduced /= world_size
        parameter.grad.copy_(torch.from_numpy(reduced).to(parameter.grad.device))


def allreduce_scalar(value: float, comm: MPI.Comm, op: MPI.Op = MPI.SUM) -> float:
    buffer = np.array(value, dtype=np.float64)
    output = np.array(0.0, dtype=np.float64)
    comm.Allreduce(buffer, output, op=op)
    return float(output.item())


def barrier(comm: MPI.Comm) -> None:
    comm.Barrier()


def query_gpu_stats(device: torch.device) -> dict[str, float] | None:
    if device.type != "cuda":
        return None
    index = device.index or 0
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                f"--id={index}",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        util, mem_used, mem_total = [float(part.strip()) for part in result.stdout.strip().split(",")]
        return {
            "gpu_utilization_pct": util,
            "memory_used_mb": mem_used,
            "memory_total_mb": mem_total,
        }
    except Exception:
        return None

