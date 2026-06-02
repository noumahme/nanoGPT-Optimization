from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import TrainConfig
from .data import build_dataloader, build_datasets
from .distributed import (
    allreduce_scalar,
    average_gradients,
    barrier,
    initialize_distributed,
    query_gpu_stats,
)
from .model import MLPClassifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MPI-based distributed training benchmark")
    parser.add_argument("--config", type=str, default=None, help="Path to a JSON config file")
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--csv-path", type=str, default=None)
    parser.add_argument("--label-column", type=str, default=None)
    parser.add_argument("--input-dim", type=int, default=None)
    parser.add_argument("--num-classes", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def load_config(args: argparse.Namespace) -> TrainConfig:
    config = TrainConfig.from_json(args.config) if args.config else TrainConfig()
    return config.merge_overrides(
        {
            "dataset": args.dataset,
            "csv_path": args.csv_path,
            "label_column": args.label_column,
            "input_dim": args.input_dim,
            "num_classes": args.num_classes,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "seed": args.seed,
        }
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    loss_fn: nn.Module,
) -> tuple[float, float, int]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    with torch.no_grad():
        for features, labels in dataloader:
            features = features.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(features)
            loss = loss_fn(logits, labels)
            total_loss += float(loss.item()) * labels.size(0)
            total_correct += int((logits.argmax(dim=1) == labels).sum().item())
            total_samples += int(labels.size(0))
    return total_loss, float(total_correct), total_samples


def main() -> None:
    args = parse_args()
    config = load_config(args)
    dist = initialize_distributed()
    set_seed(config.seed + dist.rank)
    bundle = build_datasets(config)

    model = MLPClassifier(
        input_dim=bundle.input_dim,
        hidden_dims=config.hidden_dims,
        num_classes=bundle.num_classes,
    ).to(dist.device)
    optimizer = torch.optim.SGD(model.parameters(), lr=config.learning_rate)
    loss_fn = nn.CrossEntropyLoss()

    history: list[dict[str, float]] = []
    total_train_start = time.perf_counter()

    for epoch in range(config.epochs):
        barrier(dist.comm)
        train_loader = build_dataloader(
            bundle.train,
            batch_size=config.batch_size,
            rank=dist.rank,
            world_size=dist.world_size,
            seed=config.seed,
            epoch=epoch,
            shuffle=True,
        )
        val_loader = build_dataloader(
            bundle.val,
            batch_size=config.batch_size,
            rank=dist.rank,
            world_size=dist.world_size,
            seed=config.seed,
            epoch=epoch,
            shuffle=False,
        )

        model.train()
        epoch_start = time.perf_counter()
        train_loss_local = 0.0
        train_correct_local = 0
        train_samples_local = 0

        for features, labels in train_loader:
            features = features.to(dist.device, non_blocking=True)
            labels = labels.to(dist.device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = loss_fn(logits, labels)
            loss.backward()
            average_gradients(model, dist.comm, dist.world_size)
            optimizer.step()

            train_loss_local += float(loss.item()) * labels.size(0)
            train_correct_local += int((logits.argmax(dim=1) == labels).sum().item())
            train_samples_local += int(labels.size(0))

        epoch_time = time.perf_counter() - epoch_start
        val_loss_local, val_correct_local, val_samples_local = evaluate(
            model=model,
            dataloader=val_loader,
            device=dist.device,
            loss_fn=loss_fn,
        )

        train_loss = allreduce_scalar(train_loss_local, dist.comm) / max(
            1.0, allreduce_scalar(train_samples_local, dist.comm)
        )
        train_accuracy = allreduce_scalar(train_correct_local, dist.comm) / max(
            1.0, allreduce_scalar(train_samples_local, dist.comm)
        )
        val_loss = allreduce_scalar(val_loss_local, dist.comm) / max(
            1.0, allreduce_scalar(val_samples_local, dist.comm)
        )
        val_accuracy = allreduce_scalar(val_correct_local, dist.comm) / max(
            1.0, allreduce_scalar(val_samples_local, dist.comm)
        )
        samples_processed = allreduce_scalar(train_samples_local, dist.comm)
        throughput = samples_processed / max(epoch_time, 1e-8)

        gpu_stats = query_gpu_stats(dist.device)
        history.append(
            {
                "epoch": epoch + 1,
                "epoch_time_sec": epoch_time,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
                "throughput_samples_per_sec": throughput,
                **(gpu_stats or {}),
            }
        )

        if dist.rank == 0:
            print(
                f"Epoch {epoch + 1}/{config.epochs} | "
                f"time={epoch_time:.2f}s | train_loss={train_loss:.4f} | "
                f"train_acc={train_accuracy:.4f} | val_acc={val_accuracy:.4f} | "
                f"throughput={throughput:.2f} samples/s"
            )

    total_time = time.perf_counter() - total_train_start
    report = {
        "config": asdict(config),
        "resolved_dataset": {
            "input_dim": bundle.input_dim,
            "num_classes": bundle.num_classes,
        },
        "world_size": dist.world_size,
        "device": str(dist.device),
        "total_time_sec": total_time,
        "history": history,
    }

    if dist.rank == 0:
        output_dir = Path(config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = int(time.time())
        output_path = output_dir / f"report-ws{dist.world_size}-{config.dataset}-{timestamp}.json"
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved report to {output_path}")


if __name__ == "__main__":
    main()
