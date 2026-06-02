from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from .config import TrainConfig


class SyntheticClassificationDataset(Dataset):
    def __init__(self, samples: int, input_dim: int, num_classes: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        centers = rng.normal(size=(num_classes, input_dim)).astype(np.float32)
        labels = rng.integers(low=0, high=num_classes, size=samples, endpoint=False)
        features = centers[labels] + 0.25 * rng.normal(size=(samples, input_dim)).astype(np.float32)
        self.features = torch.from_numpy(features)
        self.labels = torch.from_numpy(labels.astype(np.int64))

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[index], self.labels[index]


class CSVDataset(Dataset):
    def __init__(self, csv_path: str | Path, label_column: str) -> None:
        rows: list[list[float]] = []
        labels: list[int] = []
        with Path(csv_path).open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or label_column not in reader.fieldnames:
                raise ValueError(f"CSV must include label column '{label_column}'.")
            feature_columns = [name for name in reader.fieldnames if name != label_column]
            for row in reader:
                labels.append(int(float(row[label_column])))
                rows.append([float(row[name]) for name in feature_columns])
        self.features = torch.tensor(rows, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.int64)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[index], self.labels[index]


@dataclass
class DatasetBundle:
    train: Dataset
    val: Dataset
    input_dim: int
    num_classes: int


def build_datasets(config: TrainConfig) -> DatasetBundle:
    dataset_name = config.dataset.lower()
    if dataset_name == "synthetic":
        return DatasetBundle(
            train=SyntheticClassificationDataset(
                samples=config.train_samples,
                input_dim=config.input_dim,
                num_classes=config.num_classes,
                seed=config.seed,
            ),
            val=SyntheticClassificationDataset(
                samples=config.val_samples,
                input_dim=config.input_dim,
                num_classes=config.num_classes,
                seed=config.seed + 1,
            ),
            input_dim=config.input_dim,
            num_classes=config.num_classes,
        )

    if dataset_name in {"mnist", "fashion_mnist"}:
        transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Lambda(lambda x: torch.flatten(x)),
            ]
        )
        dataset_cls = datasets.MNIST if dataset_name == "mnist" else datasets.FashionMNIST
        train = dataset_cls(root="data", train=True, download=True, transform=transform)
        val = dataset_cls(root="data", train=False, download=True, transform=transform)
        return DatasetBundle(train=train, val=val, input_dim=28 * 28, num_classes=10)

    if dataset_name == "csv":
        if not config.csv_path:
            raise ValueError("--csv-path is required when dataset=csv.")
        full_dataset = CSVDataset(config.csv_path, config.label_column)
        val_size = max(1, int(0.2 * len(full_dataset)))
        train_size = len(full_dataset) - val_size
        generator = torch.Generator().manual_seed(config.seed)
        train, val = torch.utils.data.random_split(
            full_dataset,
            [train_size, val_size],
            generator=generator,
        )
        return DatasetBundle(
            train=train,
            val=val,
            input_dim=full_dataset.features.shape[1],
            num_classes=int(full_dataset.labels.max().item()) + 1,
        )

    raise ValueError(f"Unsupported dataset '{config.dataset}'.")


def rank_subset(dataset: Dataset, rank: int, world_size: int, seed: int, epoch: int) -> Subset:
    generator = torch.Generator().manual_seed(seed + epoch)
    indices = torch.randperm(len(dataset), generator=generator).tolist()
    shard = indices[rank::world_size]
    return Subset(dataset, shard)


def build_dataloader(
    dataset: Dataset,
    batch_size: int,
    rank: int,
    world_size: int,
    seed: int,
    epoch: int,
    shuffle: bool,
) -> DataLoader:
    subset = rank_subset(dataset, rank, world_size, seed, epoch) if shuffle else Subset(
        dataset, list(range(rank, len(dataset), world_size))
    )
    return DataLoader(subset, batch_size=batch_size, shuffle=False, drop_last=False)

