from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class TrainConfig:
    dataset: str = "synthetic"
    csv_path: str | None = None
    label_column: str = "label"
    input_dim: int = 256
    hidden_dims: list[int] = field(default_factory=lambda: [512, 256])
    num_classes: int = 10
    train_samples: int = 24000
    val_samples: int = 6000
    batch_size: int = 128
    epochs: int = 5
    learning_rate: float = 0.01
    seed: int = 42
    output_dir: str = "outputs"

    @classmethod
    def from_json(cls, path: str | Path) -> "TrainConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)

    def merge_overrides(self, overrides: dict[str, Any]) -> "TrainConfig":
        base = asdict(self)
        for key, value in overrides.items():
            if value is not None and key in base:
                base[key] = value
        return TrainConfig(**base)

