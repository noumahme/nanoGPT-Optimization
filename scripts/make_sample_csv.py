from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic CSV classification dataset")
    parser.add_argument("--output", type=str, default="data/train.csv")
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--features", type=int, default=32)
    parser.add_argument("--classes", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    centers = rng.normal(size=(args.classes, args.features))
    labels = rng.integers(0, args.classes, size=args.samples)
    features = centers[labels] + 0.30 * rng.normal(size=(args.samples, args.features))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [f"f{i}" for i in range(args.features)] + ["label"]
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row, label in zip(features, labels):
            record = {f"f{i}": float(value) for i, value in enumerate(row)}
            record["label"] = int(label)
            writer.writerow(record)

    print(f"Wrote sample dataset to {output}")


if __name__ == "__main__":
    main()
