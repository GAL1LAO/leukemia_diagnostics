"""Compute a DinoBloom embedding for every crop in ``crops.csv``.

Output: ``outputs/feature_extraction/embeddings/<name>.npz`` with arrays
``embeddings`` (N x D, float32) and ``cell_id`` (N).

Example::

    python -m feature_extraction.embed --size s
    python -m feature_extraction.embed --size b --backend timm --batch-size 64
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .config import OUTPUT_DIR
from .dinobloom import DinoBloom, best_device, preprocess


class CropDataset(Dataset):
    def __init__(self, paths: list[str]):
        self.paths = paths
        self.transform = preprocess()

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> torch.Tensor:
        return self.transform(Image.open(self.paths[i]).convert("RGB"))


def embed_paths(
    model: DinoBloom, paths: list[str], batch_size: int, workers: int, device
) -> np.ndarray:
    loader = DataLoader(CropDataset(paths), batch_size=batch_size, num_workers=workers)
    model.to(device)
    chunks = []
    start = time.time()
    for i, batch in enumerate(loader, 1):
        chunks.append(model(batch.to(device)).float().cpu().numpy())
        if i % 20 == 0 or i == len(loader):
            done = min(i * batch_size, len(paths))
            print(f"  {done}/{len(paths)} crops, {time.time() - start:.0f}s")
    return np.concatenate(chunks).astype(np.float32)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="DinoBloom embeddings of crops")
    parser.add_argument("--crops", default=OUTPUT_DIR / "crops.csv")
    parser.add_argument("--size", default="s", choices=["s", "b", "l", "g"])
    parser.add_argument(
        "--backend", default="zenodo", choices=["zenodo", "hf", "timm", "random"]
    )
    parser.add_argument("--pooling", default="cls", choices=["cls", "cls+mean"])
    parser.add_argument("--weights", help="local DinoBloom .pth (skips download)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default=None, help="cpu, cuda or mps")
    parser.add_argument("--name", help="output name, default dinobloom-<size>")
    args = parser.parse_args(argv)

    crops = pd.read_csv(args.crops)
    device = torch.device(args.device) if args.device else best_device()
    model = DinoBloom(args.size, args.backend, args.pooling, args.weights)
    print(f"DinoBloom-{args.size.upper()} ({args.backend}), dim {model.dim}, {device}")

    embeddings = embed_paths(
        model, crops.crop_path.tolist(), args.batch_size, args.workers, device
    )

    name = args.name or f"dinobloom-{args.size}"
    if args.backend == "random":
        name += "-random"
    out = OUTPUT_DIR / "embeddings" / f"{name}.npz"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, embeddings=embeddings, cell_id=crops.cell_id.to_numpy().astype(str)
    )
    print(f"{embeddings.shape} -> {out}")


if __name__ == "__main__":
    main()
