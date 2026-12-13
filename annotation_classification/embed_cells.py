"""Turn each cell crop into a feature vector with DinoBloom.

    python annotation_classification/embed_cells.py

DinoBloom is a vision transformer trained by self-supervision on ~380k single
cell images from blood and bone marrow smears. We do not train it and we do not
change it: it is used frozen, as a fixed function from a cell image to 768
numbers. Those numbers are the "features" of the feature extraction step, and
the classifier in the next script is trained on them.

Reason for doing it this way: we have 237 labelled cells. That is far too few
to train an image model, but plenty to fit a classifier on top of good
pre-computed features.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
CELLS_CSV = REPO_ROOT / "outputs" / "cells.csv"
CROP_ROOT = REPO_ROOT / "outputs" / "crops"

# DinoBloom comes in four sizes. Change DINOBLOOM_SIZE, or pass ``size=`` to
# load_model, and everything follows: the weights, the feature dimension, the
# name of the output file and the block cache.
DINOBLOOM_SIZES = {
    "S": ("hf-hub:1aurent/vit_small_patch14_224.dinobloom", 384),
    "B": ("hf-hub:1aurent/vit_base_patch14_224.dinobloom", 768),
    "L": ("hf-hub:1aurent/vit_large_patch14_224.dinobloom", 1024),
    "G": ("hf-hub:1aurent/vit_giant_patch14_224.dinobloom", 1536),
}

DINOBLOOM_SIZE = "B"
MODEL_NAME, FEATURE_DIM = DINOBLOOM_SIZES[DINOBLOOM_SIZE]


def model_name(size: str | None = None) -> str:
    """Hub id of one size. Raises on an unknown letter instead of guessing."""
    key = (size or DINOBLOOM_SIZE).upper()
    if key not in DINOBLOOM_SIZES:
        raise ValueError(f"unknown DinoBloom size {key!r}, pick one of SBLG")
    return DINOBLOOM_SIZES[key][0]


def embeddings_name(size: str | None = None) -> str:
    """embeddings.npz for B, embeddings_L.npz for L, and so on.

    B keeps the plain name so everything written before the sizes were a
    parameter still points at the file it always did.
    """
    key = (size or DINOBLOOM_SIZE).upper()
    return "embeddings.npz" if key == "B" else f"embeddings_{key}.npz"


def cache_name(size: str | None = None) -> str:
    """Block cache folder of one size.

    One folder per size, because the cache is keyed by the list of crop paths
    and that list does not change when the model does: a shared folder would
    hand the L run the blocks the B run had already written.
    """
    key = (size or DINOBLOOM_SIZE).upper()
    return "embedding_parts" if key == "B" else f"embedding_parts_{key}"


OUT_NPZ = REPO_ROOT / "outputs" / embeddings_name()

# The checkpoint is named 224, but its config inherits DINOv2's default of 518.
# We pin 224 to match the name; 518 is reported to score slightly better and is
# worth trying later as an ablation.
IMG_SIZE = 224
BATCH_SIZE = 32


def pick_device() -> str:
    """Apple Silicon GPU if present, otherwise CPU."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_model(device: str, size: str | None = None):
    """Load DinoBloom frozen, plus the preprocessing it expects.

    ``size`` overrides DINOBLOOM_SIZE for this one call, so a notebook can
    compare backbones without editing this file.
    """
    name = model_name(size)
    print(f"loading {name}")
    model = timm.create_model(
        name, pretrained=True, img_size=IMG_SIZE, num_classes=0
    )
    model.eval().to(device)

    config = timm.data.resolve_model_data_config(model)
    # The checkpoint's stored config says 518, so timm would build a transform
    # that resizes to 518 while the model we just built expects IMG_SIZE, and
    # the forward pass fails on a shape assertion. Pin both to the same number.
    config["input_size"] = (3, IMG_SIZE, IMG_SIZE)
    # crop_pct 1.0 keeps the whole crop. Anything less centre-crops the image,
    # which would shave the edges off a cell that is already tightly framed.
    config["crop_pct"] = 1.0

    transform = timm.data.create_transform(**config, is_training=False)
    return model, transform


def embed_crops(
    model,
    transform,
    paths: list[Path],
    device: str,
    progress_every: int | None = None,
) -> np.ndarray:
    """Run every crop through the model and stack the feature vectors.

    ``progress_every`` is counted in batches: ``None`` prints about twenty
    lines whatever the size of the job, ``0`` prints nothing.
    """
    n_batches = (len(paths) + BATCH_SIZE - 1) // BATCH_SIZE
    if progress_every is None:
        progress_every = max(1, n_batches // 20)

    features: list[np.ndarray] = []
    with torch.inference_mode():
        for number, start in enumerate(range(0, len(paths), BATCH_SIZE), start=1):
            batch_paths = paths[start : start + BATCH_SIZE]
            batch = torch.stack(
                [transform(Image.open(p).convert("RGB")) for p in batch_paths]
            ).to(device)
            features.append(model(batch).float().cpu().numpy())
            if progress_every and (number % progress_every == 0 or number == n_batches):
                print(f"  {min(start + BATCH_SIZE, len(paths))}/{len(paths)}")
    return np.concatenate(features, axis=0)


def embed_crops_resumable(
    model,
    transform,
    paths: list[Path],
    device: str,
    cache_dir: Path,
    block: int = 2048,
) -> np.ndarray:
    """``embed_crops`` in blocks, each block kept on disk so a rerun resumes.

    Twenty thousand crops are a quarter of an hour of GPU time, and a kernel
    that dies near the end should not cost all of it. Blocks are keyed by
    position in ``paths``, so a cached block is only meaningful for exactly
    this list of crops in exactly this order: a fingerprint of the list is
    stored next to the blocks and they are thrown away when it changes.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    # The model belongs in the fingerprint too: the crop paths are identical
    # across backbones, so without it a run of another size would silently
    # reuse the blocks of the previous one.
    width = getattr(model, "num_features", "?")
    key = "\n".join([*(str(p) for p in paths), f"features={width}"])
    fingerprint = hashlib.sha1(key.encode()).hexdigest()
    stamp = cache_dir / "paths.sha1"
    if stamp.is_file() and stamp.read_text().strip() != fingerprint:
        for stale in cache_dir.glob("part_*.npy"):
            stale.unlink()
    stamp.write_text(fingerprint)

    blocks: list[np.ndarray] = []
    for start in range(0, len(paths), block):
        part = cache_dir / f"part_{start:08d}.npy"
        done = min(start + block, len(paths))
        if part.is_file():
            blocks.append(np.load(part))
            print(f"  {done}/{len(paths)} (cached)")
            continue
        chunk = embed_crops(
            model, transform, paths[start:done], device, progress_every=0
        )
        np.save(part, chunk)
        blocks.append(chunk)
        print(f"  {done}/{len(paths)}")
    return np.concatenate(blocks, axis=0)


def main() -> None:
    cells = pd.read_csv(CELLS_CSV)
    if "patient_id" not in cells.columns:
        raise SystemExit(
            f"{CELLS_CSV} has no patient_id column, so it predates the multi "
            "patient layout. Re-run load_annotations.py."
        )
    cells = cells[cells["is_cell"]].reset_index(drop=True)

    # Crops are at outputs/crops/<patient_id>/<label>_<cell_id>.png,
    # written by extract_cell_crops.py.
    cells["crop_path"] = [
        CROP_ROOT / row.patient_id / f"{row.label}_{row.cell_id}.png"
        for row in cells.itertuples(index=False)
    ]
    missing = [p for p in cells["crop_path"] if not p.exists()]
    if missing:
        raise SystemExit(
            f"{len(missing)} crops are missing, first is {missing[0].name}. "
            "Run extract_cell_crops.py first."
        )

    device = pick_device()
    print(f"device: {device}")
    print(f"patients: {', '.join(sorted(cells['patient_id'].unique()))}")
    model, transform = load_model(device)
    print(f"embedding {len(cells)} crops at {IMG_SIZE} px ...")

    vectors = embed_crops(model, transform, list(cells["crop_path"]), device)

    np.savez_compressed(
        OUT_NPZ,
        patient_id=cells["patient_id"].to_numpy().astype("U64"),
        cell_id=cells["cell_id"].to_numpy(),
        label=cells["label"].to_numpy().astype("U64"),
        embedding=vectors.astype(np.float32),
    )
    print(
        f"\n{vectors.shape[0]} cells x {vectors.shape[1]} features "
        f"from {cells['patient_id'].nunique()} patients"
    )
    print(f"written: {OUT_NPZ}")


if __name__ == "__main__":
    main()
