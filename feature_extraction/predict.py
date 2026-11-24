"""Turn crops into per-patient bags for the MIL model.

For every cell the bag holds the DinoBloom embedding (the "features") and the
probability vector of the trained classifier. One ``.npz`` per patient::

    cell_id        (N,)
    embeddings     (N, D)   DinoBloom features
    probabilities  (N, C)   cell type probabilities
    classes        (C,)     column names of ``probabilities``

The crops can come from the annotations (``crops.csv``) or later from the cell
detector, as long as the CSV has ``cell_id``, ``patient_id`` and ``crop_path``.

Example::

    python -m feature_extraction.predict --run dinobloom-s_logreg
    python -m feature_extraction.predict --run dinobloom-s_logreg \
        --crops outputs/detector/crops.csv --size s
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import OUTPUT_DIR


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="per-patient MIL bags")
    parser.add_argument("--run", required=True, help="folder in models/")
    parser.add_argument("--crops", default=OUTPUT_DIR / "crops.csv")
    parser.add_argument(
        "--embeddings",
        help="precomputed .npz for these crops; otherwise DinoBloom is run",
    )
    parser.add_argument("--size", default="s", choices=["s", "b", "l", "g"])
    parser.add_argument("--backend", default="zenodo", choices=["zenodo", "hf", "timm"])
    parser.add_argument("--pooling", default="cls", choices=["cls", "cls+mean"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--out", default=OUTPUT_DIR / "bags")
    args = parser.parse_args(argv)

    bundle = joblib.load(OUTPUT_DIR / "models" / args.run / "model.joblib")
    crops = pd.read_csv(args.crops)

    if args.embeddings:
        data = np.load(args.embeddings, allow_pickle=False)
        order = pd.Series(range(len(data["cell_id"])), index=data["cell_id"])
        crops = crops[crops.cell_id.isin(order.index)]
        X = data["embeddings"][order[crops.cell_id].to_numpy()]
    else:
        from .dinobloom import DinoBloom, best_device
        from .embed import embed_paths

        model = DinoBloom(args.size, args.backend, args.pooling)
        X = embed_paths(
            model, crops.crop_path.tolist(), args.batch_size, 0, best_device()
        )

    proba = bundle["model"].predict_proba(X)
    classes = np.asarray(bundle["classes"], dtype=str)

    out_dir = Path(args.out) / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    for patient, idx in (
        crops.reset_index(drop=True).groupby("patient_id").groups.items()
    ):
        idx = np.asarray(idx)
        np.savez_compressed(
            out_dir / f"{patient}.npz",
            cell_id=crops.cell_id.to_numpy().astype(str)[idx],
            embeddings=X[idx].astype(np.float32),
            probabilities=proba[idx].astype(np.float32),
            classes=classes,
        )
        top = pd.Series(classes[proba[idx].argmax(1)]).value_counts().head(3)
        top = {k: int(v) for k, v in top.items()}
        print(f"{patient}: {len(idx)} cells, most frequent: {top}")
    print(f"bags -> {out_dir}")


if __name__ == "__main__":
    main()
