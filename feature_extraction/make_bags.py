"""Turn the annotated cohort into one feature bag per patient.

    python feature_extraction/make_bags.py
    python feature_extraction/make_bags.py --patients 50 --source model

This is the end of our part and the start of the next one: it writes the
directory the MIL diagnosis model reads. Everything it does goes through the
public API, so it is also the honest test of that API - if this script needs
something the contract does not offer, the contract is wrong.

Embeddings are not recomputed. ``stored_embedder`` serves the vectors the
embedding notebook already wrote, which is why a run over the whole cohort
takes seconds and needs no GPU and no torch.

``--source out-of-fold`` is the default and the correct one for the annotated
cells: these cells were in the training run, so the only probabilities that
mean anything for them are the ones from the fold that did not see them.
``--source model`` runs the fitted classifier instead; it is in-sample here and
is only meant for a sanity check, or for cells the model has never seen.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .api import (
    MODEL_DIR,
    default_classifier,
    extract_features,
    save_bags,
    stored_embedder,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "outputs" / "hoefener"

DEFAULT_RUN = "dinobloom-B_logreg"
DEFAULT_EMBEDDING = "dinobloom-B"


def cells_table(
    cells_csv: Path, crop_root: Path, patients: int | None = None
) -> pd.DataFrame:
    """The API input table: one usable cell per row, with its crop path.

    Three things are fixed here and nowhere else, so that the columns the
    contract asks for are produced in one place:

    * ``cells.csv`` holds every annotated box, the ones that are not a
      countable cell included. Only the cells go on.
    * It names the region a cell was found in, not the crop that was cut out
      of it, so the crop path is rebuilt from the naming scheme of
      ``extract_roi_crops.py``.
    * Cell ids restart per patient in the ROI export - 18,413 cells share 736
      distinct ids - while the contract needs an id that is unique over the
      whole table. ``<patient_id>_<cell_id>`` is that id, and it is unique for
      every cell of this cohort.
    """
    cells = pd.read_csv(cells_csv)
    usable = cells[cells["is_cell"]].copy()
    usable["patient_id"] = usable["patient_id"].astype(str)
    usable["crop_path"] = [
        str(crop_root / row.patient_id / f"{row.label}_{row.cell_id}.png")
        for row in usable.itertuples()
    ]
    usable["cell_id"] = usable["patient_id"] + "_" + usable["cell_id"].astype(str)

    if patients is not None:
        keep = sorted(usable["patient_id"].unique())[:patients]
        usable = usable[usable["patient_id"].isin(keep)]

    return usable.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=DEFAULT_RUN, help="training run to use")
    parser.add_argument(
        "--source",
        choices=("out-of-fold", "model"),
        default="out-of-fold",
        help="where the probability vectors come from",
    )
    parser.add_argument(
        "--patients", type=int, default=None, help="use only the first N patients"
    )
    parser.add_argument("--out", default=None, help="output directory")
    args = parser.parse_args()

    run_dir = OUT_DIR / "models" / args.run
    cells = cells_table(
        OUT_DIR / "cells.csv", OUT_DIR / "crops", patients=args.patients
    )
    print(f"{len(cells)} cells in {cells['patient_id'].nunique()} patients")

    source = "out_of_fold" if args.source == "out-of-fold" else "model"
    oof = None
    if source == "out_of_fold":
        oof_csv = run_dir / "oof_probabilities.csv"
        if not oof_csv.is_file():
            raise SystemExit(
                f"{oof_csv} does not exist. Run the cross validation in "
                "notebooks/03_cell_classifier.ipynb and save its out-of-fold "
                "probabilities there, or pass --source model."
            )
        oof = pd.read_csv(oof_csv)
        oof["cell_id"] = oof["cell_id"].astype(str)
        if "patient_id" in oof.columns:
            oof["cell_id"] = oof["patient_id"].astype(str) + "_" + oof["cell_id"]

    features = extract_features(
        cells,
        embedder=stored_embedder(OUT_DIR / "embeddings.npz"),
        classifier=default_classifier(args.run, expect_embedding=DEFAULT_EMBEDDING),
        probability_source=source,
        out_of_fold=oof,
        check_files=False,
        provenance={
            "embedding_model": DEFAULT_EMBEDDING,
            "classifier": args.run,
            "classifier_file": str(MODEL_DIR / args.run / "model.joblib"),
            "cells": str(OUT_DIR / "cells.csv"),
        },
    )

    out = Path(args.out) if args.out else OUT_DIR / "bags" / args.run
    written = save_bags(features, out)
    total = sum(bag.n_cells for bag in features.values())
    print(f"{len(features)} bags, {total} cells")
    print("written:", written)


if __name__ == "__main__":
    main()
