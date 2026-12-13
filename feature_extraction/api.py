"""Public interface of the cell feature extraction subsystem.

This module is the **contract** between our part of the pipeline (crops ->
DinoBloom embeddings -> cell type probabilities) and everything downstream
(the MIL diagnosis model, evaluation, visualisation).

Everything downstream should import from here and from nowhere else inside
``feature_extraction``. That way the implementation can change (other
backbone, other classifier, other dataset) without breaking the consumers.

Input contract
--------------
One ``pandas.DataFrame`` with at least these columns, one row per cell:

===============  =========  ====================================================
column           dtype      meaning
===============  =========  ====================================================
``cell_id``      str        unique over the whole table, stable across runs
``patient_id``   str        groups cells into bags
``crop_path``    str        readable image file, one single cell
===============  =========  ====================================================

Extra columns are carried through untouched and ignored here.

Output contract
---------------
``dict[patient_id] -> CellFeatures`` with, per patient:

===================  ==================  ===================================
field                shape / type        meaning
===================  ==================  ===================================
``cell_ids``         list[str], len N    defines the row order of the arrays
``embeddings``       (N, D) float32      frozen DinoBloom features
``probabilities``    (N, C) float32      cell type probabilities, rows sum 1
``classes``          list[str], len C    column names of ``probabilities``
===================  ==================  ===================================

Invariant: ``embeddings[i]``, ``probabilities[i]`` and ``cell_ids[i]`` always
describe the same cell. Consumers must never rely on sort order, only on the
index position within one ``CellFeatures``.

Example::

    from feature_extraction.api import (
        default_classifier, default_embedder, extract_features, save_bags,
    )

    cells = pd.read_csv("outputs/hoefener/cells.csv")
    features = extract_features(
        cells,
        embedder=default_embedder(size="B"),
        classifier=default_classifier("dinobloom-B_logreg"),
    )
    save_bags(features, "outputs/hoefener/bags/dinobloom-B_logreg")
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from . import _pipeline

# Bump the minor version for additive changes (a new field), the major version
# for anything that breaks a consumer (renamed field, changed row semantics).
CONTRACT_VERSION = "1.0"

REQUIRED_COLUMNS = ("cell_id", "patient_id", "crop_path")

PROBABILITY_SOURCES = ("model", "out_of_fold")

# Which DinoBloom variant the pipeline is fitted on today. Changing it here
# changes only the default of ``default_embedder``; a classifier bundle keeps
# the name of the embedding it belongs to and is checked against it on load.
DEFAULT_EMBEDDING_SIZE = "B"

REPO_ROOT = Path(__file__).resolve().parents[1]

# Where a classifier is looked up by name. ``models/`` holds the fitted models
# that are part of the repository, so a fresh clone can predict without
# training anything. ``outputs/`` holds local training runs and is not
# committed; a run there is used only when it is passed as a path, so that two
# people running the same code get the same model.
MODEL_DIR = REPO_ROOT / "models"
RUN_DIR = REPO_ROOT / "outputs" / "hoefener" / "models"


class Classifier(Protocol):
    """Anything with the sklearn predict_proba interface."""

    classes_: np.ndarray

    def predict_proba(self, X: np.ndarray) -> np.ndarray: ...


Embedder = Callable[[Sequence[str]], np.ndarray]
"""Takes crop paths, returns one row of features per path, in the same order."""


@dataclass(frozen=True)
class CellFeatures:
    """Features of all cells of one patient. One bag for the MIL model."""

    patient_id: str
    cell_ids: list[str]
    embeddings: np.ndarray
    probabilities: np.ndarray
    classes: list[str]
    provenance: dict = field(default_factory=dict)

    @property
    def n_cells(self) -> int:
        return len(self.cell_ids)

    @property
    def embedding_dim(self) -> int:
        return int(self.embeddings.shape[1])

    def as_dict(self) -> dict[str, dict[str, np.ndarray]]:
        """``{cell_id: {"embedding": (D,), "probabilities": (C,)}}``."""
        return {
            cell_id: {
                "embedding": self.embeddings[i],
                "probabilities": self.probabilities[i],
            }
            for i, cell_id in enumerate(self.cell_ids)
        }

    def differential(self) -> pd.Series:
        """Predicted cell type shares of this patient, for debugging."""
        top = np.asarray(self.classes)[self.probabilities.argmax(1)]
        return pd.Series(top).value_counts(normalize=True)


def validate_input(cells: pd.DataFrame, *, check_files: bool = True) -> None:
    """Raise if the input does not satisfy the input contract."""
    missing = [c for c in REQUIRED_COLUMNS if c not in cells.columns]
    if missing:
        raise ValueError(f"missing required column(s): {missing}")
    if cells.empty:
        raise ValueError("no cells given")
    duplicated = cells.cell_id[cells.cell_id.duplicated()].unique()
    if len(duplicated):
        raise ValueError(
            f"cell_id must be unique, {len(duplicated)} duplicated, "
            f"e.g. {list(duplicated[:3])}"
        )
    for column in REQUIRED_COLUMNS:
        if cells[column].isna().any():
            raise ValueError(f"column {column!r} contains missing values")
    if check_files:
        absent = [p for p in cells.crop_path if not Path(p).is_file()]
        if absent:
            raise FileNotFoundError(
                f"{len(absent)} crop file(s) do not exist, e.g. {absent[:3]}"
            )


def validate_output(features: CellFeatures, *, atol: float = 1e-4) -> None:
    """Raise if one bag does not satisfy the output contract."""
    n, d = features.embeddings.shape
    if n != len(features.cell_ids):
        raise ValueError(
            f"{features.patient_id}: {n} embedding rows for "
            f"{len(features.cell_ids)} cell_ids"
        )
    if features.probabilities.shape != (n, len(features.classes)):
        raise ValueError(
            f"{features.patient_id}: probabilities have shape "
            f"{features.probabilities.shape}, expected "
            f"{(n, len(features.classes))}"
        )
    if d == 0:
        raise ValueError(f"{features.patient_id}: embedding dimension is 0")
    for name, array in (
        ("embeddings", features.embeddings),
        ("probabilities", features.probabilities),
    ):
        if array.dtype != np.float32:
            raise ValueError(f"{features.patient_id}: {name} must be float32")
        if not np.isfinite(array).all():
            raise ValueError(f"{features.patient_id}: {name} contain NaN or inf")
    sums = features.probabilities.sum(1)
    if not np.allclose(sums, 1.0, atol=atol):
        worst = float(np.abs(sums - 1.0).max())
        raise ValueError(
            f"{features.patient_id}: probability rows do not sum to 1 "
            f"(largest deviation {worst:.2e})"
        )
    if len(set(features.cell_ids)) != n:
        raise ValueError(f"{features.patient_id}: duplicated cell_id in a bag")


def _model_probabilities(
    classifier: Classifier, embeddings: np.ndarray, classes: Sequence[str]
) -> np.ndarray:
    """``predict_proba`` with the column count checked against ``classes``.

    sklearn returns the columns in ``classes_`` order, which is where
    ``classes`` comes from, so this only guards against a classifier that does
    not keep that promise.
    """
    proba = np.asarray(classifier.predict_proba(embeddings), dtype=np.float32)
    if proba.shape != (len(embeddings), len(classes)):
        raise ValueError(
            f"predict_proba returned {proba.shape}, expected "
            f"{(len(embeddings), len(classes))} for classes {list(classes)}"
        )
    return proba


def _out_of_fold_probabilities(
    cells: pd.DataFrame, table: pd.DataFrame, classes: Sequence[str]
) -> np.ndarray:
    """Pick the stored out-of-fold probability of every cell, in input order."""
    columns = [f"p_{c}" for c in classes]
    missing = [c for c in ["cell_id", *columns] if c not in table.columns]
    if missing:
        raise ValueError(f"out_of_fold table is missing column(s): {missing}")
    indexed = table.set_index("cell_id")
    unknown = [c for c in cells.cell_id if c not in indexed.index]
    if unknown:
        raise ValueError(
            f"{len(unknown)} cell(s) have no out-of-fold probability, "
            f"e.g. {unknown[:3]}. Use probability_source='model' for cells "
            "that were not part of the training run."
        )
    return indexed.loc[cells.cell_id, columns].to_numpy(dtype=np.float32)


def extract_features(
    cells: pd.DataFrame,
    *,
    embedder: Embedder,
    classifier: Classifier,
    probability_source: str = "model",
    out_of_fold: pd.DataFrame | None = None,
    check_files: bool = True,
    provenance: dict | None = None,
) -> dict[str, CellFeatures]:
    """Embed every crop and attach a cell type probability vector.

    Parameters
    ----------
    cells
        Input table, see the input contract at the top of this module.
    embedder
        Crop paths -> ``(N, D)`` features. ``default_embedder()`` builds one
        around frozen DinoBloom, but any callable works, which is what makes
        this testable and independent of the backbone.
    classifier
        Anything with ``predict_proba`` and ``classes_``.
    probability_source
        ``"model"`` runs ``classifier.predict_proba``. Use this only for cells
        the classifier has never seen. ``"out_of_fold"`` takes the stored
        cross-validation probabilities from ``out_of_fold`` instead, which is
        the honest choice for cells that were in the training run.
    out_of_fold
        ``oof_probabilities.csv`` as a DataFrame. Required for
        ``probability_source="out_of_fold"``.

    Returns
    -------
    dict
        ``patient_id -> CellFeatures``, validated against the output contract.
    """
    if probability_source not in PROBABILITY_SOURCES:
        raise ValueError(f"probability_source must be one of {PROBABILITY_SOURCES}")
    validate_input(cells, check_files=check_files)
    cells = cells.reset_index(drop=True)

    classes = [str(c) for c in classifier.classes_]
    embeddings = np.asarray(embedder(cells.crop_path.tolist()), dtype=np.float32)
    if len(embeddings) != len(cells):
        raise ValueError(
            f"embedder returned {len(embeddings)} rows for {len(cells)} crops"
        )

    if probability_source == "model":
        proba = _model_probabilities(classifier, embeddings, classes)
    else:
        if out_of_fold is None:
            raise ValueError(
                "probability_source='out_of_fold' needs the out_of_fold table"
            )
        proba = _out_of_fold_probabilities(cells, out_of_fold, classes)

    run_provenance = {
        "contract_version": CONTRACT_VERSION,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "probability_source": probability_source,
        "n_cells": len(cells),
        "embedding_dim": int(embeddings.shape[1]),
        **(provenance or {}),
    }

    features: dict[str, CellFeatures] = {}
    for patient_id, rows in cells.groupby("patient_id", sort=True).groups.items():
        index = np.asarray(rows)
        bag = CellFeatures(
            patient_id=str(patient_id),
            cell_ids=cells.cell_id.to_numpy().astype(str)[index].tolist(),
            embeddings=embeddings[index],
            probabilities=proba[index],
            classes=classes,
            provenance=run_provenance,
        )
        validate_output(bag)
        features[str(patient_id)] = bag
    return features


def as_nested_dict(
    features: dict[str, CellFeatures],
) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """``{patient_id: {cell_id: {"embedding": ..., "probabilities": ...}}}``.

    The shape the team agreed on. Convenient to look into, but it holds one
    small array object per cell, so do not use it to train on: take
    ``CellFeatures.embeddings`` for that, it is one contiguous matrix.
    """
    return {p: bag.as_dict() for p, bag in features.items()}


def save_bags(features: dict[str, CellFeatures], out_dir: str | Path) -> Path:
    """One ``<patient_id>.npz`` per patient plus a ``manifest.json``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for patient_id, bag in features.items():
        np.savez_compressed(
            out / f"{patient_id}.npz",
            cell_id=np.asarray(bag.cell_ids, dtype=str),
            embeddings=bag.embeddings,
            probabilities=bag.probabilities,
            classes=np.asarray(bag.classes, dtype=str),
        )
    first = next(iter(features.values()), None)
    manifest = {
        "contract_version": CONTRACT_VERSION,
        "patients": sorted(features),
        "n_patients": len(features),
        "n_cells": int(sum(b.n_cells for b in features.values())),
        "classes": list(first.classes) if first else [],
        "embedding_dim": first.embedding_dim if first else 0,
        "provenance": dict(first.provenance) if first else {},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return out


def load_bags(out_dir: str | Path) -> dict[str, CellFeatures]:
    """Read back what ``save_bags`` wrote, validating the output contract."""
    out = Path(out_dir)
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    stored = str(manifest.get("contract_version", CONTRACT_VERSION))
    if stored.split(".")[0] != CONTRACT_VERSION.split(".")[0]:
        raise ValueError(
            f"{out} was written with contract version {stored}, "
            f"this code speaks {CONTRACT_VERSION}"
        )
    features = {}
    for path in sorted(out.glob("*.npz")):
        data = np.load(path, allow_pickle=False)
        bag = CellFeatures(
            patient_id=path.stem,
            cell_ids=data["cell_id"].astype(str).tolist(),
            embeddings=data["embeddings"].astype(np.float32),
            probabilities=data["probabilities"].astype(np.float32),
            classes=data["classes"].astype(str).tolist(),
            provenance=dict(manifest.get("provenance", {})),
        )
        validate_output(bag)
        features[bag.patient_id] = bag
    return features


def default_embedder(
    size: str = DEFAULT_EMBEDDING_SIZE,
    device: str | None = None,
) -> Embedder:
    """Frozen DinoBloom as an ``Embedder``. Imports torch only when called.

    ``size`` is the DinoBloom variant (``"S"``, ``"B"``, ``"L"``, ``"G"``).
    Whatever you pick here has to match the classifier you pass alongside it:
    a model fitted on 768-dimensional features and handed 1024 of them fails
    loudly, and one handed the same number of features from another backbone
    fails silently. ``default_classifier(..., expect_embedding=...)`` is the
    cheap guard against the second case.
    """

    def embed(paths: Sequence[str]) -> np.ndarray:
        embed_cells = _pipeline.load("embed_cells")
        where = device or embed_cells.pick_device()
        model, transform = embed_cells.load_model(where, size)
        return embed_cells.embed_crops(
            model, transform, [Path(p) for p in paths], where
        )

    return embed


def stored_embedder(path: str | Path) -> Embedder:
    """Serve embeddings that were computed earlier instead of recomputing them.

    Takes the ``.npz`` written by the embedding notebook (``patient_id``,
    ``cell_id`` and ``embedding``) and looks each crop up in it. Nothing is
    loaded onto a GPU and torch is never imported, which is what makes a full
    run over the cohort take seconds.

    The crop path is the key: ``extract_roi_crops.py`` writes
    ``crops/<patient_id>/<label>_<cell_id>.png``, so the patient is the parent
    directory and the cell id follows the last underscore. Both are needed -
    cell ids restart per patient in the ROI export, so a cell id alone matches
    several cells and would hand a classifier the features of the wrong one. A
    path that resolves to no stored cell raises rather than returning a zero
    row, because a silently wrong feature vector is the one error that would
    survive every check downstream.
    """
    data = np.load(Path(path), allow_pickle=False)
    table = {
        f"{patient_id}_{cell_id}": row
        for patient_id, cell_id, row in zip(
            data["patient_id"], data["cell_id"], data["embedding"], strict=True
        )
    }

    def embed(paths: Sequence[str]) -> np.ndarray:
        rows = []
        missing = []
        for p in paths:
            crop = Path(p)
            key = f"{crop.parent.name}_{crop.stem.rsplit('_', 1)[-1]}"
            if key in table:
                rows.append(table[key])
            else:
                missing.append(p)
        if missing:
            raise KeyError(
                f"{len(missing)} crops have no stored embedding, first: {missing[0]}"
            )
        return np.asarray(rows, dtype=np.float32)

    return embed


def default_classifier(run: str, *, expect_embedding: str | None = None) -> Classifier:
    """Load the fitted bundle of a training run and return the model in it.

    ``run`` is either a path to a ``.joblib`` or the name of a directory under
    ``models/``. The bundle carries the embedding it was fitted on; pass
    ``expect_embedding`` to have a mismatch raised here instead of showing up
    as nonsense probabilities.

    Nothing is trained here and nothing has to be: the model shipped in
    ``models/`` was fitted on the whole annotated cohort and is ready to
    predict cells it has never seen. Retraining writes to
    ``outputs/hoefener/models/`` instead, and such a run is picked up only when
    its path is passed explicitly - a local run must not quietly replace the
    model the branch promises.
    """
    save_model = _pipeline.load("save_model")

    path = Path(run)
    if not path.is_file():
        path = MODEL_DIR / run / "model.joblib"
    if not path.is_file():
        local = RUN_DIR / run / "model.joblib"
        hint = (
            f" An untracked training run exists at {local}." if local.is_file() else ""
        )
        raise FileNotFoundError(f"no classifier at {path}.{hint}")
    bundle = save_model.load_classifier(path, expect_embedding=expect_embedding)
    return bundle["model"]
