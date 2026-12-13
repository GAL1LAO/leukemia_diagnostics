"""Fit one classifier on all cells and save it with what it needs to be used.

The notebook's cross validation fits a model per fold and throws each away:
what comes back are out-of-fold probabilities, not a model. To keep a
classifier you have to fit one more, on everything, and that is what
``save_classifier`` does.

**What this model is for.** It predicts cells it has never seen — the ones the
detector finds. It must not be used to produce numbers about the cells it was
fitted on: those predictions are in-sample and look better than they are. For
evaluation, and for the probability vectors of annotated cells, use the
out-of-fold probabilities from the cross validation.

A model alone is not usable: applying a classifier fitted on DinoBloom-B
features to DinoBloom-L features fails loudly only if the dimensions differ,
and silently produces nonsense if they happen to match. The bundle therefore
carries the embedding it belongs to, and ``load_classifier`` refuses a
mismatch.

Use it from the notebook::

    from save_model import save_classifier

    save_classifier(
        features, labels,
        path=EMBEDDINGS.parent / "models" / "dinobloom-B_logreg" / "model.joblib",
        embedding_name="dinobloom-B",
        patients=groups,
    )
"""

from __future__ import annotations

import json
import platform
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import sklearn
from cell_classifier import C_VALUE, CLASS_WEIGHT, build_model

# Raised to a new number when the bundle's fields change in a way that would
# break a reader. ``load_classifier`` refuses what it does not understand.
BUNDLE_VERSION = 1


def save_classifier(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    path: str | Path,
    embedding_name: str,
    patients: np.ndarray | None = None,
    c_value: float = C_VALUE,
    class_weight: str | None = CLASS_WEIGHT,
    notes: str | None = None,
) -> Path:
    """Fit on everything and write the model plus its provenance.

    Parameters
    ----------
    features, labels
        All cells, not a fold. This is the one fit that is meant to see
        everything.
    path
        Where the ``.joblib`` goes. A ``.json`` with the same stem is written
        next to it, so the metadata can be read without unpickling anything.
    embedding_name
        Which embeddings these features are, e.g. ``"dinobloom-B"``. Stored and
        checked on load — without it the bundle is a loaded gun.
    patients
        One patient id per cell, only to record which cohort it was fitted on.

    Returns
    -------
    pathlib.Path
        The path written.
    """
    if len(features) != len(labels):
        raise ValueError(f"{len(features)} rows of features, {len(labels)} labels")
    if not len(features):
        raise ValueError("no cells to fit on")

    model = build_model(c_value, class_weight)
    model.fit(features, labels)

    counts = {
        str(name): int(n)
        for name, n in zip(*np.unique(labels, return_counts=True), strict=True)
    }
    meta = {
        "bundle_version": BUNDLE_VERSION,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "embedding_name": embedding_name,
        "feature_dim": int(features.shape[1]),
        "classes": [str(c) for c in model.classes_],
        "n_cells": int(len(labels)),
        "n_patients": int(len(set(patients))) if patients is not None else None,
        "patients": sorted({str(p) for p in patients})
        if patients is not None
        else None,
        "cells_per_class": counts,
        "c_value": float(c_value),
        "class_weight": class_weight,
        "fitted_on": "all cells — predictions on these cells are in-sample",
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "notes": notes,
    }

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, **meta}, path)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))

    print(f"fitted on {meta['n_cells']} cells, {len(meta['classes'])} classes")
    if meta["n_patients"]:
        print(f"patients: {meta['n_patients']}")
    print(f"written: {path}")
    print(f"         {path.with_suffix('.json').name} (readable without loading)")
    return path


def load_classifier(
    path: str | Path,
    *,
    expect_dim: int | None = None,
    expect_embedding: str | None = None,
) -> dict:
    """Read a bundle back, refusing one that does not fit what you have.

    ``expect_dim`` and ``expect_embedding`` are the cheap guards against the
    one mistake that is otherwise silent: using a model with the embeddings of
    a different backbone.
    """
    bundle = joblib.load(Path(path))
    version = bundle.get("bundle_version")
    if version != BUNDLE_VERSION:
        raise ValueError(
            f"{path} was written as bundle version {version}, this code reads "
            f"{BUNDLE_VERSION}"
        )
    if expect_dim is not None and bundle["feature_dim"] != expect_dim:
        raise ValueError(
            f"{path} was fitted on {bundle['feature_dim']} features, "
            f"you are giving it {expect_dim}"
        )
    if expect_embedding is not None and bundle["embedding_name"] != expect_embedding:
        raise ValueError(
            f"{path} belongs to {bundle['embedding_name']}, "
            f"you are giving it {expect_embedding}"
        )
    return bundle
