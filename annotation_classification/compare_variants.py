"""Compare ways of turning frozen embeddings into cell type probabilities.

Every variant is scored on the *same* patient folds, the same cells and the
same class set, so the numbers can be read against each other. Only one thing
changes at a time.

The metric that matters here is balanced accuracy. Plain accuracy is dominated
by the few large classes — answering ``lymphocytic_blast`` to everything
already scores about 0.3 — so a variant that raises accuracy while lowering
balanced accuracy has made the model worse for diagnosis, not better.

Use it from the notebook::

    from compare_variants import compare, sweep_c

    sweep_c(features, labels, groups)                 # cheap, run this first
    table = compare(features, labels, groups, c_value=5.0)
    table

Both print progress as they go, because on the full cohort this is minutes,
not seconds.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from cell_classifier import N_FOLDS, build_model, load_features, patient_folds
from sklearn.base import BaseEstimator
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler

ModelFactory = Callable[[], BaseEstimator]


# --- feature variants ----------------------------------------------------


def center_per_patient(features: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Subtract each patient's own mean embedding.

    Removes what is constant within a slide — scanner, stain batch, operator —
    and leaves what varies between its cells. Legitimate at inference time too:
    bags are per patient, so the mean of that patient's cells is available.
    """
    centred = np.asarray(features, dtype=np.float64).copy()
    for patient in np.unique(groups):
        mask = groups == patient
        centred[mask] -= centred[mask].mean(axis=0)
    return centred


def l2_normalise(features: np.ndarray) -> np.ndarray:
    """Project every embedding onto the unit sphere, as DINO features are used."""
    return Normalizer().fit_transform(features)


# --- model variants ------------------------------------------------------


def logreg(c_value: float, class_weight: str | None = "balanced") -> ModelFactory:
    return lambda: build_model(c_value, class_weight)


def mlp(hidden: int = 256, alpha: float = 1e-3) -> ModelFactory:
    """One hidden layer on the frozen features.

    No ``class_weight`` exists for MLPClassifier, so it leans towards the large
    classes by construction. Read it together with its prior-corrected row.
    """
    return lambda: Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(hidden,),
                    alpha=alpha,
                    max_iter=400,
                    early_stopping=True,
                    n_iter_no_change=10,
                    random_state=0,
                ),
            ),
        ]
    )


def knn(k: int = 20) -> ModelFactory:
    """Cosine k-NN. Not a candidate model — a probe of the feature space.

    If it lands near the linear model, the embeddings carry the cell type and
    the head is not the bottleneck. If it is far below, the geometry is the
    problem and feature-side fixes matter more than a better classifier.
    """
    return lambda: Pipeline(
        [
            ("norm", Normalizer()),
            (
                "knn",
                KNeighborsClassifier(
                    n_neighbors=k, metric="cosine", weights="distance"
                ),
            ),
        ]
    )


# --- the shared cross validation ----------------------------------------


def out_of_fold(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    make_model: ModelFactory,
    n_folds: int = N_FOLDS,
) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold probabilities, the same way ``cell_classifier`` does it.

    Written out here rather than reused because ``cross_validated_probabilities``
    is hard-wired to ``build_model``; the fold generator is the same one, so the
    splits are identical to the notebook's main run.
    """
    classes = np.array(sorted(set(labels)))
    column = {name: position for position, name in enumerate(classes)}
    probabilities = np.full((len(labels), len(classes)), np.nan)

    for train, test in patient_folds(labels, groups, n_folds):
        model = make_model()
        model.fit(features[train], labels[train])
        predicted = model.predict_proba(features[test])
        fold = np.zeros((len(test), len(classes)))
        for position, name in enumerate(model.classes_):
            fold[:, column[name]] = predicted[:, position]
        probabilities[test] = fold
    return probabilities, classes


def score(
    probabilities: np.ndarray,
    classes: np.ndarray,
    labels: np.ndarray,
    *,
    prior_correction: bool = False,
) -> dict[str, float]:
    """Accuracy, balanced accuracy and macro F1 over the scored cells.

    ``prior_correction`` divides each probability by the class's frequency
    before taking the argmax. It changes no weights and refits nothing — only
    the decision rule — and it is the cheapest thing that trades plain accuracy
    for balanced accuracy.
    """
    scored = ~np.isnan(probabilities).any(axis=1)
    values = probabilities[scored]
    truth = labels[scored]
    if prior_correction:
        prior = (
            pd.Series(truth)
            .value_counts(normalize=True)
            .reindex(classes)
            .fillna(1e-9)
            .to_numpy()
        )
        values = values / prior
    predicted = classes[values.argmax(axis=1)]
    return {
        "cells": int(scored.sum()),
        "accuracy": float((predicted == truth).mean()),
        "balanced_acc": float(balanced_accuracy_score(truth, predicted)),
        "macro_f1": float(f1_score(truth, predicted, average="macro", zero_division=0)),
        # Present in the data vs. ever actually predicted. The gap is the tail
        # the model never reaches, and it moves balanced accuracy more than
        # anything else does.
        "classes_present": int(len(set(truth))),
        "classes_predicted": int(len(set(predicted))),
    }


# --- the two entry points ------------------------------------------------


def sweep_c(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    values: Iterable[float] = (0.05, 0.5, 5.0, 50.0),
    n_folds: int = N_FOLDS,
) -> pd.DataFrame:
    """How much of the gap is just the regularisation strength.

    ``C_VALUE = 0.05`` was chosen for 768 features against a few hundred cells.
    With tens of thousands that regime is gone, so run this before reaching for
    a different model.
    """
    rows = []
    for c_value in values:
        probabilities, classes = out_of_fold(
            features, labels, groups, logreg(c_value), n_folds
        )
        row = {"C": c_value, **score(probabilities, classes, labels)}
        rows.append(row)
        print(
            f"  C={c_value:<6} balanced {row['balanced_acc']:.3f}  "
            f"accuracy {row['accuracy']:.3f}"
        )
    return pd.DataFrame(rows).set_index("C")


def compare(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    *,
    c_value: float = 0.05,
    baseline_c: float = 0.05,
    n_folds: int = N_FOLDS,
    with_mlp: bool = True,
    with_knn: bool = True,
) -> pd.DataFrame:
    """One row per variant, plus a prior-corrected row for each.

    ``baseline_c`` is what ``cell_classifier.py`` uses today, ``c_value`` the
    one ``sweep_c`` suggested. Keeping both makes the first two rows the
    before-and-after of a single constant.
    """
    centred = center_per_patient(features, groups)
    normalised = l2_normalise(features)

    variants: list[tuple[str, np.ndarray, ModelFactory]] = [
        (f"logreg C={baseline_c} (current)", features, logreg(baseline_c)),
        (f"logreg C={c_value}", features, logreg(c_value)),
        (f"logreg C={c_value} + L2", normalised, logreg(c_value)),
        (f"logreg C={c_value} + per-patient centering", centred, logreg(c_value)),
        (
            f"logreg C={c_value} + centering + L2",
            l2_normalise(centred),
            logreg(c_value),
        ),
    ]
    if with_mlp:
        variants.append(("MLP(256) + centering", centred, mlp()))
    if with_knn:
        variants.append(("kNN cosine k=20 + centering", centred, knn()))

    rows = []
    for name, matrix, make_model in variants:
        print(f"{name} ...", flush=True)
        probabilities, classes = out_of_fold(
            matrix, labels, groups, make_model, n_folds
        )
        plain = score(probabilities, classes, labels)
        corrected = score(probabilities, classes, labels, prior_correction=True)
        rows.append({"variant": name, "decision": "argmax", **plain})
        rows.append({"variant": name, "decision": "argmax / prior", **corrected})
        print(
            f"    balanced {plain['balanced_acc']:.3f} "
            f"-> {corrected['balanced_acc']:.3f} with prior correction"
        )

    table = pd.DataFrame(rows).set_index(["variant", "decision"])
    return table.sort_values("balanced_acc", ascending=False)


# --- comparing backbones on exactly the same cells -----------------------


def read_patient_list(path: str | Path) -> list[str]:
    """Patient ids written by the notebook, as strings."""
    return pd.read_csv(path)["patient_id"].astype(str).tolist()


def load_aligned(
    paths: Mapping[str, str | Path],
    patients: Sequence[str] | None = None,
) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """Load several embedding files and cut them down to the cells they share.

    Two runs of ``embed_cells.py`` do not necessarily cover the same cells — a
    crop can be missing, a run can have been stopped. Comparing backbones on
    different cell sets measures the cell set, not the backbone, so everything
    is intersected on ``cell_id`` first and ordered the same way.

    ``patients`` pins the cohort: pass the list written by the notebook so that
    a later run uses exactly the patients of the earlier one.
    """
    loaded = {}
    for name, path in paths.items():
        features, meta = load_features(Path(path))
        meta = meta.reset_index(drop=True)
        if meta.cell_id.duplicated().any():
            raise ValueError(f"{name}: cell_id is not unique in {path}")
        meta["row"] = np.arange(len(meta))
        loaded[name] = (features, meta.set_index("cell_id"))

    shared: pd.Index | None = None
    for _, meta in loaded.values():
        shared = meta.index if shared is None else shared.intersection(meta.index)
    if patients is not None:
        first = next(iter(loaded.values()))[1]
        wanted = first.index[first.patient_id.astype(str).isin(set(patients))]
        shared = shared.intersection(wanted)
    shared = shared.sort_values()
    if not len(shared):
        raise ValueError("the embedding files share no cells")

    aligned: dict[str, np.ndarray] = {}
    reference: pd.DataFrame | None = None
    for name, (features, meta) in loaded.items():
        rows = meta.loc[shared, "row"].to_numpy()
        aligned[name] = features[rows]
        table = meta.loc[shared].reset_index()
        if reference is None:
            reference = table
        elif not (table.label.to_numpy() == reference.label.to_numpy()).all():
            raise ValueError(f"{name}: labels disagree with the other files")

    assert reference is not None
    for name, matrix in aligned.items():
        print(f"  {name}: {matrix.shape[0]} cells, {matrix.shape[1]} dimensions")
    print(
        f"  shared: {len(shared)} cells, "
        f"{reference.patient_id.nunique()} patients, "
        f"{reference.label.nunique()} classes"
    )
    return aligned, reference


def compare_backbones(
    paths: Mapping[str, str | Path],
    *,
    patients: Sequence[str] | None = None,
    c_values: Iterable[float] = (0.05, 0.5, 5.0, 50.0),
    n_folds: int = N_FOLDS,
    centering: bool = False,
    every_c: bool = False,
) -> pd.DataFrame:
    """One row per backbone, each at its own best C.

    Fixing one C across backbones is not a fair comparison: the right
    regularisation depends on how many dimensions the features have, so 384 and
    1024 do not want the same value. Each backbone therefore gets the sweep and
    is reported at its own optimum.
    """
    aligned, meta = load_aligned(paths, patients)
    labels = meta.label.to_numpy()
    groups = meta.patient_id.astype(str).to_numpy()

    rows = []
    for name, matrix in aligned.items():
        features = center_per_patient(matrix, groups) if centering else matrix
        for c_value in c_values:
            probabilities, classes = out_of_fold(
                features, labels, groups, logreg(c_value), n_folds
            )
            row = {
                "backbone": name,
                "dim": int(matrix.shape[1]),
                "C": c_value,
                **score(probabilities, classes, labels),
            }
            rows.append(row)
            print(
                f"  {name:<14} C={c_value:<6} balanced {row['balanced_acc']:.3f}  "
                f"accuracy {row['accuracy']:.3f}  "
                f"{row['classes_predicted']}/{row['classes_present']} classes"
            )

    table = pd.DataFrame(rows)
    if every_c:
        return table.set_index(["backbone", "C"]).sort_index()
    best = table.loc[table.groupby("backbone").balanced_acc.idxmax()]
    return best.set_index("backbone").sort_values("balanced_acc", ascending=False)
