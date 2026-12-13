"""Fit a cell type classifier on the DinoBloom features. All classes, no merging.

    python annotation_classification/cell_classifier.py

The model always learns every annotated cell type, however few examples it has.
Merging rare types would bake today's data shortage into the pipeline, and the
full dataset has 245 patients.

The part that cannot pretend is evaluation. A class with one example cannot be
split into a training and a test half, so such classes go into training only and
are reported as "not yet evaluated". As annotations accumulate they cross the
threshold on their own and start appearing in the scores - no code change.

With more than one patient the split is by patient, not by cell. Splitting
cells of a single slide measures how well the model recognises cell types on
that slide; every fold has seen the same scanner, stain batch and operator, so
the number is an upper bound rather than a result. Holding out a whole patient
asks the question that matters: does this transfer to a slide the model has
never seen. The cost is that a cell type only one patient has can no longer be
scored at all - it is in the training set or in the test set, never both.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, classification_report
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
EMBEDDINGS_NPZ = REPO_ROOT / "outputs" / "embeddings.npz"
PREDICTIONS_CSV = REPO_ROOT / "outputs" / "cell_type_probabilities.csv"
MODEL_PATH = REPO_ROOT / "outputs" / "cell_classifier.joblib"

N_FOLDS = 5

# Splitting by patient, a class has to occur in at least this many patients to
# be scored at all: one to train on, one to be tested on.
MIN_PATIENTS = 2

# Strong regularisation on purpose: 768 features against a few hundred cells.
# Without it the model separates the training data perfectly and says nothing.
C_VALUE = 0.05

# "balanced" makes the loss weight each class by its inverse frequency, so the
# model cannot buy accuracy by ignoring the small classes. The cost is that a
# class with a single cell is weighted very heavily. Set to None to compare.
CLASS_WEIGHT: str | None = "balanced"


def load_features(path: Path = EMBEDDINGS_NPZ) -> tuple[np.ndarray, pd.DataFrame]:
    """Return the embedding matrix and a frame with patient_id, cell_id, label.

    ``path`` selects which run to read, so the DICOM slides and the Hoefener
    regions can sit side by side in outputs/ without either overwriting the
    other.
    """
    if not path.exists():
        raise SystemExit(f"{path} not found. Run embed_cells.py first.")
    data = np.load(path)
    if "patient_id" not in data:
        raise SystemExit(
            f"{path} has no patient_id, so it predates the multi "
            "patient layout. Re-run load_annotations.py, extract_cell_crops.py "
            "and embed_cells.py."
        )
    meta = pd.DataFrame(
        {
            "patient_id": data["patient_id"].astype(str),
            "cell_id": data["cell_id"],
            "label": data["label"].astype(str),
        }
    )
    return data["embedding"], meta


def build_model(
    c_value: float = C_VALUE, class_weight: str | None = CLASS_WEIGHT
) -> Pipeline:
    """Standardise the features, then multinomial logistic regression."""
    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "logreg",
                LogisticRegression(
                    C=c_value,
                    class_weight=class_weight,
                    max_iter=5000,
                    random_state=0,
                ),
            ),
        ]
    )


def evaluable_classes(
    labels: np.ndarray,
    n_folds: int = N_FOLDS,
    *,
    groups: np.ndarray | None = None,
    min_patients: int = MIN_PATIENTS,
) -> np.ndarray:
    """Classes with enough examples to appear in a held-out fold.

    Splitting cells, a class needs at least ``n_folds`` of them. Splitting
    patients it also has to occur in at least ``min_patients`` of them, so that
    some fold can train on it and test it. ``groups`` is keyword only on
    purpose: the second positional argument stays ``n_folds``, as before.
    """
    counts = pd.Series(labels).value_counts()
    enough_cells = set(counts[counts >= n_folds].index)
    if groups is None:
        return np.array(sorted(enough_cells))
    per_class = pd.Series(groups).groupby(pd.Series(labels)).nunique()
    enough_patients = set(per_class[per_class >= min_patients].index)
    return np.array(sorted(enough_cells & enough_patients))


def rare_aware_folds(
    labels: np.ndarray, n_folds: int = N_FOLDS, seed: int = 0
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Stratified folds over the evaluable classes, rare classes pinned to train.

    Every fold therefore trains on all classes - so the model's output layer is
    the same in every fold and the probability columns line up - while only the
    classes that can spare an example are ever scored.
    """
    evaluable = evaluable_classes(labels, n_folds)
    is_evaluable = np.isin(labels, evaluable)
    index_evaluable = np.flatnonzero(is_evaluable)
    index_rare = np.flatnonzero(~is_evaluable)

    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for train_part, test_part in splitter.split(
        index_evaluable, labels[index_evaluable]
    ):
        train = np.concatenate([index_evaluable[train_part], index_rare])
        yield train, index_evaluable[test_part]


def patient_folds(
    labels: np.ndarray,
    groups: np.ndarray,
    n_folds: int = N_FOLDS,
    seed: int = 0,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Folds that never put one patient on both sides of the split.

    Nothing of a held-out patient reaches the training set. Pinning its rare
    cells to training, the way the cell level split does, would put the slide
    on both sides and quietly give back the number we are trying to get rid of.
    Cells of classes that cannot be scored simply go unscored.

    Up to ``n_folds`` patients each one is held out in turn, which is the most
    informative thing to do and costs one fit per patient. Beyond that it is
    neither: a hundred and thirteen fits on twenty thousand cells to estimate
    one number, with each fold differing from the next by under one per cent
    of the data. So the patients are instead dealt into ``n_folds`` groups,
    stratified to keep the class mix of each fold close to the whole. The
    guarantee that no slide is on both sides is identical; what is lost is the
    per-patient score, and what is gained is that the thing finishes.
    """
    patients = np.unique(groups)
    if len(patients) < MIN_PATIENTS:
        raise ValueError(
            f"leave-one-patient-out needs at least {MIN_PATIENTS} patients, "
            f"got {len(patients)}. Pass groups=None to split cells instead."
        )
    evaluable = evaluable_classes(labels, n_folds, groups=groups)
    is_evaluable = np.isin(labels, evaluable)

    if len(patients) <= n_folds:
        for patient in patients:
            held_out = groups == patient
            test = np.flatnonzero(held_out & is_evaluable)
            if test.size:
                yield np.flatnonzero(~held_out), test
        return

    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for train, test in splitter.split(np.zeros(len(labels)), labels, groups):
        test = test[is_evaluable[test]]
        if test.size:
            yield train, test


def cross_validated_probabilities(
    features: np.ndarray,
    labels: np.ndarray,
    c_value: float = C_VALUE,
    class_weight: str | None = CLASS_WEIGHT,
    n_folds: int = N_FOLDS,
    *,
    groups: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold probability vectors, NaN for cells that were never held out.

    Each prediction comes from a model that did not see that cell while
    fitting, which is the only way these numbers mean anything. Pass ``groups``
    (one patient identifier per cell) to hold out a whole patient at a time;
    without it the cell level split is kept, so a single patient still works.
    """
    classes = np.array(sorted(set(labels)))
    column = {name: position for position, name in enumerate(classes)}
    probabilities = np.full((len(labels), len(classes)), np.nan)

    folds = (
        rare_aware_folds(labels, n_folds)
        if groups is None
        else patient_folds(labels, groups, n_folds)
    )
    for train, test in folds:
        model = build_model(c_value, class_weight)
        model.fit(features[train], labels[train])

        # A fold does not necessarily train on every class: holding out a
        # patient removes whatever only that patient has. Those columns stay at
        # zero rather than raising, so the matrix keeps one column per class
        # throughout and the fold's own probabilities still sum to one.
        predicted = model.predict_proba(features[test])
        fold_probabilities = np.zeros((len(test), len(classes)))
        for position, name in enumerate(model.classes_):
            fold_probabilities[:, column[name]] = predicted[:, position]
        probabilities[test] = fold_probabilities

    return probabilities, classes


def main() -> None:
    features, meta = load_features()
    labels = meta["label"].to_numpy()
    counts = meta["label"].value_counts()

    # One patient is not enough to hold one out; fall back to splitting cells
    # and say so, rather than failing.
    patients = meta["patient_id"].unique()
    groups = meta["patient_id"].to_numpy() if len(patients) >= MIN_PATIENTS else None
    evaluable = evaluable_classes(labels, groups=groups)

    print(f"{features.shape[0]} cells, {features.shape[1]} features")
    print(f"{len(patients)} patients: {', '.join(sorted(patients))}")
    print(f"{len(counts)} classes, all of them kept\n")
    print(counts.to_string())
    if groups is None:
        print(f"\nsplit: {N_FOLDS} folds over cells (only one patient)")
    else:
        print(f"\nsplit: leave one patient out, {len(patients)} folds")
    print(f"evaluable: {len(evaluable)} of {len(counts)} classes")
    print(
        "training only (cannot be scored yet): "
        + ", ".join(sorted(set(labels) - set(evaluable)))
    )

    probabilities, classes = cross_validated_probabilities(
        features, labels, groups=groups
    )
    scored = ~np.isnan(probabilities).any(axis=1)
    predicted = np.full(len(labels), "", dtype=object)
    predicted[scored] = classes[probabilities[scored].argmax(axis=1)]

    split = "cell level" if groups is None else "leave one patient out"
    print(f"\n--- cross validation ({split}), scored on {scored.sum()} cells ---")
    print(f"accuracy          : {(predicted[scored] == labels[scored]).mean():.3f}")
    print(
        "balanced accuracy : "
        f"{balanced_accuracy_score(labels[scored], predicted[scored]):.3f}"
    )
    print(f"chance (balanced) : {1 / len(evaluable):.3f}\n")
    print(
        classification_report(
            labels[scored], predicted[scored], labels=evaluable, zero_division=0
        )
    )

    # The model that goes downstream is fitted on everything, so it can emit a
    # probability for every class including the ones we cannot score yet.
    final_model = build_model()
    final_model.fit(features, labels)

    output = meta.copy()
    output["evaluated"] = scored
    output["predicted_out_of_fold"] = predicted
    for position, class_name in enumerate(classes):
        output[f"p_{class_name}"] = probabilities[:, position]
    output.to_csv(PREDICTIONS_CSV, index=False)
    print(f"written: {PREDICTIONS_CSV}")

    try:
        import joblib

        joblib.dump({"model": final_model, "classes": classes}, MODEL_PATH)
        print(f"written: {MODEL_PATH}")
    except ImportError:
        print("joblib not installed, skipped saving the fitted model")


if __name__ == "__main__":
    main()
