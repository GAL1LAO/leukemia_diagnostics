"""Train a cell type classifier on frozen DinoBloom embeddings.

Evaluation uses cross-validation **grouped by patient** so that no patient is in
train and test at the same time (cells of one slide share stain and scanner,
mixing them inflates the scores). With fewer than ``--folds`` patients it falls
back to a stratified split over cells and prints a warning: that result is a
smoke test, not a valid estimate.

After the evaluation the model is refit on all data and saved.

Outputs in ``outputs/feature_extraction/models/<run>/``::

    model.joblib            fitted sklearn pipeline + class list
    metrics.json            per fold and mean scores
    report.txt              per class precision / recall / F1 (out of fold)
    confusion_matrix.png
    oof_probabilities.csv   out-of-fold probability vector for every cell

Example::

    python -m feature_extraction.train --embeddings dinobloom-s --model logreg
    python -m feature_extraction.train --embeddings dinobloom-s --model knn
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import OUTPUT_DIR


def load_dataset(embeddings: str, crops_csv: Path) -> tuple[np.ndarray, pd.DataFrame]:
    path = Path(embeddings)
    if not path.exists():
        path = OUTPUT_DIR / "embeddings" / f"{embeddings}.npz"
    data = np.load(path, allow_pickle=False)
    emb = pd.DataFrame({"cell_id": data["cell_id"], "row": range(len(data["cell_id"]))})
    meta = pd.read_csv(crops_csv).merge(emb, on="cell_id")
    return data["embeddings"][meta.row.to_numpy()], meta.drop(columns="row")


def select_classes(
    meta: pd.DataFrame, min_count: int, rare: str
) -> tuple[pd.Series, list[str]]:
    """Labels used for training; rare classes are dropped or merged."""
    labels = meta.label.where(meta.is_cell)
    counts = labels.value_counts()
    rare_classes = counts[counts < min_count].index
    if rare == "other":
        labels = labels.where(~labels.isin(rare_classes), "other")
    else:
        labels = labels.where(~labels.isin(rare_classes))
    if len(rare_classes):
        print(f"{len(rare_classes)} classes with < {min_count} cells -> {rare}:")
        print("  " + ", ".join(rare_classes))
    return labels, sorted(labels.dropna().unique())


def build_model(name: str, seed: int):
    if name == "logreg":
        clf = LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0)
    elif name == "knn":
        clf = KNeighborsClassifier(n_neighbors=20, weights="distance")
    elif name == "mlp":
        clf = MLPClassifier(
            hidden_layer_sizes=(256,),
            alpha=1e-3,
            early_stopping=True,
            max_iter=500,
            random_state=seed,
        )
    else:
        raise ValueError(name)
    return make_pipeline(StandardScaler(), clf)


def splitter(groups: pd.Series, y: np.ndarray, folds: int, seed: int):
    n_patients = groups.nunique()
    if n_patients >= folds:
        print(f"{folds}-fold CV grouped by patient ({n_patients} patients)")
        cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
        return cv.split(np.zeros(len(y)), y, groups)
    print(
        f"WARNING: only {n_patients} patient(s). Falling back to a split over "
        "cells, which leaks slide information. Use this as a smoke test only."
    )
    folds = min(folds, int(pd.Series(y).value_counts().min()))
    cv = StratifiedKFold(n_splits=max(folds, 2), shuffle=True, random_state=seed)
    return cv.split(np.zeros(len(y)), y)


# Maturation series: a prediction one stage away counts as "within one stage"
MATURATION_SERIES = [
    [
        "myelocytic_blast",
        "promyelocyte",
        "neutrophilic_myelocyte",
        "neutrophilic_metamyelocyte",
        "neutrophilic_band",
        "segmented_neutrophil",
    ],
    [
        "eosinophilic_myelocyte",
        "eosinophilic_metamyelocyte",
        "eosinophilic_band",
        "segmented_eosinophil",
    ],
    [
        "proerythroblast",
        "basophilic_erythroblast",
        "polychromatic_erythroblast",
        "orthochromatic_erythroblast",
    ],
]
_STAGE = {c: (i, j) for i, s in enumerate(MATURATION_SERIES) for j, c in enumerate(s)}


def within_one_stage(y_true, y_pred) -> float:
    """Share of cells that are correct or one maturation stage off."""
    hits = 0
    for t, p in zip(y_true, y_pred, strict=True):
        if t == p:
            hits += 1
        elif t in _STAGE and p in _STAGE:
            (st, it), (sp, ip) = _STAGE[t], _STAGE[p]
            hits += st == sp and abs(it - ip) == 1
    return hits / max(len(y_true), 1)


def scores(y_true, y_pred) -> dict:
    return {
        "within_one_stage": within_one_stage(y_true, y_pred),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def plot_confusion(y_true, y_pred, classes, path: Path) -> None:
    # Figure API instead of pyplot: does not change the backend of a notebook
    from matplotlib.figure import Figure

    cm = confusion_matrix(y_true, y_pred, labels=classes, normalize="true")
    n = len(classes)
    fig = Figure(figsize=(0.45 * n + 3, 0.45 * n + 2.5))
    ax = fig.subplots()
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n), classes, rotation=90, fontsize=8)
    ax.set_yticks(range(n), classes, fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true (row-normalised)")
    fig.colorbar(im, fraction=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="cell type classifier")
    parser.add_argument("--embeddings", default="dinobloom-s", help="name or .npz path")
    parser.add_argument("--crops", default=OUTPUT_DIR / "crops.csv")
    parser.add_argument("--model", default="logreg", choices=["logreg", "knn", "mlp"])
    parser.add_argument("--min-count", type=int, default=10, help="cells per class")
    parser.add_argument("--rare", default="drop", choices=["drop", "other"])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run", help="output folder name")
    args = parser.parse_args(argv)

    X, meta = load_dataset(args.embeddings, Path(args.crops))
    labels, classes = select_classes(meta, args.min_count, args.rare)
    keep = labels.notna().to_numpy()
    X, meta = X[keep], meta[keep].reset_index(drop=True)
    y = labels[keep].to_numpy().astype(str)
    print(
        f"{len(y)} cells, {len(classes)} classes, {meta.patient_id.nunique()} patients"
    )

    run = args.run or f"{Path(args.embeddings).stem}_{args.model}"
    out_dir = OUTPUT_DIR / "models" / run
    out_dir.mkdir(parents=True, exist_ok=True)

    oof = np.zeros((len(y), len(classes)))
    fold_scores = []
    for fold, (tr, te) in enumerate(
        splitter(meta.patient_id, y, args.folds, args.seed)
    ):
        model = build_model(args.model, args.seed).fit(X[tr], y[tr])
        proba = model.predict_proba(X[te])
        # a class can be missing from a training fold: align the columns
        cols = [classes.index(c) for c in model.classes_]
        oof[np.ix_(te, cols)] = proba
        pred = np.asarray(classes)[oof[te].argmax(1)]
        fold_scores.append(scores(y[te], pred))
        print(
            f"fold {fold}: "
            + ", ".join(f"{k} {v:.3f}" for k, v in fold_scores[-1].items())
        )

    y_pred = np.asarray(classes)[oof.argmax(1)]
    summary = {
        "embeddings": str(args.embeddings),
        "model": args.model,
        "n_cells": len(y),
        "n_patients": int(meta.patient_id.nunique()),
        "classes": classes,
        "folds": fold_scores,
        "mean": pd.DataFrame(fold_scores).mean().to_dict(),
        "out_of_fold": scores(y, y_pred),
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "report.txt").write_text(
        classification_report(y, y_pred, labels=classes, zero_division=0)
    )
    plot_confusion(y, y_pred, classes, out_dir / "confusion_matrix.png")

    probs = pd.DataFrame(oof, columns=[f"p_{c}" for c in classes])
    probs.insert(0, "label", y)
    probs.insert(0, "patient_id", meta.patient_id)
    probs.insert(0, "cell_id", meta.cell_id)
    probs.to_csv(out_dir / "oof_probabilities.csv", index=False)

    final = build_model(args.model, args.seed).fit(X, y)
    joblib.dump(
        {
            "model": final,
            "classes": list(final.classes_),
            "embeddings": str(args.embeddings),
        },
        out_dir / "model.joblib",
    )
    print(
        "mean over folds: "
        + ", ".join(f"{k} {v:.3f}" for k, v in summary["mean"].items())
    )
    print(f"results -> {out_dir}")


if __name__ == "__main__":
    main()
