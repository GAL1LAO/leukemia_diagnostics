"""Contract tests for feature_extraction.api.

These do not need DinoBloom, weights or a GPU: the embedder and the classifier
are stubs. They check the promises the subsystem makes to its consumers, so
they stay valid when the backbone or the classifier is swapped.

Run with::

    python -m pytest tests/test_api_contract.py -q
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from feature_extraction.api import (
    CONTRACT_VERSION,
    CellFeatures,
    as_nested_dict,
    extract_features,
    load_bags,
    save_bags,
    validate_input,
    validate_output,
)

DIM = 8
CLASSES = ["lymphocytic_blast", "promyelocyte", "segmented_neutrophil"]


class StubClassifier:
    """Deterministic softmax over a linear projection of the embedding."""

    classes_ = np.asarray(CLASSES)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(0)
        logits = np.asarray(X) @ rng.normal(size=(X.shape[1], len(CLASSES)))
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        return exp / exp.sum(axis=1, keepdims=True)


def stub_embedder(paths):
    """One row per path, derived from the path so it is reproducible."""
    return np.asarray(
        [[(sum(p.encode()) % 97) / 97 + i for i in range(DIM)] for p in paths],
        dtype=np.float32,
    )


@pytest.fixture
def cells(tmp_path) -> pd.DataFrame:
    rows = []
    for patient in ("PAT_A", "PAT_B"):
        for i in range(3):
            path = tmp_path / f"{patient}_{i}.png"
            Image.new("RGB", (4, 4), color=(i * 20, 10, 10)).save(path)
            rows.append(
                {
                    "cell_id": f"{patient}_{i:06d}",
                    "patient_id": patient,
                    "crop_path": str(path),
                    "label": CLASSES[i % len(CLASSES)],
                }
            )
    return pd.DataFrame(rows)


def run(cells: pd.DataFrame, **kwargs) -> dict[str, CellFeatures]:
    return extract_features(
        cells, embedder=stub_embedder, classifier=StubClassifier(), **kwargs
    )


def test_output_shapes_and_grouping(cells):
    features = run(cells)
    assert set(features) == {"PAT_A", "PAT_B"}
    for bag in features.values():
        assert bag.n_cells == 3
        assert bag.embeddings.shape == (3, DIM)
        assert bag.probabilities.shape == (3, len(CLASSES))
        assert bag.classes == CLASSES
        assert bag.embeddings.dtype == np.float32
        validate_output(bag)


def test_rows_stay_aligned_with_cell_ids(cells):
    """The core invariant: row i of every array belongs to cell_ids[i]."""
    features = run(cells)
    expected = dict(
        zip(cells.cell_id, stub_embedder(cells.crop_path.tolist()), strict=True)
    )
    for bag in features.values():
        for i, cell_id in enumerate(bag.cell_ids):
            assert np.allclose(bag.embeddings[i], expected[cell_id])


def test_no_cell_is_lost_or_duplicated(cells):
    features = run(cells)
    returned = [c for bag in features.values() for c in bag.cell_ids]
    assert sorted(returned) == sorted(cells.cell_id)


def test_probabilities_sum_to_one(cells):
    for bag in run(cells).values():
        assert np.allclose(bag.probabilities.sum(axis=1), 1.0, atol=1e-5)


def test_save_and_load_round_trip(cells, tmp_path):
    features = run(cells)
    out = save_bags(features, tmp_path / "bags")
    assert (out / "manifest.json").is_file()
    reloaded = load_bags(out)
    assert set(reloaded) == set(features)
    for patient, bag in features.items():
        assert reloaded[patient].cell_ids == bag.cell_ids
        assert np.allclose(reloaded[patient].embeddings, bag.embeddings)
        assert np.allclose(reloaded[patient].probabilities, bag.probabilities)
        assert reloaded[patient].classes == bag.classes


def test_nested_dict_shape(cells):
    nested = as_nested_dict(run(cells))
    cell_id = cells.cell_id.iloc[0]
    patient = cells.patient_id.iloc[0]
    assert nested[patient][cell_id]["embedding"].shape == (DIM,)
    assert nested[patient][cell_id]["probabilities"].shape == (len(CLASSES),)


def test_out_of_fold_source_is_used(cells):
    oof = pd.DataFrame({"cell_id": cells.cell_id})
    for i, c in enumerate(CLASSES):
        oof[f"p_{c}"] = 1.0 if i == 0 else 0.0
    features = run(cells, probability_source="out_of_fold", out_of_fold=oof)
    for bag in features.values():
        assert np.allclose(bag.probabilities[:, 0], 1.0)
        assert bag.provenance["probability_source"] == "out_of_fold"


def test_out_of_fold_refuses_unknown_cells(cells):
    oof = pd.DataFrame({"cell_id": cells.cell_id.iloc[:2]})
    for c in CLASSES:
        oof[f"p_{c}"] = 1.0 / len(CLASSES)
    with pytest.raises(ValueError, match="no out-of-fold probability"):
        run(cells, probability_source="out_of_fold", out_of_fold=oof)


def test_duplicate_cell_id_is_rejected(cells):
    broken = pd.concat([cells, cells.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="unique"):
        validate_input(broken)


def test_missing_column_is_rejected(cells):
    with pytest.raises(ValueError, match="missing required column"):
        validate_input(cells.drop(columns="patient_id"))


def test_missing_crop_file_is_rejected(cells):
    broken = cells.copy()
    broken.loc[0, "crop_path"] = "/nowhere/missing.png"
    with pytest.raises(FileNotFoundError):
        validate_input(broken)


def test_bad_bag_is_caught(cells):
    bag = run(cells)["PAT_A"]
    wrong = CellFeatures(
        patient_id=bag.patient_id,
        cell_ids=bag.cell_ids,
        embeddings=bag.embeddings,
        probabilities=np.zeros_like(bag.probabilities),
        classes=bag.classes,
    )
    with pytest.raises(ValueError, match="sum to 1"):
        validate_output(wrong)


def test_contract_version_is_recorded(cells, tmp_path):
    out = save_bags(run(cells), tmp_path / "bags")
    import json

    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["contract_version"] == CONTRACT_VERSION
    assert manifest["n_cells"] == len(cells)
    assert manifest["classes"] == CLASSES
