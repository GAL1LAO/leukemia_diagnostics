"""Tests for the slide entry point: detector CSV + slide -> validated bag.

The slide and DinoBloom are stubbed, so these run without a DICOM file, a GPU
or a download. The classifier is the real one shipped in ``models/``: handing
it 768 numbers per cell is exactly what the pipeline does, and it is what would
break if the shipped model and the embedding size drifted apart.
"""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PIL import Image

import feature_extraction.run_slide as module
from feature_extraction.api import as_nested_dict, default_classifier
from feature_extraction.run_slide import read_detections, run_slide

PATIENT = "A6BBC91AE73DD21C0533F735470A9CD0"


def detections(n=5):
    rows = []
    for i in range(n):
        x, y = 1000 + 300 * i, 2000 + 200 * i
        rows.append(
            {
                "cell_id": i,
                "x": x,
                "y": y,
                "x_min": x - 80,
                "y_min": y - 90,
                "x_max": x + 85,
                "y_max": y + 80,
                "confidence": 0.9,
                "trash_pred": i % 2,
                "p_trash": 0.99 if i % 2 else 0.01,
                "quality_pass": not i % 2,
            }
        )
    return pd.DataFrame(rows)


class FakeSlide:
    size = SimpleNamespace(width=20_000, height=20_000)

    def __init__(self):
        self.calls = []

    def close(self):
        pass


def fake_crop(slide, cx, cy, size):
    slide.calls.append((cx, cy, size))
    return Image.new("RGB", (size, size), (200, 100, 150))


def fake_embedder(paths):
    rng = np.random.default_rng(0)
    return rng.normal(size=(len(paths), 768)).astype(np.float32)


@pytest.fixture
def slide(monkeypatch):
    fake = FakeSlide()
    # the real crop function needs wsidicom and a slide; 192 is its CROP_SIZE
    monkeypatch.setattr(
        module, "cut_crops", partial(module.cut_crops, size=192, crop=fake_crop)
    )
    return fake


def test_every_detection_is_used_without_filtering(tmp_path, slide):
    bags = run_slide(
        "unused.dcm",
        detections(),
        patient_id=PATIENT,
        crops_dir=tmp_path,
        reader=slide,
        embedder=fake_embedder,
    )
    bag = bags[PATIENT]
    # rows with quality_pass False and trash_pred 1 are in the bag too
    assert bag.n_cells == 5
    assert bag.cell_ids[0] == "A6BBC91A_det_000000"
    assert len(slide.calls) == 5
    assert all(size == 192 for *_, size in slide.calls)


def test_output_has_the_agreed_shape(tmp_path, slide):
    bags = run_slide(
        "unused.dcm",
        detections(),
        patient_id=PATIENT,
        crops_dir=tmp_path,
        reader=slide,
        embedder=fake_embedder,
    )
    nested = as_nested_dict(bags)
    cell = nested[PATIENT]["A6BBC91A_det_000003"]
    classes = default_classifier("dinobloom-B_logreg").classes_
    assert cell["embedding"].shape == (768,)
    assert cell["probabilities"].shape == (len(classes),)
    assert cell["probabilities"].sum() == pytest.approx(1.0, abs=1e-4)


def test_crops_are_centred_on_the_detector_centre(tmp_path, slide):
    det = detections(1)
    run_slide(
        "unused.dcm",
        det,
        patient_id=PATIENT,
        crops_dir=tmp_path,
        reader=slide,
        embedder=fake_embedder,
    )
    assert slide.calls[0][:2] == (det.x[0], det.y[0])
    assert (tmp_path / PATIENT / "A6BBC91A_det_000000.png").is_file()


def test_coordinates_outside_the_slide_raise(tmp_path, slide):
    det = detections()
    det[["x", "x_min", "x_max"]] += 1_000_000
    with pytest.raises(ValueError, match="level-0"):
        run_slide(
            "unused.dcm",
            det,
            patient_id=PATIENT,
            crops_dir=tmp_path,
            reader=slide,
            embedder=fake_embedder,
        )


def test_missing_and_duplicated_columns_are_rejected():
    with pytest.raises(ValueError, match="missing"):
        read_detections(detections().drop(columns="x_min"))
    twice = pd.concat([detections(2), detections(1)])
    with pytest.raises(ValueError, match="unique"):
        read_detections(twice)
