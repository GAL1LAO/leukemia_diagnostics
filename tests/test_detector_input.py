"""Tests for adapting the detection team's output to the API input.

They use a stand-in for ``QualityPassCropRectangles`` rather than importing it,
because that dataclass lives on another branch. The stand-in has exactly the
fields the Protocol in ``detector_input`` declares, so if their dataclass gains
or loses a field these tests are where it shows up.

The sharpest tests are about the patient id: it comes from the path, and a
wrong one would merge cells of different people into one bag without anything
downstream noticing.
"""

from __future__ import annotations

import re
import sys
import types
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pytest

from feature_extraction.detector_input import (
    cells_from_crop_rectangles,
    load_detector_cells,
    patient_id_from_path,
)

PATIENT = "A6BBC91AE73DD21C0533F735470A9CD0"
OTHER = "F7177163C833DFF4B38FC8D2872F1EC6"


@dataclass
class FakeRectangles:
    """Stand-in for their QualityPassCropRectangles."""

    rectangles_xy: list[np.ndarray] = field(default_factory=list)
    cell_ids: list[int] = field(default_factory=list)
    x_coordinates: list[int] = field(default_factory=list)
    y_coordinates: list[int] = field(default_factory=list)
    p_trash: list[float] = field(default_factory=list)
    detection_confidences: list[float] = field(default_factory=list)
    crop_size: int | None = 192


def make_rectangles(n=4, start=0):
    def corners(i):
        x0, y0 = 100 + i * 10, 200 + i * 10
        x1, y1 = x0 + 160, y0 + 180
        return np.asarray([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)

    return FakeRectangles(
        rectangles_xy=[corners(i) for i in range(n)],
        cell_ids=list(range(start, start + n)),
        x_coordinates=[180 + i * 10 for i in range(n)],
        y_coordinates=[290 + i * 10 for i in range(n)],
        p_trash=[0.01] * n,
        detection_confidences=[0.87] * n,
    )


def write_csv(tmp_path, patient=PATIENT, name="MS_cells.csv"):
    """An empty marker file: their loader is faked, only the path matters."""
    folder = tmp_path / patient
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text("cell_id,x,y\n")
    return path


@pytest.fixture
def fake_their_loader(monkeypatch):
    """Inject a stand-in for their module, which lives on another branch."""
    module = types.ModuleType("annotation_classification.geometry_serialization")
    calls: list[tuple] = []

    def load_quality_pass_crop_rectangles(path, *, crop_size=None):
        calls.append((str(path), crop_size))
        start = 0 if PATIENT in str(path) else 1000
        return make_rectangles(start=start)

    module.load_quality_pass_crop_rectangles = load_quality_pass_crop_rectangles
    package = types.ModuleType("annotation_classification")
    package.geometry_serialization = module
    monkeypatch.setitem(sys.modules, "annotation_classification", package)
    monkeypatch.setitem(
        sys.modules, "annotation_classification.geometry_serialization", module
    )
    return calls


# --- patient id ----------------------------------------------------------


def test_patient_id_comes_from_the_folder(tmp_path):
    assert patient_id_from_path(write_csv(tmp_path)) == PATIENT


def test_patient_id_comes_from_the_file_name(tmp_path):
    path = write_csv(tmp_path, name=f"{PATIENT}.csv")
    assert patient_id_from_path(path) == PATIENT


def test_unknown_layout_raises_instead_of_guessing(tmp_path):
    folder = tmp_path / "some_run" / "slide_1"
    folder.mkdir(parents=True)
    path = folder / "MS_cells.csv"
    path.write_text("cell_id,x,y\n")
    with pytest.raises(ValueError, match="no patient id"):
        patient_id_from_path(path)


def test_custom_pattern(tmp_path):
    folder = tmp_path / "patient_17"
    folder.mkdir()
    path = folder / "MS_cells.csv"
    path.write_text("cell_id,x,y\n")
    assert (
        patient_id_from_path(path, pattern=re.compile(r"^patient_\d+$")) == "patient_17"
    )


# --- the conversion itself ----------------------------------------------


def test_box_is_derived_from_the_rectangle_corners():
    cells = cells_from_crop_rectangles(make_rectangles(2), patient_id=PATIENT)
    row = cells.iloc[0]
    assert (row.x0, row.y0, row.x1, row.y1) == (100, 200, 260, 380)
    assert (row.w, row.h) == (160, 180)


def test_detector_centre_is_kept_separately():
    """Their x/y is the detection centre, not the box centre: keep both."""
    cells = cells_from_crop_rectangles(make_rectangles(1), patient_id=PATIENT)
    assert (cells.cx.iloc[0], cells.cy.iloc[0]) == (180, 290)


def test_cell_ids_are_prefixed_and_tagged():
    cells = cells_from_crop_rectangles(make_rectangles(3), patient_id=PATIENT)
    assert list(cells.cell_id) == [f"{PATIENT[:8]}_det_{i:06d}" for i in range(3)]


def test_detector_scores_are_carried_through():
    cells = cells_from_crop_rectangles(make_rectangles(2), patient_id=PATIENT)
    assert cells.confidence.tolist() == [0.87, 0.87]
    assert cells.p_trash.tolist() == [0.01, 0.01]
    assert set(cells.source) == {"det"}


def test_crop_path_follows_the_crops_py_layout(tmp_path):
    cells = cells_from_crop_rectangles(
        make_rectangles(1), patient_id=PATIENT, crops_dir=tmp_path / "crops"
    )
    expected = tmp_path / "crops" / PATIENT / f"{cells.cell_id.iloc[0]}.png"
    assert cells.crop_path.iloc[0] == str(expected)


def test_without_crops_dir_there_is_no_crop_path():
    cells = cells_from_crop_rectangles(make_rectangles(1), patient_id=PATIENT)
    assert "crop_path" not in cells.columns


def test_crop_size_is_recorded():
    cells = cells_from_crop_rectangles(make_rectangles(1), patient_id=PATIENT)
    assert cells.attrs["crop_size"] == 192


def test_misaligned_fields_are_caught():
    broken = make_rectangles(3)
    broken.p_trash = [0.1]
    with pytest.raises(ValueError, match="not aligned"):
        cells_from_crop_rectangles(broken, patient_id=PATIENT)


def test_empty_detector_output_is_caught():
    with pytest.raises(ValueError, match="no quality-passing cells"):
        cells_from_crop_rectangles(FakeRectangles(), patient_id=PATIENT)


def test_degenerate_rectangle_is_caught():
    broken = make_rectangles(1)
    broken.rectangles_xy = [np.zeros((4, 2), dtype=np.float32)]
    with pytest.raises(ValueError, match="positive width"):
        cells_from_crop_rectangles(broken, patient_id=PATIENT)


# --- the CSV convenience -------------------------------------------------


def test_load_uses_their_loader_and_derives_the_patient(tmp_path, fake_their_loader):
    path = write_csv(tmp_path)
    cells = load_detector_cells(path, crop_size=192)
    assert set(cells.patient_id) == {PATIENT}
    assert fake_their_loader == [(str(path), 192)]
    assert cells.source_file.iloc[0] == str(path)


def test_explicit_patient_id_overrides_the_path(tmp_path, fake_their_loader):
    cells = load_detector_cells(write_csv(tmp_path), patient_id=OTHER)
    assert set(cells.patient_id) == {OTHER}


def test_several_patients_are_concatenated(tmp_path, fake_their_loader):
    first = write_csv(tmp_path, PATIENT)
    second = write_csv(tmp_path, OTHER)
    cells = load_detector_cells([first, second])
    assert set(cells.patient_id) == {PATIENT, OTHER}
    assert cells.cell_id.is_unique


def test_explicit_patient_id_is_refused_for_several_files(tmp_path, fake_their_loader):
    with pytest.raises(ValueError, match="single CSV"):
        load_detector_cells(
            [write_csv(tmp_path, PATIENT), write_csv(tmp_path, OTHER)],
            patient_id=PATIENT,
        )


def test_two_slides_of_one_patient_are_caught(tmp_path, fake_their_loader):
    """cell_id carries the patient but not the slide, so this must not pass."""
    first = write_csv(tmp_path, PATIENT, name="MS_cells.csv")
    second = write_csv(tmp_path, PATIENT, name="MS_cells_slide2.csv")
    with pytest.raises(ValueError, match="duplicated cell_id"):
        load_detector_cells([first, second])


def test_result_is_accepted_by_the_api_contract(tmp_path, fake_their_loader):
    """The point of the whole module: validate_input must be happy."""
    from feature_extraction.api import validate_input

    crops = tmp_path / "crops" / PATIENT
    crops.mkdir(parents=True)
    cells = load_detector_cells(write_csv(tmp_path), crops_dir=tmp_path / "crops")
    for cell_id in cells.cell_id:
        (crops / f"{cell_id}.png").write_bytes(b"")
    validate_input(cells)
    assert isinstance(cells, pd.DataFrame)


# --- drop-in for crops.py ------------------------------------------------

CROPS_PY_COLUMNS = (
    "cell_id",
    "patient_id",
    "cx",
    "cy",
    "w",
    "h",
    "is_cell",
    "referenced_sop_uid",
)


def test_table_has_every_column_crops_py_reads():
    cells = cells_from_crop_rectangles(make_rectangles(2), patient_id=PATIENT)
    missing = [c for c in CROPS_PY_COLUMNS if c not in cells.columns]
    assert not missing


def test_every_detection_counts_as_a_cell():
    """crops.py drops rows where is_cell is False; the trash filter already ran."""
    cells = cells_from_crop_rectangles(make_rectangles(3), patient_id=PATIENT)
    assert cells.is_cell.all()


def test_sop_uid_is_passed_through_for_slide_lookup():
    uid = "1.2.826.0.1.3680043.8.498.575245162027063152154300623395921504"
    cells = cells_from_crop_rectangles(
        make_rectangles(2), patient_id=PATIENT, referenced_sop_uid=uid
    )
    assert set(cells.referenced_sop_uid) == {uid}


def test_without_sop_uid_the_column_is_still_there():
    cells = cells_from_crop_rectangles(make_rectangles(1), patient_id=PATIENT)
    assert "referenced_sop_uid" in cells.columns
    assert cells.referenced_sop_uid.isna().all()
