"""One slide through our whole part: detector CSV + level-0 image -> bag.

This is the entry point the detector (part 1) hands its output to and the MIL
model (part 3) gets its input from. Nothing is trained here: the crops go
through frozen DinoBloom and the classifier shipped in ``models/``.

Input
-----
``slide``
    The **level-0** (full resolution) DICOM instance of the slide, or the
    folder holding the slide's instances (``.../<patient_id>/MS``).
``detections``
    The detector's CSV for that slide, one row per cell, coordinates in
    level-0 pixels of the whole slide::

        cell_id, x, y, x_min, y_min, x_max, y_max,
        confidence, trash_pred, p_trash, quality_pass

    Every row is used. ``quality_pass`` and ``trash_pred`` are carried along
    but not filtered on: which cells to drop is decided once the three parts
    run together, and dropping them here would hide that decision.

Output
------
``{patient_id: CellFeatures}`` from :func:`feature_extraction.api.extract_features`,
validated against ``CONTRACT.md``. ``as_nested_dict`` turns it into::

    {patient_id: {cell_id: {"embedding": (768,), "probabilities": (38,)}}}

``cell_id`` is ``<first 8 of patient>_det_<detector cell_id, 6 digits>``,
the same scheme ``detector_input.py`` uses, so detected cells can never be
mistaken for annotated ones.

The crops are cut exactly like the training crops of the shipped classifier
(``extract_cell_crops.crop_cell``: a fixed 192 px window centred on the cell,
shifted inwards at the slide border) and embedded with the same DinoBloom
size. A crop of another size, or another backbone, would still produce numbers
of the right shape and the classifier would answer nonsense without an error.

Example::

    python -m feature_extraction.run_slide \\
        --slide _data/.../level0.dcm --detections MS_cells.csv --out bags/

    from feature_extraction.run_slide import run_slide
    from feature_extraction.api import as_nested_dict
    bags = run_slide("level0.dcm", "MS_cells.csv")
    as_nested_dict(bags)["A6BB..."]["A6BBC91A_det_000042"]["embedding"]
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import _pipeline
from .api import (
    DEFAULT_EMBEDDING_SIZE,
    REPO_ROOT,
    CellFeatures,
    default_classifier,
    default_embedder,
    extract_features,
    save_bags,
)
from .detector_input import cells_from_crop_rectangles, patient_id_from_path

DEFAULT_RUN = "dinobloom-B_logreg"
DEFAULT_OUT = REPO_ROOT / "outputs" / "detector"

DETECTOR_COLUMNS = ("cell_id", "x", "y", "x_min", "y_min", "x_max", "y_max")
# carried into the cells table when present, never filtered on
CARRIED_COLUMNS = ("trash_pred", "quality_pass")


@dataclass
class _CsvRectangles:
    """The detector CSV in the shape ``cells_from_crop_rectangles`` reads."""

    rectangles_xy: list[np.ndarray]
    cell_ids: list[int]
    x_coordinates: list[int]
    y_coordinates: list[int]
    p_trash: list[float]
    detection_confidences: list[float]
    crop_size: int | None = None


def read_detections(path: str | Path | pd.DataFrame) -> pd.DataFrame:
    """Read the detector CSV, check its columns, keep every row."""
    table = path.copy() if isinstance(path, pd.DataFrame) else pd.read_csv(path)
    missing = [c for c in DETECTOR_COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"detector CSV is missing column(s): {missing}")
    if table.empty:
        raise ValueError("detector CSV has no rows")
    if table.cell_id.duplicated().any():
        raise ValueError("cell_id must be unique within one detector CSV")
    if table[list(DETECTOR_COLUMNS)].isna().any().any():
        raise ValueError("detector CSV has missing values in id or box columns")
    return table.reset_index(drop=True)


def cells_from_detections(
    detections: pd.DataFrame, *, patient_id: str, crops_dir: str | Path
) -> pd.DataFrame:
    """API input table, one row per detection, through ``detector_input``."""
    corners = [
        np.asarray([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
        for x0, y0, x1, y1 in detections[
            ["x_min", "y_min", "x_max", "y_max"]
        ].itertuples(index=False)
    ]
    n = len(detections)
    rectangles = _CsvRectangles(
        rectangles_xy=corners,
        cell_ids=detections.cell_id.astype(int).tolist(),
        x_coordinates=detections.x.round().astype(int).tolist(),
        y_coordinates=detections.y.round().astype(int).tolist(),
        p_trash=detections.get("p_trash", pd.Series([np.nan] * n)).tolist(),
        detection_confidences=detections.get(
            "confidence", pd.Series([np.nan] * n)
        ).tolist(),
    )
    cells = cells_from_crop_rectangles(
        rectangles, patient_id=patient_id, crops_dir=crops_dir
    )
    for column in CARRIED_COLUMNS:
        if column in detections.columns:
            cells[column] = detections[column].to_numpy()
    cells["detector_cell_id"] = detections.cell_id.to_numpy()
    return cells


def slide_patient_id(slide: str | Path) -> str:
    """PatientID from the DICOM header, else a patient id in the path."""
    path = Path(slide)
    if path.is_file():
        import pydicom

        header = pydicom.dcmread(path, stop_before_pixels=True, force=True)
        patient = str(header.get("PatientID", "")).strip()
        if patient:
            return patient
    return patient_id_from_path(path)


def open_level0(slide: str | Path):
    """Open the slide with wsidicom and make sure level 0 is the base level.

    A folder is opened with all its SM instances, as ``extract_cell_crops``
    does. A single file is opened alone; it has to be the level-0 instance,
    which ``check_level0_is_base`` verifies from its pixel spacing.
    """
    crops_module = _pipeline.load("extract_cell_crops")
    path = Path(slide)
    if path.is_dir():
        reader = crops_module.open_slide(path)
    else:
        from wsidicom import WsiDicom

        reader = WsiDicom.open([path])
    crops_module.check_level0_is_base(reader, path)
    return reader


def _check_inside(cells: pd.DataFrame, width: int, height: int) -> None:
    """Coordinates must be level-0 pixels of this slide."""
    outside = (cells.cx < 0) | (cells.cy < 0) | (cells.cx >= width)
    outside |= cells.cy >= height
    if outside.all():
        raise ValueError(
            f"no cell centre lies inside the slide ({width} x {height} px). "
            "Wrong slide, or coordinates not in level-0 pixels of the whole slide?"
        )
    if outside.any():
        print(
            f"WARNING: {int(outside.sum())} cell centres lie outside the slide; "
            "their crops are shifted inwards and do not show the cell"
        )


def cut_crops(
    cells: pd.DataFrame,
    reader,
    *,
    size: int | None = None,
    crop: Callable | None = None,
) -> None:
    """Write the crop of every cell to its ``crop_path``; existing ones are kept.

    ``crop`` defaults to ``extract_cell_crops.crop_cell`` and ``size`` to its
    ``CROP_SIZE``, so these crops are cut exactly like the ones the shipped
    classifier was trained on. Both are parameters only so tests can run
    without a DICOM slide.
    """
    if crop is None or size is None:
        crops_module = _pipeline.load("extract_cell_crops")
        crop = crop or crops_module.crop_cell
        size = size or crops_module.CROP_SIZE

    _check_inside(cells, reader.size.width, reader.size.height)
    start = time.time()
    written = 0
    for position, row in enumerate(cells.itertuples(index=False), start=1):
        path = Path(row.crop_path)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            crop(reader, row.cx, row.cy, size).save(path)
            written += 1
        if position % 200 == 0 or position == len(cells):
            print(f"  crops {position}/{len(cells)} ({time.time() - start:.0f}s)")
    print(f"{written} crops written, {len(cells) - written} already there")


def run_slide(
    slide: str | Path,
    detections: str | Path | pd.DataFrame,
    *,
    patient_id: str | None = None,
    crops_dir: str | Path = DEFAULT_OUT / "crops",
    classifier_run: str = DEFAULT_RUN,
    embedding_size: str = DEFAULT_EMBEDDING_SIZE,
    device: str | None = None,
    reader=None,
    embedder=None,
    classifier=None,
) -> dict[str, CellFeatures]:
    """Detector output of one slide -> one validated bag.

    ``reader``, ``embedder`` and ``classifier`` default to the real slide,
    DinoBloom and the shipped model; they are parameters so the chain can be
    tested without a GPU, a DICOM file or a download.
    """
    patient_id = patient_id or slide_patient_id(slide)
    table = read_detections(detections)
    cells = cells_from_detections(table, patient_id=patient_id, crops_dir=crops_dir)
    print(f"{patient_id}: {len(cells)} detections, all used")

    close = reader is None
    reader = reader or open_level0(slide)
    try:
        cut_crops(cells, reader)
    finally:
        if close:
            reader.close()

    embedding_name = f"dinobloom-{embedding_size.upper()}"
    return extract_features(
        cells,
        embedder=embedder or default_embedder(embedding_size, device),
        classifier=classifier
        or default_classifier(classifier_run, expect_embedding=embedding_name),
        probability_source="model",
        provenance={
            "slide": str(slide),
            "detections": str(detections)
            if not isinstance(detections, pd.DataFrame)
            else "DataFrame",
            "embedding_model": embedding_name,
            "classifier": classifier_run,
            "filter": "none, every detection is used",
        },
    )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="detector CSV + level-0 slide -> embeddings + probabilities"
    )
    parser.add_argument("--slide", required=True, help="level-0 DICOM or MS folder")
    parser.add_argument("--detections", required=True, help="detector CSV")
    parser.add_argument("--patient", help="default: PatientID of the slide")
    parser.add_argument("--run", default=DEFAULT_RUN, help="classifier in models/")
    parser.add_argument("--device", help="cpu, cuda or mps")
    parser.add_argument("--crops", default=DEFAULT_OUT / "crops")
    parser.add_argument("--out", default=DEFAULT_OUT / "bags")
    args = parser.parse_args(argv)

    bags = run_slide(
        args.slide,
        args.detections,
        patient_id=args.patient,
        crops_dir=args.crops,
        classifier_run=args.run,
        device=args.device,
    )
    written = save_bags(bags, args.out)
    for bag in bags.values():
        top = bag.differential().head(3).round(3).to_dict()
        print(f"{bag.patient_id}: {bag.n_cells} cells, most frequent {top}")
    print(f"bags -> {written}")


if __name__ == "__main__":
    main()
