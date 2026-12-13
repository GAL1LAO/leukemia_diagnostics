"""Adapt the detection team's output to the input of ``api.extract_features``.

Their part ends with ``QualityPassCropRectangles`` from
``annotation_classification.geometry_serialization``: level-0 rectangles for
the cells that passed the quality filter, built from the pipeline's cells CSV.
That dataclass is the seam between the two halves of the pipeline, so this
module consumes it rather than re-reading the CSV — the quality filter, the
two CSV layouts and the crop size from the profile JSON stay their business,
in one place, and this side cannot drift from it.

Two things the API still needs are not in their output: which patient the
cells belong to, and where the crop image of each cell lives.

- ``patient_id`` is derived from the path of the cells CSV and checked against
  a pattern. A wrong id would silently merge cells of different people into one
  bag, which nothing downstream would notice, so it raises rather than guesses.
- ``crop_path`` is only filled in when ``crops_dir`` is given, following the
  same layout ``crops.py`` writes: ``<crops_dir>/<patient_id>/<cell_id>.png``.
  Normally you do not fill it in here: ``crops.py`` cuts the crops and writes
  ``crop_path`` itself.

The table this module produces is a drop-in input for ``crops.py``, so the
whole chain is::

    MS_cells.csv                                     their detector
      -> load_quality_pass_crop_rectangles(...)      their loader
      -> cells_from_crop_rectangles(...)             here
      -> crops.py --annotations <that table>         crops, writes crops.csv
      -> api.extract_features(...)                   embeddings + probabilities
      -> api.save_bags(...)                          one bag per patient

``crops.py`` reads ``cell_id, patient_id, cx, cy, w, h, is_cell`` and
``referenced_sop_uid``, so all of them are emitted. ``is_cell`` is ``True``
for every row: the detector's trash filter has already removed what the
annotation pipeline calls a non-cell, so everything left is one.

Keeping all of this out of ``api.py`` is deliberate: path layouts are local and
change, the contract does not. ``extract_features`` stays free of any knowledge
about where files live, which is what lets the same function serve the
detector, the annotation pipeline and a dataset nobody has written yet.

Example::

    from annotation_classification.geometry_serialization import (
        load_quality_pass_crop_rectangles,
    )
    from feature_extraction.detector_input import cells_from_crop_rectangles

    boxes = load_quality_pass_crop_rectangles("outputs/wsi2sc/MS_cells.csv")
    cells = cells_from_crop_rectangles(
        boxes, patient_id="A6BBC91AE73DD21C0533F735470A9CD0", crops_dir="outputs/crops"
    )
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

# A patient/slide id as it appears in this collection: 32 uppercase hex digits,
# e.g. A6BBC91AE73DD21C0533F735470A9CD0. Pass your own pattern if that changes.
PATIENT_ID_PATTERN = re.compile(r"^[0-9A-F]{32}$")

# Marks a cell as predicted rather than annotated, so the two can never be
# confused once they sit in the same table.
SOURCE_TAG = "det"


class CropRectangles(Protocol):
    """The shape of ``QualityPassCropRectangles``.

    Declared structurally on purpose: their module lives on another branch, so
    importing it here would make this file unimportable until the two are
    merged, and would make these tests need their code to run.
    """

    rectangles_xy: list[np.ndarray]
    cell_ids: list[int]
    x_coordinates: list[int]
    y_coordinates: list[int]
    p_trash: list[float]
    detection_confidences: list[float]
    crop_size: int | None


def patient_id_from_path(
    cells_csv: str | Path, *, pattern: re.Pattern[str] = PATIENT_ID_PATTERN
) -> str:
    """Find the patient id in the path of a cells CSV.

    Looks at the file name without its suffix first, then walks up the
    directories, and returns the first part that matches ``pattern``.

    Raises
    ------
    ValueError
        If no part of the path looks like a patient id. Guessing would be worse
        than stopping: pass ``patient_id=...`` explicitly instead.
    """
    path = Path(cells_csv)
    for candidate in [path.stem, *(p.name for p in path.parents)]:
        if pattern.match(candidate):
            return candidate
    raise ValueError(
        f"no patient id matching {pattern.pattern} in {path}. "
        "Pass patient_id=... explicitly, or adjust the pattern."
    )


def _bounds(rectangle_xy: np.ndarray) -> tuple[int, int, int, int]:
    """``(x0, y0, x1, y1)`` of one (4, 2) rectangle, as their matcher does it."""
    rectangle = np.asarray(rectangle_xy, dtype=np.float64)
    if rectangle.shape != (4, 2) or not np.all(np.isfinite(rectangle)):
        raise ValueError("each rectangle must hold four finite (x, y) vertices")
    x0, y0 = rectangle.min(axis=0)
    x1, y1 = rectangle.max(axis=0)
    if x0 >= x1 or y0 >= y1:
        raise ValueError("rectangles must have a positive width and height")
    return int(x0), int(y0), int(x1), int(y1)


def cells_from_crop_rectangles(
    rectangles: CropRectangles,
    *,
    patient_id: str,
    crops_dir: str | Path | None = None,
    referenced_sop_uid: str | None = None,
    source_file: str | Path | None = None,
) -> pd.DataFrame:
    """Turn one patient's ``QualityPassCropRectangles`` into an API input table.

    Parameters
    ----------
    rectangles
        Their output. Already filtered to the cells that passed the quality
        filter — this side does not filter again.
    patient_id
        The patient these cells belong to. ``load_detector_cells`` derives it
        from the path; pass it yourself when calling this directly.
    crops_dir
        Where the crops of these cells already live. Leave it out when
        ``crops.py`` is about to cut them: it writes ``crop_path`` itself.
        When given, the path of a crop is
        ``<crops_dir>/<patient_id>/<cell_id>.png``.
    referenced_sop_uid
        SOPInstanceUID of the slide the detector ran on. ``crops.py`` uses it
        to find that exact slide; without it, it falls back to the patient's
        largest local instance, which is only safe while a patient has one
        slide.

    Returns
    -------
    pandas.DataFrame
        ``cell_id``, ``patient_id``, the box as ``x0, y0, x1, y1, w, h``, the
        detector's centre as ``cx, cy``, ``confidence``, ``p_trash``,
        ``source``, ``is_cell``, ``referenced_sop_uid``, and ``crop_path``
        when ``crops_dir`` was given.
    """
    count = len(rectangles.cell_ids)
    lengths = {
        "rectangles_xy": len(rectangles.rectangles_xy),
        "x_coordinates": len(rectangles.x_coordinates),
        "y_coordinates": len(rectangles.y_coordinates),
        "p_trash": len(rectangles.p_trash),
        "detection_confidences": len(rectangles.detection_confidences),
    }
    mismatched = {k: v for k, v in lengths.items() if v != count}
    if mismatched:
        raise ValueError(
            f"{count} cell_ids but {mismatched} — their fields are not aligned"
        )
    if count == 0:
        raise ValueError("no quality-passing cells in this detector output")

    boxes = np.asarray([_bounds(r) for r in rectangles.rectangles_xy])
    cells = pd.DataFrame(
        {
            "cell_id": [
                f"{patient_id[:8]}_{SOURCE_TAG}_{int(i):06d}"
                for i in rectangles.cell_ids
            ],
            "patient_id": patient_id,
            "x0": boxes[:, 0],
            "y0": boxes[:, 1],
            "x1": boxes[:, 2],
            "y1": boxes[:, 3],
            "w": boxes[:, 2] - boxes[:, 0],
            "h": boxes[:, 3] - boxes[:, 1],
            "cx": np.asarray(rectangles.x_coordinates, dtype=int),
            "cy": np.asarray(rectangles.y_coordinates, dtype=int),
            "confidence": np.asarray(rectangles.detection_confidences, dtype=float),
            "p_trash": np.asarray(rectangles.p_trash, dtype=float),
            "source": SOURCE_TAG,
            # Every quality-passing detection is a cell: the trash filter has
            # already removed what the annotation side calls a non-cell.
            "is_cell": True,
            "referenced_sop_uid": referenced_sop_uid,
        }
    )
    if source_file is not None:
        cells["source_file"] = str(source_file)
    if crops_dir is not None:
        root = Path(crops_dir) / patient_id
        cells["crop_path"] = [str(root / f"{c}.png") for c in cells.cell_id]

    cells.attrs["crop_size"] = rectangles.crop_size
    cells.attrs["detector_cell_ids"] = "int, unique per slide only"
    return cells


def load_detector_cells(
    cells_csv: str | Path | Iterable[str | Path],
    *,
    patient_id: str | None = None,
    crops_dir: str | Path | None = None,
    crop_size: int | None = None,
    referenced_sop_uid: str | None = None,
    pattern: re.Pattern[str] = PATIENT_ID_PATTERN,
) -> pd.DataFrame:
    """Read one or more cells CSVs through their loader into one API input.

    A convenience around ``load_quality_pass_crop_rectangles`` plus
    ``cells_from_crop_rectangles``. Their module is imported here and not at
    the top of the file, so this module stays importable while the two branches
    are not merged.

    Parameters
    ----------
    cells_csv
        One path, or several. Several are concatenated, which is how bags for
        more than one patient are built from per-slide files.
    patient_id
        Overrides the id derived from the path. Only valid for a single CSV.
    crop_size
        Passed straight through for the legacy centre-only CSV layout; ignored
        when the CSV carries real boxes.
    """
    from annotation_classification.geometry_serialization import (
        load_quality_pass_crop_rectangles,
    )

    if isinstance(cells_csv, str | Path):
        paths = [Path(cells_csv)]
    else:
        paths = [Path(p) for p in cells_csv]
    if not paths:
        raise ValueError("no cells CSV given")
    if patient_id is not None and len(paths) > 1:
        raise ValueError(
            "patient_id can only be given for a single CSV; with several files "
            "each one derives its own from its path"
        )

    frames = []
    for path in paths:
        patient = patient_id or patient_id_from_path(path, pattern=pattern)
        boxes = load_quality_pass_crop_rectangles(path, crop_size=crop_size)
        frames.append(
            cells_from_crop_rectangles(
                boxes,
                patient_id=patient,
                crops_dir=crops_dir,
                referenced_sop_uid=referenced_sop_uid,
                source_file=path,
            )
        )
    cells = pd.concat(frames, ignore_index=True)

    duplicated = cells.cell_id[cells.cell_id.duplicated()].unique()
    if len(duplicated):
        raise ValueError(
            f"{len(duplicated)} duplicated cell_id across the given files, "
            f"e.g. {list(duplicated[:3])}. Two slides of one patient collide: "
            "the slide is not part of cell_id yet."
        )

    cells.attrs["source_files"] = [str(p) for p in paths]
    return cells
