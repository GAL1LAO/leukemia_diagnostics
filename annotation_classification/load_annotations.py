"""Read the DICOM annotation files into one labelled cell table per patient.

Run it directly to see what is in the data:

    python annotation_classification/load_annotations.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pydicom

from cell_labels import NON_CELL_LABELS

DATA_ROOT = (
    Path(__file__).resolve().parents[1] / "_data" / "bonemarrowwsi_pediatricleukemia"
)

# Codes of the two measurements stored next to every rectangle.
CELL_ID_CODE = "0010197"  # EFO, "single cell identifier"
ROI_ID_CODE = "130489"  # DCM, "referenced region of interest identifier"



def load_consensus(ann_dir: Path) -> pd.DataFrame:
    """Return one row per annotated cell: identifier, label, bounding box."""
    paths = [p for p in sorted(ann_dir.glob("*.dcm")) if "consensus" in p.name]
    if len(paths) != 1:
        raise FileNotFoundError(
            f"expected one consensus file in {ann_dir}, got {paths}"
        )
    dataset = pydicom.dcmread(paths[0])

    rows = []
    for group in dataset.AnnotationGroupSequence:
        label = str(group.AnnotationGroupLabel)

        # Four corners per rectangle, as (x, y) pairs of 32-bit floats.
        corners = np.frombuffer(group.PointCoordinatesData, dtype=np.float32)
        corners = corners.reshape(-1, 4, 2)

        # The identifiers live in a separate sequence, aligned with the corners.
        measurements = {}
        for measurement in group.MeasurementsSequence:
            code = str(measurement.ConceptNameCodeSequence[0].CodeValue)
            raw = measurement.MeasurementValuesSequence[0].FloatingPointValues
            measurements[code] = np.frombuffer(raw, dtype=np.float32)

        for index, box in enumerate(corners):
            rows.append(
                {
                    "cell_id": int(measurements[CELL_ID_CODE][index]),
                    "roi_id": int(measurements[ROI_ID_CODE][index]),
                    "label": label,
                    "x0": float(box[:, 0].min()),
                    "y0": float(box[:, 1].min()),
                    "x1": float(box[:, 0].max()),
                    "y1": float(box[:, 1].max()),
                }
            )

    cells = pd.DataFrame(rows)

    # Three cells are annotated twice with conflicting labels. Mark them as
    # unusable rather than silently keeping whichever row came first.
    duplicated = cells["cell_id"].duplicated(keep=False)
    cells.loc[duplicated, "label"] = "no_consensus_found"
    cells = cells.drop_duplicates(subset="cell_id", keep="first")

    cells["cx"] = (cells["x0"] + cells["x1"]) / 2
    cells["cy"] = (cells["y0"] + cells["y1"]) / 2
    cells["is_cell"] = ~cells["label"].isin(NON_CELL_LABELS)
    return cells.sort_values("cell_id").reset_index(drop=True)


def discover_patients(data_root: Path = DATA_ROOT) -> list[str]:
    """Identifiers of the patients that are present on disk.

    A folder counts as a patient only once it holds an ANN directory, so a
    download that is still running is skipped instead of failing the run half
    way through. Nothing in the code names a patient: adding one is a matter of
    putting its folder here, which is the point.
    """
    if not data_root.is_dir():
        raise FileNotFoundError(f"{data_root} not found. See README.md.")
    found = sorted(p.name for p in data_root.iterdir() if (p / "ANN").is_dir())
    if not found:
        raise FileNotFoundError(f"no patient folders with an ANN/ in {data_root}")
    return found


def load_patient(patient_id: str, data_root: Path = DATA_ROOT) -> pd.DataFrame:
    """``load_consensus`` for one patient, with the identifier kept as a column."""
    cells = load_consensus(data_root / patient_id / "ANN")
    cells.insert(0, "patient_id", patient_id)
    return cells


def load_all_patients(data_root: Path = DATA_ROOT) -> pd.DataFrame:
    """Every patient on disk in one table.

    Cell identifiers are unique across the dataset as it stands, but the pair
    (patient_id, cell_id) is what actually identifies a cell and is what the
    rest of the pipeline keys on.
    """
    frames = [load_patient(p, data_root) for p in discover_patients(data_root)]
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    cells = load_all_patients()

    for patient_id, group in cells.groupby("patient_id", sort=True):
        usable = group[group["is_cell"]]
        print(f"{patient_id}")
        print(f"  cells total : {len(group)}")
        print(f"  usable      : {len(usable)}  in {usable['label'].nunique()} classes")
        print(f"  excluded    : {len(group) - len(usable)}")

    usable = cells[cells["is_cell"]]
    print(
        f"\n{cells['patient_id'].nunique()} patients, {len(usable)} usable cells, "
        f"{usable['label'].nunique()} classes"
    )
    print("\nclass counts (all patients):")
    for label, count in usable["label"].value_counts().items():
        print(f"  {count:>4}  {label}")

    out = Path(__file__).resolve().parents[1] / "outputs" / "cells.csv"
    out.parent.mkdir(exist_ok=True)
    cells.to_csv(out, index=False)
    print(f"\nwritten: {out}")
