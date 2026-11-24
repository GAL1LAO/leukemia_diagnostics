"""Parse DICOM ANN (Microscopy Bulk Simple Annotations) into a cell table.

Each consensus ANN file holds one annotation group per cell type. Every group
contains ``NumberOfAnnotations`` rectangles with 4 ``(x, y)`` corners in level-0
pixel coordinates of the slide the file references.

The output has one row per annotated cell::

    cell_id, patient_id, label, code_meaning, x0, y0, x1, y1, cx, cy, w, h,
    referenced_sop_uid, annotation_series_uid, source_file

Example::

    python -m feature_extraction.annotations --data-dir _data
    python -m feature_extraction.annotations --data-dir Data --patient A6BB...
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom

from .config import DATA_DIR, NON_CELL_LABELS, OUTPUT_DIR


def _coordinates(dataset: pydicom.Dataset, group: pydicom.Dataset) -> np.ndarray:
    if "DoublePointCoordinatesData" in group:
        raw, size = group.DoublePointCoordinatesData, 8
    elif "PointCoordinatesData" in group:
        raw, size = group.PointCoordinatesData, 4
    else:
        raise ValueError("annotation group without coordinate data")
    little = dataset.file_meta.TransferSyntaxUID.is_little_endian
    dtype = np.dtype(f"{'<' if little else '>'}f{size}")
    coords = np.frombuffer(raw, dtype=dtype)
    n = int(group.NumberOfAnnotations)
    if coords.size != n * 8:
        raise ValueError(f"expected {n * 8} coordinate values, got {coords.size}")
    return coords.reshape(n, 4, 2).astype(np.float64)


def _code_meaning(group: pydicom.Dataset) -> str:
    seq = group.get("AnnotationPropertyTypeCodeSequence")
    return str(seq[0].CodeMeaning) if seq else ""


def _referenced_sop_uid(dataset: pydicom.Dataset) -> str:
    for series in dataset.get("ReferencedSeriesSequence", []):
        for inst in series.get("ReferencedInstanceSequence", []):
            return str(inst.ReferencedSOPInstanceUID)
    return ""


def parse_annotation_file(path: str | Path) -> pd.DataFrame:
    """All rectangles of one ANN file as a DataFrame."""
    path = Path(path)
    ds = pydicom.dcmread(path, force=True)
    if str(ds.get("AnnotationCoordinateType", "")) != "2D":
        raise ValueError(f"{path.name}: only 2D image coordinates are supported")

    rows = []
    for group in ds.get("AnnotationGroupSequence", []):
        if str(group.get("GraphicType", "")) != "RECTANGLE":
            continue
        coords = _coordinates(ds, group)
        x0, y0 = coords[:, :, 0].min(1), coords[:, :, 1].min(1)
        x1, y1 = coords[:, :, 0].max(1), coords[:, :, 1].max(1)
        rows.append(
            pd.DataFrame(
                {
                    "label": str(group.get("AnnotationGroupLabel", "unlabelled")),
                    "code_meaning": _code_meaning(group),
                    "x0": x0,
                    "y0": y0,
                    "x1": x1,
                    "y1": y1,
                }
            )
        )
    if not rows:
        return pd.DataFrame()

    df = pd.concat(rows, ignore_index=True)
    df["cx"] = (df.x0 + df.x1) / 2
    df["cy"] = (df.y0 + df.y1) / 2
    df["w"] = df.x1 - df.x0
    df["h"] = df.y1 - df.y0
    df["patient_id"] = str(ds.get("PatientID", ""))
    df["series_description"] = str(ds.get("SeriesDescription", ""))
    df["annotation_series_uid"] = str(ds.SeriesInstanceUID)
    df["referenced_sop_uid"] = _referenced_sop_uid(ds)
    df["source_file"] = str(path)
    return df


def find_annotation_files(data_dir: str | Path, kind: str = "consensus") -> list[Path]:
    """Find ANN files below ``data_dir`` by reading DICOM headers.

    ``kind`` is ``"consensus"``, ``"session"`` or ``"all"`` (all labelled boxes).
    Works for both the Zenodo file names and the IDC folder layout.
    """
    found = []
    for path in sorted(Path(data_dir).rglob("*.dcm")):
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True, force=True)
        except Exception:  # noqa: BLE001 - skip unreadable files
            continue
        if str(ds.get("Modality", "")) != "ANN":
            continue
        desc = str(ds.get("SeriesDescription", "")).lower()
        if "cell type labels" not in desc:
            continue  # monolayer ROIs, unlabeled boxes
        if kind == "consensus" and "consensus" not in desc:
            continue
        if kind == "session" and "session" not in desc:
            continue
        found.append(path)
    return found


def load_annotations(
    data_dir: str | Path = DATA_DIR,
    kind: str = "consensus",
    patients: list[str] | None = None,
) -> pd.DataFrame:
    files = find_annotation_files(data_dir, kind)
    frames = [parse_annotation_file(f) for f in files]
    frames = [f for f in frames if len(f)]
    if not frames:
        raise FileNotFoundError(f"no {kind} annotation files found in {data_dir}")
    df = pd.concat(frames, ignore_index=True)
    if patients:
        df = df[df.patient_id.isin(patients)]
    # one consensus file per slide: drop exact duplicates (e.g. Zenodo + IDC copy)
    df = df.drop_duplicates(
        subset=["patient_id", "label", "x0", "y0", "x1", "y1", "series_description"]
    ).reset_index(drop=True)
    df["is_cell"] = ~df.label.isin(NON_CELL_LABELS)
    df.insert(0, "cell_id", [f"{p[:8]}_{i:06d}" for i, p in enumerate(df.patient_id)])
    return df


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="parse consensus ANN files")
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument(
        "--kind", default="consensus", choices=["consensus", "session", "all"]
    )
    parser.add_argument("--patient", nargs="*")
    parser.add_argument("--out", default=OUTPUT_DIR / "annotations.csv")
    args = parser.parse_args(argv)

    df = load_annotations(args.data_dir, args.kind, args.patient)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    print(f"{len(df)} boxes of {df.patient_id.nunique()} patients -> {out}")
    print(f"{df.is_cell.sum()} are white blood cells, {(~df.is_cell).sum()} other")
    print(df[df.is_cell].label.value_counts().to_string())


if __name__ == "__main__":
    main()
