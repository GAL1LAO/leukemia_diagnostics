"""Read the Hoefener ROI export into one labelled cell table per patient.

    python annotation_classification/load_roi_annotations.py

The export is YOLO detection format. One 2048 x 2048 PNG per region of
interest in ``images/``, one text file of the same name in ``labels/``, and the
class names, one per line, in ``classes.txt``. Every line of a label file is

    <class index> <cx> <cy> <w> <h>

with the four numbers normalised to the width and height of that ROI.

This module produces the same table ``load_annotations.py`` produces for the
DICOM slides - ``patient_id``, ``cell_id``, ``label``, bounding box,
``is_cell`` - so that everything downstream of it stays the same whichever of
the two sources the cells came from. The coordinates are pixels of the ROI,
not of the slide, which is the one thing a reader has to keep in mind: the
crops are cut from the PNG, so no slide, no pyramid level and no wsidicom are
involved anywhere in this path.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import pandas as pd
from cell_labels import NON_CELL_LABELS
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "_data" / "hoefener_rois"

# <running index>_<patient>_<patient>_roi_<number>. The patient identifier is
# repeated; the running index is the export's own counter and is not reliable,
# see discover_rois.
STEM = re.compile(r"^(?P<index>\d+)_(?P<patient>[0-9A-Fa-f]+)_.*_roi_(?P<roi>\d+)$")

# Documented resolution of the slides these regions were cut from, the same
# base level the DICOM path uses. A crop of n pixels therefore covers the same
# amount of tissue in both pipelines.
BASE_MPP_UM = 0.11

# dataset_summary.json declares "only_square_2048": true, and its own counts
# (225 regions, 25 289 boxes) are the counts of the files that actually are
# that size. Two more files were written anyway - whole slide sized, 600 and
# 1500 megapixels - one of them with a label file whose boxes are up to 6000
# pixels wide, which are not single cells. Accepting the declared size is what
# reproduces the summary exactly.
ROI_SIZE = (2048, 2048)


def load_classes(data_root: Path = DATA_ROOT) -> list[str]:
    """Class names in index order, as the label files refer to them."""
    path = data_root / "classes.txt"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. See README.md.")
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def _png_size(path: Path) -> tuple[int, int]:
    """Width and height out of the PNG header, decoding nothing.

    Pillow refuses to open the two whole slide sized files at all - it reads
    them as a decompression bomb - so their size has to be established without
    it, which is twenty four bytes of header.
    """
    with path.open("rb") as handle:
        header = handle.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        raise ValueError(f"not a PNG: {path}")
    width = int.from_bytes(header[16:20], "big")
    height = int.from_bytes(header[20:24], "big")
    return width, height


def scan_regions(
    data_root: Path = DATA_ROOT,
) -> tuple[list[tuple[str, str, str]], list[tuple[str, str]]]:
    """Split the exported files into the regions to use and the ones to skip.

    Returns ``(accepted, rejected)``, where accepted is ``(patient_id, roi_id,
    stem)`` and rejected is ``(stem, reason)``. Two kinds of file are skipped.

    *Not the declared size.* See ``ROI_SIZE``.

    *Exported twice.* Eight regions were written under two consecutive index
    prefixes. The two PNGs are byte identical. The two label files are not: in
    six of the eight pairs the class indices of the trailing rows are shifted
    by one in the higher numbered copy, which turns sixty thrombocytes into
    sixty thrombocyte aggregates - a class with thirty seven members in the
    whole dataset. The lower index is the self consistent copy, so that is the
    one kept.
    """
    images_dir = data_root / "images"
    labels_dir = data_root / "labels"
    if not images_dir.is_dir():
        raise FileNotFoundError(f"{images_dir} not found. See README.md.")

    rejected: list[tuple[str, str]] = []
    candidates: dict[tuple[str, str], list[tuple[int, str]]] = defaultdict(list)
    for path in sorted(images_dir.glob("*.png")):
        match = STEM.match(path.stem)
        if match is None:
            raise ValueError(f"unexpected file name: {path.name}")
        if not (labels_dir / f"{path.stem}.txt").is_file():
            rejected.append((path.stem, "no label file"))
            continue
        size = _png_size(path)
        if size != ROI_SIZE:
            rejected.append((path.stem, f"{size[0]} x {size[1]}, not a region"))
            continue
        key = (match["patient"].upper(), match["roi"])
        candidates[key].append((int(match["index"]), path.stem))

    accepted = []
    for (patient, roi), entries in sorted(candidates.items()):
        keep = min(entries)
        accepted.append((patient, roi, keep[1]))
        rejected.extend(
            (stem, f"duplicate export of {keep[1][:4]}")
            for _, stem in entries
            if stem != keep[1]
        )
    return accepted, sorted(rejected)


def discover_rois(data_root: Path = DATA_ROOT) -> list[tuple[str, str, str]]:
    """``(patient_id, roi_id, stem)`` per usable region. See ``scan_regions``."""
    return scan_regions(data_root)[0]


def discover_patients(data_root: Path = DATA_ROOT) -> list[str]:
    """Identifiers of the patients that are present on disk."""
    found = sorted({patient for patient, _, _ in discover_rois(data_root)})
    if not found:
        raise FileNotFoundError(f"no annotated regions in {data_root}")
    return found


def load_roi(
    patient_id: str,
    roi_id: str,
    stem: str,
    classes: list[str],
    data_root: Path = DATA_ROOT,
) -> pd.DataFrame:
    """One row per annotated box of a single region of interest."""
    image_path = data_root / "images" / f"{stem}.png"
    # Opening does not decode the pixels, only the header, so this is cheap.
    with Image.open(image_path) as image:
        width, height = image.size

    rows = []
    label_path = data_root / "labels" / f"{stem}.txt"
    for position, line in enumerate(label_path.read_text().splitlines()):
        if not line.strip():
            continue
        index, cx, cy, box_w, box_h = line.split()
        cx, cy = float(cx) * width, float(cy) * height
        box_w, box_h = float(box_w) * width, float(box_h) * height
        rows.append(
            {
                "patient_id": patient_id,
                "roi_id": roi_id,
                # Unique within a patient and traceable back to the line of
                # the label file it came from.
                "cell_id": int(roi_id) * 10000 + position,
                "label": classes[int(index)],
                "x0": cx - box_w / 2,
                "y0": cy - box_h / 2,
                "x1": cx + box_w / 2,
                "y1": cy + box_h / 2,
                "cx": cx,
                "cy": cy,
                "box_w": box_w,
                "box_h": box_h,
                # How much room there is around the centre before the crop
                # window would run off the region. The crop step clamps, so a
                # cell closer than half a window to the border ends up off
                # centre; this column is what makes that countable.
                "edge_distance": min(cx, cy, width - cx, height - cy),
                "roi_width": width,
                "roi_height": height,
                "image_path": str(image_path),
            }
        )

    cells = pd.DataFrame(rows)
    cells["is_cell"] = ~cells["label"].isin(NON_CELL_LABELS)
    return cells


def load_all_patients(data_root: Path = DATA_ROOT) -> pd.DataFrame:
    """Every annotated region on disk in one table."""
    classes = load_classes(data_root)
    frames = [
        load_roi(patient, roi, stem, classes, data_root)
        for patient, roi, stem in discover_rois(data_root)
    ]
    if not frames:
        raise FileNotFoundError(f"no annotated regions in {data_root}")
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    accepted, rejected = scan_regions()
    print(f"regions used    : {len(accepted)}")
    print(f"files skipped   : {len(rejected)}")
    for stem, reason in rejected:
        print(f"  {stem[:4]}...{stem[-8:]}  {reason}")
    print()

    cells = load_all_patients()
    usable = cells[cells["is_cell"]]

    print(f"regions   : {len(cells.groupby(['patient_id', 'roi_id']))}")
    print(f"patients  : {cells['patient_id'].nunique()}")
    print(f"annotated : {len(cells)}")
    print(f"usable    : {len(usable)} in {usable['label'].nunique()} classes")
    print(f"excluded  : {len(cells) - len(usable)} (not one countable cell)")

    print("\nclass counts (usable only):")
    per_patient = usable.groupby("label")["patient_id"].nunique()
    for label, count in usable["label"].value_counts().items():
        print(f"  {count:>6}  in {per_patient[label]:>4} patients  {label}")

    out = REPO_ROOT / "outputs" / "hoefener" / "cells.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    cells.to_csv(out, index=False)
    print(f"\nwritten: {out}")
