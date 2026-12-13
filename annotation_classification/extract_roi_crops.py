"""Cut one small image per annotated cell out of the ROI it was annotated in.

    python annotation_classification/extract_roi_crops.py

Reads outputs/hoefener/cells.csv (written by load_roi_annotations.py) and
writes one PNG per usable cell into outputs/hoefener/crops/<patient_id>/.
Files are named <label>_<cell_id>.png, so sorting by name groups them by cell
type and a folder opened with large icons is a contact sheet per class.

This is the ROI counterpart of extract_cell_crops.py. The difference is the
source: there the crops come out of a multi gigabyte DICOM pyramid through
wsidicom, and the code has to prove that level 0 really is the base level
before it trusts a coordinate. Here the region is a plain 2048 px PNG that was
already cut at the base level, so the coordinates cannot refer to the wrong
level and there is nothing to check. Each region is opened once and all of its
cells are cut from it, because decoding a 2048 px PNG per cell would dominate
the runtime.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
CELLS_CSV = REPO_ROOT / "outputs" / "hoefener" / "cells.csv"
CROP_ROOT = REPO_ROOT / "outputs" / "hoefener" / "crops"

# Side of the crop, in pixels of the slide's base level. Must stay equal to
# CROP_SIZE in extract_cell_crops.py: 192 px at 0.11 um/px is about 21 um, and
# keeping the two equal is what makes crops from the two sources comparable.
# A fixed window rather than the bounding box on purpose - boxes run from 60
# to 300 px, and resizing them to a common size would erase absolute cell
# size, which is what separates myelocyte from metamyelocyte.
CROP_SIZE = 192


def patient_crop_dir(patient_id: str, crop_root: Path = CROP_ROOT) -> Path:
    """Folder the crops of one patient are written to."""
    return crop_root / patient_id


def crop_path(row, crop_root: Path = CROP_ROOT) -> Path:
    """Where the crop of one annotated cell lives."""
    folder = patient_crop_dir(row.patient_id, crop_root)
    return folder / f"{row.label}_{row.cell_id}.png"


def crop_from_roi(
    image: Image.Image, cx: float, cy: float, size: int = CROP_SIZE
) -> Image.Image:
    """Square crop of ``size`` pixels centred on ``(cx, cy)``, clamped inside.

    A cell closer to the border than half a window cannot be centred, so the
    window slides inwards and the cell sits off centre rather than the crop
    being padded. ``edge_distance`` in the cell table says which cells those
    are.
    """
    width, height = image.size
    x = min(max(round(cx - size / 2), 0), max(width - size, 0))
    y = min(max(round(cy - size / 2), 0), max(height - size, 0))
    return image.crop((x, y, x + size, y + size)).convert("RGB")


def write_crops(
    cells: pd.DataFrame,
    crop_root: Path = CROP_ROOT,
    size: int = CROP_SIZE,
    on_progress: Callable[[int, int], None] | None = None,
) -> pd.Series:
    """Write one crop per row and return their paths, indexed like ``cells``.

    A crop whose file already exists is not written again, so an interrupted
    run is resumed by starting it again.
    """
    paths: dict[int, Path] = {}
    regions = list(cells.groupby("image_path", sort=True))
    for position, (image_path, group) in enumerate(regions, start=1):
        pending = {}
        for row in group.itertuples():
            path = crop_path(row, crop_root)
            paths[row.Index] = path
            if not path.exists():
                pending[row.Index] = row

        if pending:
            for row in pending.values():
                patient_crop_dir(row.patient_id, crop_root).mkdir(
                    parents=True, exist_ok=True
                )
            with Image.open(image_path) as image:
                image.load()
                for index, row in pending.items():
                    crop_from_roi(image, row.cx, row.cy, size).save(paths[index])

        if on_progress is not None:
            on_progress(position, len(regions))

    return pd.Series(paths, name="crop_path")


def main() -> None:
    if not CELLS_CSV.is_file():
        raise SystemExit(f"{CELLS_CSV} not found. Run load_roi_annotations.py first.")
    cells = pd.read_csv(CELLS_CSV)
    cells = cells[cells["is_cell"]].reset_index(drop=True)

    off_centre = int((cells["edge_distance"] < CROP_SIZE / 2).sum())
    print(f"{len(cells)} usable cells in {cells['patient_id'].nunique()} patients")
    print(f"crop: {CROP_SIZE} px, about {CROP_SIZE * 0.11:.1f} um")
    print(f"cells too close to a region border to be centred: {off_centre}")

    def report(done: int, total: int) -> None:
        if done % 25 == 0 or done == total:
            print(f"  region {done}/{total}")

    paths = write_crops(cells, on_progress=report)
    print(f"\nwritten: {CROP_ROOT}  ({paths.nunique()} crops)")


if __name__ == "__main__":
    main()
