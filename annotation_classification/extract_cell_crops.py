"""Cut one small image per annotated cell out of the whole slide image.

    python annotation_classification/extract_cell_crops.py

Reads outputs/cells.csv (written by load_annotations.py) and writes one PNG per
usable cell into outputs/crops/<patient_id>/. Files are named
<label>_<cell_id>.png so that sorting by name groups them by cell type - open
the folder in Finder with large icons and you have a contact sheet per class
for free.

One folder per patient. Cell identifiers happen to be unique across the whole
dataset today, but nothing in the format guarantees it, and a clash would be
invisible: a crop whose file already exists is skipped, so one patient would
quietly inherit another's image.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pydicom
from wsidicom import WsiDicom

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "_data" / "bonemarrowwsi_pediatricleukemia"
CELLS_CSV = REPO_ROOT / "outputs" / "cells.csv"
CROP_ROOT = REPO_ROOT / "outputs" / "crops"


def patient_ms_dir(patient_id: str, data_root: Path = DATA_ROOT) -> Path:
    """Folder holding the whole slide image instances of one patient."""
    return data_root / patient_id / "MS"


def patient_crop_dir(patient_id: str, crop_root: Path = CROP_ROOT) -> Path:
    """Folder the crops of one patient are written to."""
    return crop_root / patient_id


# Side of the crop, in pixels of the slide's base level. 192 px at 0.11 um/px
# is about 21 um, the same window the wsi2sc pipeline run used, so our crops
# stay comparable with the rest of the project.
CROP_SIZE = 192

# Documented resolution of the base level of this dataset.
BASE_MPP_UM = 0.11


def open_slide(ms_dir: Path) -> WsiDicom:
    """Open the image series, ignoring anything that is not an SM instance.

    wsidicom raises NotImplementedError on the ANN files, because it does not
    support their RECTANGLE graphic type. Filtering by modality keeps the
    dataset layout untouched.
    """
    files = [
        path
        for path in sorted(ms_dir.glob("*.dcm"))
        if str(
            pydicom.dcmread(
                path, stop_before_pixels=True, specific_tags=["Modality"]
            ).Modality
        )
        == "SM"
    ]
    if not files:
        raise FileNotFoundError(f"no SM instances in {ms_dir}")
    return WsiDicom.open(files)


def check_level0_is_base(slide: WsiDicom, ms_dir: Path | None = None) -> None:
    """Fail loudly if level 0 is not the full resolution image.

    Annotation coordinates are base level pixels, and read_region takes a
    position in the pixel grid of the level you ask for. If the base level
    instance is missing from the folder, wsidicom calls the next level down
    "level 0" and every crop lands somewhere else on the slide - without any
    error. This check is the difference between a bug you see now and a bug you
    find three weeks later in the embeddings.
    """
    mpp = float(slide.mpp.width)
    if abs(mpp - BASE_MPP_UM) / BASE_MPP_UM > 0.05:
        raise SystemExit(
            f"level 0 of this series is {mpp:.4f} um/px, expected about "
            f"{BASE_MPP_UM} um/px. The full resolution instance (several GB) "
            f"is probably missing from {ms_dir or 'the MS folder'}. Crops would "
            "be taken from the wrong place on the slide, so stopping here."
        )


def crop_cell(slide: WsiDicom, cx: float, cy: float, size: int):
    """Square crop of ``size`` base level pixels centred on ``(cx, cy)``."""
    width, height = slide.size.width, slide.size.height
    x = min(max(round(cx - size / 2), 0), width - size)
    y = min(max(round(cy - size / 2), 0), height - size)
    return slide.read_region((x, y), 0, (size, size)).convert("RGB")


def main() -> None:
    cells = pd.read_csv(CELLS_CSV)
    if "patient_id" not in cells.columns:
        raise SystemExit(
            f"{CELLS_CSV} has no patient_id column, so it predates the multi "
            "patient layout. Re-run load_annotations.py."
        )
    cells = cells[cells["is_cell"]].reset_index(drop=True)

    for patient_id, group in cells.groupby("patient_id", sort=True):
        ms_dir = patient_ms_dir(patient_id)
        out_dir = patient_crop_dir(patient_id)
        out_dir.mkdir(parents=True, exist_ok=True)

        slide = open_slide(ms_dir)
        check_level0_is_base(slide, ms_dir)
        print(f"\n{patient_id}")
        print(
            f"  slide: {slide.size.width} x {slide.size.height} px "
            f"at {slide.mpp.width:.4f} um/px"
        )
        print(
            f"  cutting {len(group)} crops of {CROP_SIZE} px "
            f"({CROP_SIZE * BASE_MPP_UM:.1f} um) ..."
        )

        for position, row in enumerate(group.itertuples(index=False), start=1):
            image = crop_cell(slide, row.cx, row.cy, CROP_SIZE)
            image.save(out_dir / f"{row.label}_{row.cell_id}.png")
            if position % 25 == 0 or position == len(group):
                print(f"    {position}/{len(group)}")

        slide.close()
        print(f"  written: {out_dir}")


if __name__ == "__main__":
    main()
