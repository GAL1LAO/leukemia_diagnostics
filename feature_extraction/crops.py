"""Cut one square crop per annotated cell and save it as PNG.

Every crop is centred on the bounding box. Its side length is
``max(--size, longest box side * --margin)`` level-0 pixels, so small cells keep
their real size relative to the crop (cell size is a morphological feature) and
large cells still fit. Resizing to the model input happens later in ``embed``.

Slides are read locally if they are found below ``--data-dir`` and streamed
from IDC otherwise (``--source auto``, the default).

Example::

    python -m feature_extraction.crops --patient A6BBC91AE73DD21C0533F735470A9CD0
    python -m feature_extraction.crops --source idc --workers 8
"""

from __future__ import annotations

import argparse
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from PIL import Image

from .config import DATA_DIR, MAX_BOX_SIDE, OUTPUT_DIR
from .slides import index_local_slides, level0, open_local, open_remote


def resolve_slides(cells: pd.DataFrame, data_dir: Path, source: str) -> dict:
    """Map each patient to ``("local", path)`` or ``("idc", url)``."""
    targets: dict[str, tuple[str, str]] = {}
    wanted = cells.groupby("patient_id").referenced_sop_uid.first()

    if source in ("auto", "local"):
        local = index_local_slides(data_dir)
        if len(local):
            by_uid = dict(zip(local.sop_uid, local.path, strict=True))
            lvl0 = level0(local, "patient_id", "columns").set_index("patient_id")
            for patient, uid in wanted.items():
                if uid in by_uid:
                    targets[patient] = ("local", by_uid[uid])
                elif patient in lvl0.index:
                    # ANN from one source, slide from another: same pixels,
                    # different UIDs. Fall back to the level-0 image.
                    targets[patient] = ("local", lvl0.loc[patient, "path"])

    missing = [p for p in wanted.index if p not in targets]
    if missing and source in ("auto", "idc"):
        from .idc_data import slide_instance_table

        idc = slide_instance_table()
        by_uid = dict(zip(idc.SOPInstanceUID, idc.gcs_url, strict=True))
        lvl0 = level0(idc, "PatientID", "TotalPixelMatrixColumns")
        lvl0 = lvl0.set_index("PatientID")
        for patient in missing:
            uid = wanted[patient]
            if uid in by_uid:
                targets[patient] = ("idc", by_uid[uid])
            elif patient in lvl0.index:
                targets[patient] = ("idc", lvl0.loc[patient, "gcs_url"])

    for patient in wanted.index:
        if patient not in targets:
            print(f"WARNING: no slide found for patient {patient}, skipped")
    return targets


def crop_box(row, size: int, margin: float) -> tuple[int, int, int]:
    side = max(size, math.ceil(max(row.w, row.h) * margin))
    x0 = int(round(row.cx - side / 2))
    y0 = int(round(row.cy - side / 2))
    return x0, y0, side


def crop_patient(
    patient: str,
    cells: pd.DataFrame,
    target: tuple[str, str],
    out_dir: Path,
    size: int,
    margin: float,
) -> list[dict]:
    kind, location = target
    opener = open_local if kind == "local" else open_remote
    patient_dir = out_dir / patient
    patient_dir.mkdir(parents=True, exist_ok=True)

    records = []
    start = time.time()
    with opener(location) as slide:
        for i, row in enumerate(cells.itertuples(), 1):
            path = patient_dir / f"{row.cell_id}.png"
            x0, y0, side = crop_box(row, size, margin)
            if not path.exists():
                Image.fromarray(slide.read_region(x0, y0, side)).save(path)
            records.append(
                {
                    "cell_id": row.cell_id,
                    "crop_path": str(path),
                    "crop_x0": x0,
                    "crop_y0": y0,
                    "crop_side": side,
                }
            )
            if i % 100 == 0:
                print(f"  {patient[:8]}: {i}/{len(cells)} ({time.time() - start:.0f}s)")
    print(
        f"{patient}: {len(records)} crops from {kind} slide ({time.time() - start:.0f}s)"
    )
    return records


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="cut single-cell crops")
    parser.add_argument("--annotations", default=OUTPUT_DIR / "annotations.csv")
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("--source", default="auto", choices=["auto", "local", "idc"])
    parser.add_argument("--patient", nargs="*")
    parser.add_argument("--all-boxes", action="store_true", help="include non-cells")
    parser.add_argument("--size", type=int, default=256, help="min crop side (px)")
    parser.add_argument("--margin", type=float, default=1.2)
    parser.add_argument("--workers", type=int, default=4, help="patients in parallel")
    parser.add_argument("--out", default=OUTPUT_DIR / "crops")
    args = parser.parse_args(argv)

    cells = pd.read_csv(args.annotations)
    if args.patient:
        cells = cells[cells.patient_id.isin(args.patient)]
    if not args.all_boxes:
        cells = cells[cells.is_cell]
    too_big = cells[["w", "h"]].max(axis=1) > MAX_BOX_SIDE
    if too_big.any():
        print(f"skipping {too_big.sum()} boxes larger than {MAX_BOX_SIDE} px")
        cells = cells[~too_big]
    out_dir = Path(args.out)

    targets = resolve_slides(cells, Path(args.data_dir), args.source)
    records = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(crop_patient, p, g, targets[p], out_dir, args.size, args.margin)
            for p, g in cells.groupby("patient_id")
            if p in targets
        ]
        for future in as_completed(futures):
            try:
                records.extend(future.result())
            except Exception as err:  # noqa: BLE001 - one bad slide must not stop all
                print(f"WARNING: a slide failed and was skipped: {err!r}")

    index = cells.merge(pd.DataFrame(records), on="cell_id")
    index_path = out_dir.parent / "crops.csv"
    index.to_csv(index_path, index=False)
    print(f"{len(index)} crops -> {index_path}")


if __name__ == "__main__":
    main()
