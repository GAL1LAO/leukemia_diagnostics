"""Display saved level-0 YOLO box detections over a DICOM slide in Napari."""

import argparse
import csv
from pathlib import Path
from weakref import finalize

import numpy as np
from wsidicom import WsiDicom

from .config import ScanConfig


def view_predictions(config: ScanConfig, boxes_csv: Path | None = None):
    """Open a viewer that keeps the slide readable for its lifetime."""
    import napari

    from annotation_classification.visualize_annotations import build_lazy_wsi_pyramid

    if boxes_csv is None:
        fold, _, _ = config.select_checkpoint()
        boxes_csv = config.boxes_path(fold)
    with boxes_csv.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = ("x_min", "y_min", "x_max", "y_max", "confidence")
        detections = np.array(
            [[row[column] for column in columns] for row in reader], dtype=np.float32
        ).reshape(-1, len(columns))

    slide = WsiDicom.open(config.slide_files())
    try:
        viewer = napari.Viewer(title=boxes_csv.stem)
        viewer.add_image(
            build_lazy_wsi_pyramid(slide), multiscale=True, rgb=True, name="Whole slide"
        )
        if len(detections):
            # Napari uses (row, column); the detection CSV uses (x, y).
            rectangles = detections[:, [1, 0, 3, 2]].reshape(-1, 2, 2)
            viewer.add_shapes(
                rectangles,
                shape_type="rectangle",
                edge_color="cyan",
                face_color="transparent",
                edge_width=4,
                features={"confidence": detections[:, 4]},
                name=f"YOLO boxes ({len(detections):,})",
            )
    except Exception:
        slide.close()
        raise

    # In an interactive kernel napari.run() can return while the window is open.
    finalize(viewer, slide.close)
    napari.run()
    return viewer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--boxes", type=Path, help="Load an existing detection CSV.")
    args = parser.parse_args()
    view_predictions(ScanConfig.load(args.config), args.boxes)


if __name__ == "__main__":
    main()
