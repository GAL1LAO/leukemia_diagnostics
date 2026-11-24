"""Scan a native-resolution DICOM slide and export YOLO boxes."""

import argparse
import csv
import sys
from importlib.util import find_spec
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from PIL import Image
from wsidicom import WsiDicom

from .config import ScanConfig


def _write_batch(detector, batch, origins, writer):
    count = 0
    for boxes, (x, y, width, height) in zip(
        detector.predict_boxes_batch(batch), origins, strict=True
    ):
        xyxy = np.clip(boxes[:, :4], 0, [width, height, width, height])
        valid = (xyxy[:, 2:] > xyxy[:, :2]).all(axis=1)
        slide_boxes = xyxy[valid] + [x, y, x, y]
        writer.writerows(np.column_stack((slide_boxes, boxes[valid, 4])))
        count += int(valid.sum())
    return count


def scan_slide(config: ScanConfig) -> Path:
    """Apply the wsi2sc brightness filter and write all retained boxes."""
    if find_spec("wsi2sc") is None:
        sys.path.insert(
            0, str(Path(__file__).resolve().parents[1] / "third_party/wsi2sc/src")
        )

    from wsi2sc.filters.brightness import BrightnessFilter
    from wsi2sc.models.yolo import YoloDetector

    fold, precision, checkpoint = config.select_checkpoint()
    slide_files = config.slide_files()
    print(f"Fold {fold} | held-out precision {precision:.2%} | {checkpoint}")
    detector = YoloDetector(
        weights_path=str(checkpoint),
        device="cuda:0" if torch.cuda.is_available() else "cpu",
        imgsz=config.tile_size,
        conf=config.confidence,
        iou=config.nms_iou,
        max_det=config.max_detections,
    )
    tile_filter = BrightnessFilter(**config.brightness)
    output = config.boxes_path(fold)
    output.parent.mkdir(parents=True, exist_ok=True)
    size = config.tile_size
    batch, origins = [], []
    checked = passed = detected = 0

    with (
        WsiDicom.open(slide_files) as slide,
        NamedTemporaryFile(
            mode="w",
            newline="",
            encoding="utf-8",
            dir=output.parent,
            prefix=f"{output.stem}_",
            suffix=".partial",
            delete=False,
        ) as handle,
    ):
        partial = Path(handle.name)
        writer = csv.writer(handle)
        writer.writerow(("x_min", "y_min", "x_max", "y_max", "confidence"))
        slide_size = slide.levels[0].size
        for y in range(0, slide_size.height, size):
            for x in range(0, slide_size.width, size):
                width = min(size, slide_size.width - x)
                height = min(size, slide_size.height - y)
                crop = slide.read_region((x, y), 0, (width, height)).convert("RGB")
                checked += 1
                if not tile_filter.should_discard(np.asarray(crop)):
                    passed += 1
                    if (width, height) != (size, size):
                        padded = Image.new("RGB", (size, size), "white")
                        padded.paste(crop)
                        crop = padded
                    batch.append(np.asarray(crop))
                    origins.append((x, y, width, height))
                    if len(batch) == config.batch_size:
                        detected += _write_batch(detector, batch, origins, writer)
                        batch.clear()
                        origins.clear()
                if checked % 1000 == 0:
                    print(
                        f"{checked:,} checked | {passed:,} passed | {detected:,} boxes"
                    )
        if batch:
            detected += _write_batch(detector, batch, origins, writer)

    partial.replace(output)
    print(f"Saved {detected:,} boxes from {passed:,}/{checked:,} tiles to {output}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    scan_slide(ScanConfig.load(args.config))


if __name__ == "__main__":
    main()
