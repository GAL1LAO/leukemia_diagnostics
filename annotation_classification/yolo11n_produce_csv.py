"""Run YOLO11n cell-candidate detection through the wsi2sc pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from wsi2sc.config import config_from_dict
from wsi2sc.pipeline import run_pipeline

if __package__:
    from .settings import SETTINGS, PipelineSettings
else:
    from settings import SETTINGS, PipelineSettings


def build_config(
    settings: PipelineSettings = SETTINGS,
) -> dict[str, Any]:
    """Build a YOLO11n config using wsi2sc's brightness tile filter."""

    if not 0.0 <= settings.confidence <= 1.0:
        raise ValueError("confidence must be between 0 and 1.")

    return {
        "data": {
            "input_path": str(settings.input_path),
            "input_format": "dicom",
            "mode": "single",
        },
        "monolayer_filter": {
            "type": "brightness",
            "enabled": True,
        },
        "detection": {
            "model": "yolo11",
            "weights": str(settings.artifacts.weights),
            "tile_size": settings.tile_size,
            "overlap": settings.tile_overlap,
            "batch_size": settings.detection_batch_size,
            "device": settings.device,
            "target_mpp": settings.target_mpp,
            "dedup_radius": settings.dedup_radius,
            "params": {
                "imgsz": settings.image_size,
                "conf": settings.confidence,
                "iou": settings.iou_threshold,
                "max_det": settings.max_detections,
                "radius": settings.local_radius,
            },
        },
        "cell_processing": {
            "patch_size": settings.cell_patch_size,
            "quality": {
                "enabled": True,
                "threshold": settings.quality_threshold,
            },
            "features": {"enabled": False},
        },
        "output": {
            "csv_path": str(settings.artifacts.cells_csv),
            "skip_existing": False,
        },
    }


def produce_yolo11n_csv(
    settings: PipelineSettings = SETTINGS,
) -> Path:
    """Run detection and return the generated cells CSV path."""

    config = config_from_dict(build_config(settings))
    return Path(run_pipeline(config))


def main() -> None:
    csv_path = produce_yolo11n_csv(SETTINGS)
    print(f"Saved YOLO11n detections to {csv_path}")


if __name__ == "__main__":
    main()
