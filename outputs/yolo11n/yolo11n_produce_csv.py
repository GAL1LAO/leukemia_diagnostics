"""Run YOLO11n cell-candidate detection through the wsi2sc pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from wsi2sc.config import config_from_dict
from wsi2sc.pipeline import run_pipeline

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DICOM_IMAGE_DIR = (
    REPO_ROOT
    / "_data"
    / "bonemarrowwsi_pediatricleukemia"
    / "A6BBC91AE73DD21C0533F735470A9CD0"
    / "MS"
)
DEFAULT_OUTPUT_CSV = REPO_ROOT / "outputs" / "yolo11n" / "MS_cells.csv"
DEFAULT_WEIGHTS = REPO_ROOT / "outputs" / "yolo11n" / "hoefener_cell_detector_best.pt"
DEFAULT_DEVICE = "0" if torch.cuda.is_available() else "cpu"


def build_config(
    *,
    input_path: str | Path = DEFAULT_DICOM_IMAGE_DIR,
    output_csv: str | Path = DEFAULT_OUTPUT_CSV,
    weights: str | Path = DEFAULT_WEIGHTS,
    device: str = DEFAULT_DEVICE,
    confidence: float = 0.25,
) -> dict[str, Any]:
    """Build a YOLO11n config using wsi2sc's brightness tile filter."""

    return {
        "data": {
            "input_path": str(input_path),
            "input_format": "dicom",
            "mode": "single",
        },
        "monolayer_filter": {
            "type": "brightness",
            "enabled": True,
        },
        "detection": {
            "model": "yolo11",
            "weights": str(weights),
            "tile_size": 640,
            "overlap": 160,
            "batch_size": 16,
            "device": device,
            "target_mpp": 0.97,
            "dedup_radius": 40,
            "params": {
                "imgsz": 640,
                "conf": confidence,
                "iou": 0.5,
                "max_det": 1000,
                "radius": 5,
            },
        },
        "cell_processing": {
            "patch_size": 192,
            "quality": {
                "enabled": True,
                "threshold": 0.5,
            },
            "features": {"enabled": False},
        },
        "output": {
            "csv_path": str(output_csv),
            "skip_existing": False,
        },
    }


def produce_yolo11n_csv(
    *,
    input_path: str | Path = DEFAULT_DICOM_IMAGE_DIR,
    output_csv: str | Path = DEFAULT_OUTPUT_CSV,
    weights: str | Path = DEFAULT_WEIGHTS,
    device: str = DEFAULT_DEVICE,
    confidence: float = 0.25,
) -> Path:
    """Run detection and return the generated cells CSV path."""

    config = config_from_dict(
        build_config(
            input_path=input_path,
            output_csv=output_csv,
            weights=weights,
            device=device,
            confidence=confidence,
        )
    )
    return Path(run_pipeline(config))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a wsi2sc-compatible cells CSV using YOLO11n and the "
            "wsi2sc brightness tile filter."
        )
    )
    parser.add_argument("--input", default=str(DEFAULT_DICOM_IMAGE_DIR))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_CSV))
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument("--confidence", type=float, default=0.25)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    csv_path = produce_yolo11n_csv(
        input_path=args.input,
        output_csv=args.output,
        weights=args.weights,
        device=args.device,
        confidence=args.confidence,
    )
    print(f"Saved YOLO11n detections to {csv_path}")


if __name__ == "__main__":
    main()
