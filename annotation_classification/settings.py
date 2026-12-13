"""Shared default paths and parameters for cell-detection pipelines."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import torch

# To configure
REPO_ROOT: Final = Path(__file__).resolve().parents[1]
DEFAULT_PATIENT_ID: Final = "A6BBC91AE73DD21C0533F735470A9CD0"
DEFAULT_PATIENT_DIR: Final = (
    REPO_ROOT / "_data" / "bonemarrowwsi_pediatricleukemia" / DEFAULT_PATIENT_ID
)
DEFAULT_DICOM_IMAGE_DIR: Final = DEFAULT_PATIENT_DIR / "MS"
DEFAULT_ANNOTATION_DIR: Final = DEFAULT_PATIENT_DIR / "ANN"

# Fixed paths and parameters
DEFAULT_YOLO_OUTPUT_DIR: Final = REPO_ROOT / "outputs" / "yolo11n"
YOLO_WEIGHTS_PATH: Final = (
    REPO_ROOT / "annotation_classification" / "hoefener_cell_detector_best.pt"
)


@dataclass(frozen=True)
class DefaultArtifacts:
    """Filesystem artifacts produced or consumed by the YOLO workflow."""

    weights: Path
    cells_csv: Path
    profile_json: Path
    tiles_csv: Path
    timings_csv: Path
    summary_csv: Path
    region_quality_csv: Path


DEFAULT_ARTIFACTS: Final = DefaultArtifacts(
    weights=DEFAULT_YOLO_OUTPUT_DIR / "hoefener_cell_detector_best.pt",
    cells_csv=DEFAULT_YOLO_OUTPUT_DIR / "MS_cells.csv",
    profile_json=DEFAULT_YOLO_OUTPUT_DIR / "MS_profile.json",
    tiles_csv=DEFAULT_YOLO_OUTPUT_DIR / "MS_tiles.csv",
    timings_csv=DEFAULT_YOLO_OUTPUT_DIR / "MS_timings.csv",
    summary_csv=DEFAULT_YOLO_OUTPUT_DIR / "MS_summary.csv",
    region_quality_csv=DEFAULT_YOLO_OUTPUT_DIR / "iou_quality_by_region.csv",
)

DEFAULT_WEIGHTS: Final = DEFAULT_ARTIFACTS.weights
DEFAULT_OUTPUT_CSV: Final = DEFAULT_ARTIFACTS.cells_csv
DEFAULT_DEVICE: Final = "0" if torch.cuda.is_available() else "cpu"

DEFAULT_CONFIDENCE: Final = 0.25
DEFAULT_TILE_SIZE: Final = 640
DEFAULT_TILE_OVERLAP: Final = 160
DEFAULT_DETECTION_BATCH_SIZE: Final = 16
DEFAULT_TARGET_MPP: Final = 0.97
DEFAULT_DEDUP_RADIUS: Final = 40
DEFAULT_IMAGE_SIZE: Final = 640
DEFAULT_IOU_THRESHOLD: Final = 0.5
DEFAULT_MAX_DETECTIONS: Final = 1000
DEFAULT_LOCAL_RADIUS: Final = 5
DEFAULT_CELL_PATCH_SIZE: Final = 192
DEFAULT_QUALITY_THRESHOLD: Final = 0.5

REQUIRED_CELL_COLUMNS: Final = frozenset(
    {
        "cell_id",
        "x",
        "y",
        "x_min",
        "y_min",
        "x_max",
        "y_max",
    }
)
INTEGER_CELL_COLUMNS: Final = REQUIRED_CELL_COLUMNS
FLOAT_CELL_COLUMNS: Final = frozenset({"confidence", "p_trash"})
BOOLEAN_CELL_COLUMNS: Final = frozenset({"quality_pass"})


@dataclass(frozen=True)
class PipelineSettings:
    """Complete input structure for YOLO detection and MIL CSV loading."""

    input_path: Path = DEFAULT_DICOM_IMAGE_DIR
    artifacts: DefaultArtifacts = DEFAULT_ARTIFACTS
    device: str = DEFAULT_DEVICE
    confidence: float = DEFAULT_CONFIDENCE
    tile_size: int = DEFAULT_TILE_SIZE
    tile_overlap: int = DEFAULT_TILE_OVERLAP
    detection_batch_size: int = DEFAULT_DETECTION_BATCH_SIZE
    target_mpp: float = DEFAULT_TARGET_MPP
    dedup_radius: float = DEFAULT_DEDUP_RADIUS
    image_size: int = DEFAULT_IMAGE_SIZE
    iou_threshold: float = DEFAULT_IOU_THRESHOLD
    max_detections: int = DEFAULT_MAX_DETECTIONS
    local_radius: float = DEFAULT_LOCAL_RADIUS
    cell_patch_size: int = DEFAULT_CELL_PATCH_SIZE
    quality_threshold: float = DEFAULT_QUALITY_THRESHOLD
    quality_pass_only: bool = False


# Edit this single object to configure both executable pipeline entry points.
SETTINGS: Final = PipelineSettings()
