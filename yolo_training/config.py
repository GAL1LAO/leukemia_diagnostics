"""Configuration for standalone Hoefener training."""

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass(frozen=True)
class TrainingConfig:
    dataset: Path
    output_dir: Path
    weights: str
    folds: int = 5
    tile_size: int = 1024
    epochs: int = 50
    batch_size: int = 4
    seed: int = 42
    device: str | int = "auto"
    q_confidence: float = 0.25
    q_nms_iou: float = 0.7
    q_max_detections: int = 3000
    patient_by_slide: dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        if self.tile_size <= 0 or self.tile_size % 32:
            raise ValueError("tile_size must be a positive multiple of 32.")
        if (
            self.folds < 2
            or min(self.epochs, self.batch_size, self.q_max_detections) < 1
        ):
            raise ValueError("Use at least two folds and positive training dimensions.")
        if not 0 <= self.q_confidence <= 1 or not 0 <= self.q_nms_iou <= 1:
            raise ValueError("Q thresholds must be between zero and one.")

    @classmethod
    def load(cls, path: Path) -> "TrainingConfig":
        path = path.resolve()
        settings = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        for key in ("dataset", "output_dir"):
            settings[key] = (path.parent / settings[key]).resolve()
        weights = settings["weights"]
        if "/" in weights or "\\" in weights:
            checkpoint = (path.parent / weights).resolve()
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            settings["weights"] = str(checkpoint)
        return cls(**settings)
