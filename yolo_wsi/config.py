"""Load a whole-slide inference configuration relative to its repository."""

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass(frozen=True)
class ScanConfig:
    slide_dir: Path
    metrics_csv: Path
    output_dir: Path
    fold: int | None = None
    tile_size: int = 1024
    batch_size: int = 4
    confidence: float = 0.25
    nms_iou: float = 0.7
    max_detections: int = 3000
    brightness: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.tile_size <= 0 or self.tile_size % 32:
            raise ValueError("tile_size must be a positive multiple of 32.")
        if self.batch_size < 1 or self.max_detections < 1:
            raise ValueError("batch_size and max_detections must be positive.")
        if not 0 <= self.confidence <= 1 or not 0 <= self.nms_iou <= 1:
            raise ValueError("confidence and nms_iou must be between zero and one.")

    @classmethod
    def load(cls, path: str | Path) -> "ScanConfig":
        path = Path(path).resolve()
        settings = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        for key in ("slide_dir", "metrics_csv", "output_dir"):
            settings[key] = (path.parent / settings[key]).resolve()
        return cls(**settings)

    def select_checkpoint(self) -> tuple[int, float, Path]:
        with self.metrics_csv.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        candidates = [
            row
            for row in rows
            if (self.fold is None or int(row["fold"]) == self.fold)
            and math.isfinite(float(row["precision"]))
        ]
        if not candidates:
            raise ValueError(f"No eligible fold in {self.metrics_csv}.")
        selected = max(candidates, key=lambda row: float(row["precision"]))
        checkpoint = Path(selected["checkpoint"])
        if not checkpoint.is_file():
            # A saved run may have been moved to another machine.
            run_name, _, filename = (
                selected["checkpoint"].replace("\\", "/").split("/")[-3:]
            )
            checkpoint = (
                self.metrics_csv.parent / "runs" / run_name / "weights" / filename
            )
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        return int(selected["fold"]), float(selected["precision"]), checkpoint

    def boxes_path(self, fold: int) -> Path:
        return (
            self.output_dir
            / f"{self.slide_dir.parent.name}_fold{fold}_conf{self.confidence:g}.csv"
        )

    def slide_files(self) -> list[Path]:
        files = sorted(self.slide_dir.glob("*.dcm"))
        if not files:
            raise FileNotFoundError(f"No DICOM files in {self.slide_dir}.")
        return files
