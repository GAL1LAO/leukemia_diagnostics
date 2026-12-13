"""Run YOLO cell detection and load its output for the MIL pipeline."""

from __future__ import annotations

from pathlib import Path

from annotation_classification.settings import (
    SETTINGS,
    PipelineSettings,
)
from annotation_classification.yolo11n_produce_csv import produce_yolo11n_csv


def run_full_pipeline(
    settings: PipelineSettings = SETTINGS,
) -> Path:
    """Run YOLO using ``settings``, then load the generated cell rows."""

    cells_csv_path = Path(produce_yolo11n_csv(settings))

    return cells_csv_path


def main() -> Path:
    """Run the complete pipeline using the active ``SETTINGS`` object."""

    result = run_full_pipeline(SETTINGS)
    selection = "quality-passing " if SETTINGS.quality_pass_only else ""
    print(f"Loaded {len(result.cells)} {selection}cell(s) from {result.cells_csv_path}")
    return result


if __name__ == "__main__":
    csv_path = main()
    print(csv_path)
