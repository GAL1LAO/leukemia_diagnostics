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
) -> None:
    """Run YOLO using ``settings``, then load the generated cell rows."""

    cells_csv_path = Path(produce_yolo11n_csv(settings))
    print(f"Saved {len(list(cells_csv_path.open()))} rows to {cells_csv_path}")

    return


def main() -> None:
    """Run the complete pipeline using the active ``SETTINGS`` object."""

    run_full_pipeline(SETTINGS)
    return


if __name__ == "__main__":
    main()
