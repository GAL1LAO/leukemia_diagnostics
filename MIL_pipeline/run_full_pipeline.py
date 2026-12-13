"""Run YOLO cell detection and load its output for the MIL pipeline."""

from __future__ import annotations

from pathlib import Path

from annotation_classification.settings import (
    SETTINGS,
    PipelineSettings,
)
from feature_extraction.api import as_nested_dict
from feature_extraction.run_slide import run_slide


def run_full_pipeline(
    settings: PipelineSettings = SETTINGS,
) -> None:
    """Run YOLO using ``settings``, then load the generated cell rows."""

    # cells_csv_path = Path(produce_yolo11n_csv(settings))
    # CHANGE!!"!!!!!"
    cells_csv_path = Path(
        r"C:\Users\Tim Knupfer\Documents\Tum\Single Cell Biology\leukemia_diagnostics\outputs\yolo11n\MS_cells.csv"
    )
    print(f"Saved {len(list(cells_csv_path.open()))} rows to {cells_csv_path}")

    output = as_nested_dict(
        run_slide(
            slide=SETTINGS.input_path,
            detections=cells_csv_path,
        )
    )
    print(output)
    return


def main() -> None:
    """Run the complete pipeline using the active ``SETTINGS`` object."""

    run_full_pipeline(SETTINGS)
    return


if __name__ == "__main__":
    main()
