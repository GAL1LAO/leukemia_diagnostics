"""Tests for the YOLO-to-MIL command-line entry."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from annotation_classification.settings import (
    REQUIRED_CELL_COLUMNS,
    SETTINGS,
    PipelineSettings,
)
from MIL_pipeline.run_full_pipeline import (
    load_cell_csv,
    run_full_pipeline,
)

CELL_CSV = """cell_id,x,y,x_min,y_min,x_max,y_max,confidence,p_trash,quality_pass
0,15,25,10,20,21,31,0.9,0.1,True
1,45,55,40,50,51,61,0.8,0.7,False
"""


class FullPipelineEntryTests(unittest.TestCase):
    def test_cell_csv_is_typed_and_can_be_quality_filtered(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "cells.csv"
            path.write_text(CELL_CSV, encoding="utf-8")

            all_cells = load_cell_csv(path)
            passing_cells = load_cell_csv(path, quality_pass_only=True)

        self.assertEqual(len(all_cells), 2)
        self.assertEqual(len(passing_cells), 1)
        self.assertEqual(all_cells[0]["cell_id"], 0)
        self.assertEqual(all_cells[0]["x_min"], 10)
        self.assertEqual(all_cells[0]["confidence"], 0.9)
        self.assertIs(all_cells[0]["quality_pass"], True)
        self.assertIs(all_cells[1]["quality_pass"], False)

    def test_full_pipeline_forwards_options_then_loads_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "custom.csv"
            output.write_text(CELL_CSV, encoding="utf-8")
            with patch(
                "MIL_pipeline.run_full_pipeline.produce_yolo11n_csv",
                return_value=output,
            ) as produce:
                settings = replace(
                    SETTINGS,
                    input_path=Path("slide"),
                    artifacts=replace(
                        SETTINGS.artifacts,
                        cells_csv=output,
                        weights=Path("weights.pt"),
                    ),
                    device="cpu",
                    confidence=0.4,
                    quality_pass_only=True,
                )
                result = run_full_pipeline(settings)

        produce.assert_called_once_with(settings)
        self.assertEqual(result.cells_csv_path, output)
        self.assertEqual([cell["cell_id"] for cell in result.cells], [0])

    def test_settings_contains_pipeline_input_and_csv_schema(self) -> None:
        self.assertIsInstance(SETTINGS, PipelineSettings)
        self.assertTrue(SETTINGS.input_path.is_absolute())
        self.assertTrue(SETTINGS.artifacts.weights.is_absolute())
        self.assertTrue(SETTINGS.artifacts.cells_csv.is_absolute())
        self.assertEqual(
            REQUIRED_CELL_COLUMNS,
            {"cell_id", "x", "y", "x_min", "y_min", "x_max", "y_max"},
        )


if __name__ == "__main__":
    unittest.main()
