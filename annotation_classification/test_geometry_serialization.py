"""Tests for predicted-box CSV geometry loading."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from annotation_classification.geometry_serialization import (
    load_quality_pass_crop_rectangles,
)


class PredictedBoxCsvTests(unittest.TestCase):
    def test_native_box_columns_are_used_without_a_profile(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "cells.csv"
            path.write_text(
                "cell_id,x,y,x_min,y_min,x_max,y_max,confidence,p_trash,quality_pass\n"
                "0,15,25,10,20,21,31,0.9,0.1,true\n"
                "1,45,55,40,50,51,61,0.8,0.7,false\n",
                encoding="utf-8",
            )

            predictions = load_quality_pass_crop_rectangles(path)

        self.assertEqual(predictions.cell_ids, [0])
        self.assertIsNone(predictions.crop_size)
        self.assertEqual(predictions.detection_confidences, [0.9])
        np.testing.assert_array_equal(
            predictions.rectangles_xy[0],
            np.asarray(
                [[10, 20], [21, 20], [21, 31], [10, 31]],
                dtype=np.float32,
            ),
        )

    def test_legacy_center_only_csv_uses_crop_size_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "cells.csv"
            path.write_text(
                "cell_id,x,y,quality_pass\n0,15,25,true\n",
                encoding="utf-8",
            )

            predictions = load_quality_pass_crop_rectangles(path, crop_size=10)

        self.assertEqual(predictions.crop_size, 10)
        self.assertTrue(np.isnan(predictions.detection_confidences[0]))
        np.testing.assert_array_equal(
            predictions.rectangles_xy[0],
            np.asarray(
                [[10, 20], [20, 20], [20, 30], [10, 30]],
                dtype=np.float32,
            ),
        )

    def test_partial_native_box_schema_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "cells.csv"
            path.write_text(
                "cell_id,x,y,x_min,y_min,x_max\n0,15,25,10,20,21\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "incomplete bounding-box schema"):
                load_quality_pass_crop_rectangles(path, crop_size=10)


if __name__ == "__main__":
    unittest.main()
