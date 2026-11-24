"""Match predicted cell crop rectangles to DICOM cell annotations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry_serialization import (
    DicomAnnotationRectangles,
    QualityPassCropRectangles,
)


@dataclass(frozen=True)
class PredictionAnnotationMatch:
    """The best annotated-cell candidate for one predicted cell."""

    prediction_index: int
    predicted_cell_id: int
    annotation_index: int | None
    annotation_label: str | None
    annotation_roi_id: int | None
    iou: float
    annotation_coverage: float


def _rectangle_bounds(rectangle_xy: np.ndarray) -> tuple[float, float, float, float]:
    rectangle = np.asarray(rectangle_xy, dtype=np.float64)
    if rectangle.shape != (4, 2) or not np.all(np.isfinite(rectangle)):
        raise ValueError("Each rectangle must contain four finite (x, y) vertices.")

    x_min = float(np.min(rectangle[:, 0]))
    y_min = float(np.min(rectangle[:, 1]))
    x_max = float(np.max(rectangle[:, 0]))
    y_max = float(np.max(rectangle[:, 1]))
    if x_min == x_max or y_min == y_max:
        raise ValueError("Rectangles must have a positive area.")
    return x_min, y_min, x_max, y_max


def _annotation_bounds(
    annotations: DicomAnnotationRectangles,
) -> tuple[np.ndarray, np.ndarray]:
    count = len(annotations.rectangles_xy)
    if len(annotations.labels) != count or len(annotations.roi_ids) != count:
        raise ValueError("Annotation geometry, labels, and ROI IDs are not aligned.")
    if not annotations.rectangles_xy:
        return np.empty((0, 4), dtype=np.float64), np.empty(0, dtype=np.float64)

    bounds = np.asarray(
        [_rectangle_bounds(rectangle) for rectangle in annotations.rectangles_xy],
        dtype=np.float64,
    )
    areas = (bounds[:, 2] - bounds[:, 0]) * (bounds[:, 3] - bounds[:, 1])
    return bounds, areas


def match_predictions_to_annotations(
    predicted_rectangles: QualityPassCropRectangles,
    annotated_rectangles: DicomAnnotationRectangles,
) -> list[PredictionAnnotationMatch]:
    """Report the highest-IoU annotated box for every predicted cell.

    Matching is deterministic and independent for each prediction. IoU ties are
    resolved using center distance, so a non-overlapping prediction reports its
    nearest annotation. More than one prediction may report the same annotation;
    aggregate coverage calculations should count unique annotation indices.
    """

    prediction_count = len(predicted_rectangles.rectangles_xy)
    if len(predicted_rectangles.cell_ids) != prediction_count:
        raise ValueError("Prediction geometry and cell IDs are not aligned.")

    annotation_bounds, annotation_areas = _annotation_bounds(annotated_rectangles)
    if annotation_bounds.size == 0:
        return [
            PredictionAnnotationMatch(
                prediction_index=index,
                predicted_cell_id=cell_id,
                annotation_index=None,
                annotation_label=None,
                annotation_roi_id=None,
                iou=0.0,
                annotation_coverage=0.0,
            )
            for index, cell_id in enumerate(predicted_rectangles.cell_ids)
        ]

    matches: list[PredictionAnnotationMatch] = []
    for prediction_index, (rectangle, cell_id) in enumerate(
        zip(
            predicted_rectangles.rectangles_xy,
            predicted_rectangles.cell_ids,
            strict=True,
        )
    ):
        x_min, y_min, x_max, y_max = _rectangle_bounds(rectangle)
        prediction_area = (x_max - x_min) * (y_max - y_min)

        intersection_widths = np.maximum(
            0.0,
            np.minimum(x_max, annotation_bounds[:, 2])
            - np.maximum(x_min, annotation_bounds[:, 0]),
        )
        intersection_heights = np.maximum(
            0.0,
            np.minimum(y_max, annotation_bounds[:, 3])
            - np.maximum(y_min, annotation_bounds[:, 1]),
        )
        intersection_areas = intersection_widths * intersection_heights
        union_areas = prediction_area + annotation_areas - intersection_areas
        ious = intersection_areas / union_areas

        best_iou = float(np.max(ious))
        candidates = np.flatnonzero(ious == best_iou)
        if candidates.size == 1:
            annotation_index = int(candidates[0])
        else:
            prediction_center = np.asarray(
                [(x_min + x_max) / 2.0, (y_min + y_max) / 2.0]
            )
            annotation_centers = np.column_stack(
                (
                    (
                        annotation_bounds[candidates, 0]
                        + annotation_bounds[candidates, 2]
                    )
                    / 2.0,
                    (
                        annotation_bounds[candidates, 1]
                        + annotation_bounds[candidates, 3]
                    )
                    / 2.0,
                )
            )
            squared_distances = np.sum(
                (annotation_centers - prediction_center) ** 2,
                axis=1,
            )
            annotation_index = int(candidates[int(np.argmin(squared_distances))])
        matches.append(
            PredictionAnnotationMatch(
                prediction_index=prediction_index,
                predicted_cell_id=cell_id,
                annotation_index=annotation_index,
                annotation_label=annotated_rectangles.labels[annotation_index],
                annotation_roi_id=annotated_rectangles.roi_ids[annotation_index],
                iou=float(ious[annotation_index]),
                annotation_coverage=float(
                    intersection_areas[annotation_index]
                    / annotation_areas[annotation_index]
                ),
            )
        )

    return matches
