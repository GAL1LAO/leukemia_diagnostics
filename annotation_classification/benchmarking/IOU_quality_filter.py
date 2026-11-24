"""Restrict predictions to annotated ROIs and report IoU detection quality."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from annotation_classification.geometry_serialization import (
    DicomAnnotationRectangles,
    QualityPassCropRectangles,
    load_quality_pass_crop_rectangles,
)
from annotation_classification.match_annotations_to_cropped_cells import (
    PredictionAnnotationMatch,
    match_predictions_to_annotations,
)


@dataclass(frozen=True)
class IouQualityReport:
    """Detection-quality components and their normalized L2 score."""

    matches: tuple[PredictionAnnotationMatch, ...]
    input_prediction_count: int
    roi_prediction_count: int
    matched_prediction_count: int
    annotation_count: int
    covered_annotation_count: int
    matched_prediction_fraction: float
    annotation_coverage: float
    quality_score: float
    iou_threshold: float


@dataclass(frozen=True)
class AnnotatedRegionQualityReport:
    """Quality result for one ROI in one cell-annotation instance."""

    annotation_name: str
    annotation_source: str
    roi_id: int
    quality: IouQualityReport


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


def _intersection_union_area(
    rectangle: tuple[float, float, float, float],
    roi_rectangles: Sequence[tuple[float, float, float, float]],
) -> float:
    """Return the area of ``rectangle`` covered by the union of the ROIs."""

    x_min, y_min, x_max, y_max = rectangle
    clipped_rois: list[tuple[float, float, float, float]] = []
    for roi_x_min, roi_y_min, roi_x_max, roi_y_max in roi_rectangles:
        clipped_x_min = max(x_min, roi_x_min)
        clipped_y_min = max(y_min, roi_y_min)
        clipped_x_max = min(x_max, roi_x_max)
        clipped_y_max = min(y_max, roi_y_max)
        if clipped_x_min < clipped_x_max and clipped_y_min < clipped_y_max:
            clipped_rois.append(
                (
                    clipped_x_min,
                    clipped_y_min,
                    clipped_x_max,
                    clipped_y_max,
                )
            )

    if not clipped_rois:
        return 0.0

    x_edges = sorted({x for roi in clipped_rois for x in (roi[0], roi[2])})
    covered_area = 0.0
    for left, right in zip(x_edges, x_edges[1:], strict=False):
        if left == right:
            continue

        y_intervals = sorted(
            (roi_y_min, roi_y_max)
            for roi_x_min, roi_y_min, roi_x_max, roi_y_max in clipped_rois
            if roi_x_min < right and roi_x_max > left
        )
        if not y_intervals:
            continue

        covered_height = 0.0
        interval_start, interval_end = y_intervals[0]
        for next_start, next_end in y_intervals[1:]:
            if next_start <= interval_end:
                interval_end = max(interval_end, next_end)
            else:
                covered_height += interval_end - interval_start
                interval_start, interval_end = next_start, next_end
        covered_height += interval_end - interval_start
        covered_area += (right - left) * covered_height

    return covered_area


def _validate_prediction_metadata(predictions: QualityPassCropRectangles) -> None:
    rectangle_count = len(predictions.rectangles_xy)
    metadata_lengths = {
        "cell_ids": len(predictions.cell_ids),
        "x_coordinates": len(predictions.x_coordinates),
        "y_coordinates": len(predictions.y_coordinates),
        "p_trash": len(predictions.p_trash),
        "detection_confidences": len(predictions.detection_confidences),
    }
    mismatches = {
        name: length
        for name, length in metadata_lengths.items()
        if length != rectangle_count
    }
    if mismatches:
        details = ", ".join(
            f"{name}={length}" for name, length in sorted(mismatches.items())
        )
        raise ValueError(
            f"Predicted rectangle metadata is not aligned: "
            f"rectangles_xy={rectangle_count}, {details}."
        )


def extract_rectangles_in_roi(
    roi_ids: Iterable[int],
    annotation_rectangles: DicomAnnotationRectangles,
) -> DicomAnnotationRectangles:
    """Return annotations whose ROI ID occurs in ``roi_ids``."""

    selected_roi_ids = set(roi_ids)
    annotation_count = len(annotation_rectangles.rectangles_xy)
    if not (
        len(annotation_rectangles.roi_ids)
        == len(annotation_rectangles.labels)
        == len(annotation_rectangles.code_meanings)
        == annotation_count
    ):
        raise ValueError("Annotation rectangle metadata is not aligned.")

    included_indices = [
        index
        for index, roi_id in enumerate(annotation_rectangles.roi_ids)
        if roi_id in selected_roi_ids
    ]
    return DicomAnnotationRectangles(
        name=annotation_rectangles.name,
        rectangles_xy=[
            annotation_rectangles.rectangles_xy[index] for index in included_indices
        ],
        roi_ids=[annotation_rectangles.roi_ids[index] for index in included_indices],
        labels=[annotation_rectangles.labels[index] for index in included_indices],
        code_meanings=[
            annotation_rectangles.code_meanings[index] for index in included_indices
        ],
        source=annotation_rectangles.source,
    )


def filter_rectangles_by_roi_ids(
    predicted_rectangles: QualityPassCropRectangles,
    roi_rectangles: DicomAnnotationRectangles,
    annotated_rectangles: DicomAnnotationRectangles,
    *,
    minimum_fraction_inside: float = 0.5,
) -> QualityPassCropRectangles:
    """Keep predictions with enough area inside the referenced annotated ROIs.

    CSV predictions do not contain ROI IDs. ``annotated_rectangles`` supplies
    the referenced ROI IDs, while ``roi_rectangles`` supplies the corresponding
    ROI geometries.
    """

    if not 0.0 <= minimum_fraction_inside <= 1.0:
        raise ValueError("minimum_fraction_inside must be between 0 and 1.")
    if len(roi_rectangles.rectangles_xy) != len(roi_rectangles.roi_ids):
        raise ValueError("ROI rectangle geometry and ROI IDs are not aligned.")
    _validate_prediction_metadata(predicted_rectangles)

    selected_roi_ids = set(annotated_rectangles.roi_ids)
    selected_roi_bounds = [
        _rectangle_bounds(rectangle)
        for rectangle, roi_id in zip(
            roi_rectangles.rectangles_xy,
            roi_rectangles.roi_ids,
            strict=True,
        )
        if roi_id in selected_roi_ids
    ]

    included_indices: list[int] = []
    for index, rectangle in enumerate(predicted_rectangles.rectangles_xy):
        bounds = _rectangle_bounds(rectangle)
        x_min, y_min, x_max, y_max = bounds
        rectangle_area = (x_max - x_min) * (y_max - y_min)
        covered_area = _intersection_union_area(bounds, selected_roi_bounds)
        if covered_area / rectangle_area >= minimum_fraction_inside:
            included_indices.append(index)

    return QualityPassCropRectangles(
        rectangles_xy=[predicted_rectangles.rectangles_xy[i] for i in included_indices],
        cell_ids=[predicted_rectangles.cell_ids[i] for i in included_indices],
        x_coordinates=[predicted_rectangles.x_coordinates[i] for i in included_indices],
        y_coordinates=[predicted_rectangles.y_coordinates[i] for i in included_indices],
        p_trash=[predicted_rectangles.p_trash[i] for i in included_indices],
        detection_confidences=[
            predicted_rectangles.detection_confidences[i] for i in included_indices
        ],
        crop_size=predicted_rectangles.crop_size,
    )


def calculate_iou_quality_score(
    predicted_rectangles: QualityPassCropRectangles,
    roi_rectangles: DicomAnnotationRectangles,
    annotated_rectangles: DicomAnnotationRectangles,
    *,
    minimum_fraction_inside_roi: float = 0.5,
    iou_threshold: float = 0.5,
) -> IouQualityReport:
    """Match cells inside the ROIs and calculate the normalized L2 score.

    The score components are the fraction of ROI-filtered predictions with an
    IoU strictly greater than ``iou_threshold`` and the fraction of unique
    annotated boxes covered by those predictions. Their normalized L2 norm is
    reported as ``quality_score``.
    """

    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be between 0 and 1.")

    roi_predictions = filter_rectangles_by_roi_ids(
        predicted_rectangles,
        roi_rectangles,
        annotated_rectangles,
        minimum_fraction_inside=minimum_fraction_inside_roi,
    )
    matches = match_predictions_to_annotations(
        roi_predictions,
        annotated_rectangles,
    )
    accepted_matches = [match for match in matches if match.iou > iou_threshold]
    covered_annotation_indices = {
        match.annotation_index
        for match in accepted_matches
        if match.annotation_index is not None
    }

    roi_prediction_count = len(roi_predictions.rectangles_xy)
    annotation_count = len(annotated_rectangles.rectangles_xy)
    matched_prediction_fraction = (
        len(accepted_matches) / roi_prediction_count if roi_prediction_count else 0.0
    )
    annotation_coverage = (
        len(covered_annotation_indices) / annotation_count if annotation_count else 0.0
    )
    quality_score = float(
        np.linalg.norm([matched_prediction_fraction, annotation_coverage])
        / np.sqrt(2.0)
    )

    return IouQualityReport(
        matches=tuple(matches),
        input_prediction_count=len(predicted_rectangles.rectangles_xy),
        roi_prediction_count=roi_prediction_count,
        matched_prediction_count=len(accepted_matches),
        annotation_count=annotation_count,
        covered_annotation_count=len(covered_annotation_indices),
        matched_prediction_fraction=matched_prediction_fraction,
        annotation_coverage=annotation_coverage,
        quality_score=quality_score,
        iou_threshold=iou_threshold,
    )


def filter_iou_quality(
    predicted_cells: QualityPassCropRectangles | str | Path,
    roi_rectangles: DicomAnnotationRectangles,
    annotated_rectangles: DicomAnnotationRectangles,
    *,
    crop_size: int | None = None,
    minimum_fraction_inside_roi: float = 0.5,
    iou_threshold: float = 0.5,
) -> IouQualityReport:
    """Load CSV predictions when necessary and return their IoU quality report."""

    predictions = (
        load_quality_pass_crop_rectangles(predicted_cells, crop_size=crop_size)
        if isinstance(predicted_cells, (str, Path))
        else predicted_cells
    )
    return calculate_iou_quality_score(
        predictions,
        roi_rectangles,
        annotated_rectangles,
        minimum_fraction_inside_roi=minimum_fraction_inside_roi,
        iou_threshold=iou_threshold,
    )


def classify_quality_for_each_annotated_region(
    predicted_cells: QualityPassCropRectangles | str | Path,
    roi_rectangles: DicomAnnotationRectangles,
    annotated_rectangles: DicomAnnotationRectangles,
    *,
    crop_size: int | None = None,
    minimum_fraction_inside_roi: float = 0.5,
    iou_threshold: float = 0.5,
) -> list[AnnotatedRegionQualityReport]:
    """Calculate an independent quality report for every annotated ROI ID."""

    predictions = (
        load_quality_pass_crop_rectangles(predicted_cells, crop_size=crop_size)
        if isinstance(predicted_cells, (str, Path))
        else predicted_cells
    )
    reports: list[AnnotatedRegionQualityReport] = []
    for roi_id in sorted(set(annotated_rectangles.roi_ids)):
        region_annotations = extract_rectangles_in_roi(
            [roi_id],
            annotated_rectangles,
        )
        quality = calculate_iou_quality_score(
            predictions,
            roi_rectangles,
            region_annotations,
            minimum_fraction_inside_roi=minimum_fraction_inside_roi,
            iou_threshold=iou_threshold,
        )
        reports.append(
            AnnotatedRegionQualityReport(
                annotation_name=annotated_rectangles.name,
                annotation_source=annotated_rectangles.source,
                roi_id=roi_id,
                quality=quality,
            )
        )
    return reports
