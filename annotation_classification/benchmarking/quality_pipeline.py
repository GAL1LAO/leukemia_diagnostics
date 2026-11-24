"""Run IoU quality classification for every annotated region."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from annotation_classification.benchmarking.IOU_quality_filter import (
    AnnotatedRegionQualityReport,
    classify_quality_for_each_annotated_region,
)
from annotation_classification.geometry_serialization import (
    load_dicom_annotation_rectangles,
    load_quality_pass_crop_rectangles,
)


def _annotation_files(
    annotation_path: str | Path,
    roi_annotation_path: str | Path,
) -> list[Path]:
    path = Path(annotation_path)
    if path.is_file():
        candidates = [path]
    elif path.is_dir():
        candidates = sorted(path.rglob("*.dcm"))
    else:
        raise FileNotFoundError(f"Annotation path does not exist: {path}")

    resolved_roi_path = Path(roi_annotation_path).resolve()
    files = [
        candidate
        for candidate in candidates
        if candidate.resolve() != resolved_roi_path
    ]
    if not files:
        raise ValueError(f"No cell-annotation DICOM files found in {path}.")
    return files


def write_region_quality_csv(
    reports: list[AnnotatedRegionQualityReport],
    output_path: str | Path,
) -> Path:
    """Write flattened region-level quality results to CSV."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "annotation_name",
        "annotation_source",
        "roi_id",
        "input_prediction_count",
        "roi_prediction_count",
        "matched_prediction_count",
        "annotation_count",
        "covered_annotation_count",
        "matched_prediction_fraction",
        "annotation_coverage",
        "quality_score",
        "iou_threshold",
    ]
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        for report in reports:
            quality = report.quality
            writer.writerow(
                {
                    "annotation_name": report.annotation_name,
                    "annotation_source": report.annotation_source,
                    "roi_id": report.roi_id,
                    "input_prediction_count": quality.input_prediction_count,
                    "roi_prediction_count": quality.roi_prediction_count,
                    "matched_prediction_count": quality.matched_prediction_count,
                    "annotation_count": quality.annotation_count,
                    "covered_annotation_count": quality.covered_annotation_count,
                    "matched_prediction_fraction": quality.matched_prediction_fraction,
                    "annotation_coverage": quality.annotation_coverage,
                    "quality_score": quality.quality_score,
                    "iou_threshold": quality.iou_threshold,
                }
            )
    return path


def run_quality_pipeline(
    predicted_cells_csv_path: str | Path,
    roi_annotation_path: str | Path,
    annotation_path: str | Path,
    *,
    output_path: str | Path | None = None,
    crop_size: int | None = None,
    minimum_fraction_inside_roi: float = 0.5,
    iou_threshold: float = 0.5,
) -> list[AnnotatedRegionQualityReport]:
    """Classify every ROI in every supplied cell-annotation DICOM file."""

    predictions = load_quality_pass_crop_rectangles(
        predicted_cells_csv_path,
        crop_size=crop_size,
    )
    roi_rectangles = load_dicom_annotation_rectangles(roi_annotation_path)

    reports: list[AnnotatedRegionQualityReport] = []
    for annotation_file in _annotation_files(annotation_path, roi_annotation_path):
        annotations = load_dicom_annotation_rectangles(annotation_file)
        reports.extend(
            classify_quality_for_each_annotated_region(
                predictions,
                roi_rectangles,
                annotations,
                minimum_fraction_inside_roi=minimum_fraction_inside_roi,
                iou_threshold=iou_threshold,
            )
        )

    if output_path is not None:
        write_region_quality_csv(reports, output_path)
    return reports


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calculate an IoU quality score for every annotated ROI."
    )
    parser.add_argument("--predictions", required=True, help="Predicted cells CSV.")
    parser.add_argument("--rois", required=True, help="ROI annotation DICOM file.")
    parser.add_argument(
        "--annotations",
        required=True,
        help="Cell-annotation DICOM file or directory.",
    )
    parser.add_argument(
        "--output",
        default="outputs/iou_quality_by_region.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--crop-size",
        type=int,
        help=(
            "Fallback level-0 box size for legacy center-only CSV files; "
            "native box columns take precedence."
        ),
    )
    parser.add_argument("--minimum-roi-coverage", type=float, default=0.5)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    reports = run_quality_pipeline(
        args.predictions,
        args.rois,
        args.annotations,
        output_path=args.output,
        crop_size=args.crop_size,
        minimum_fraction_inside_roi=args.minimum_roi_coverage,
        iou_threshold=args.iou_threshold,
    )
    for report in reports:
        quality = report.quality
        print(
            f"{report.annotation_source} | ROI {report.roi_id}: "
            f"quality={quality.quality_score:.4f}, "
            f"matches={quality.matched_prediction_count}/"
            f"{quality.roi_prediction_count}, "
            f"coverage={quality.covered_annotation_count}/"
            f"{quality.annotation_count}"
        )
    print(f"Saved {len(reports)} region report(s) to {args.output}")


if __name__ == "__main__":
    main()
