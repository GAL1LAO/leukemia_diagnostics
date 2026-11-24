"""Score held-out tile detections using the whiteboard metrics."""

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO


def whiteboard_tile_metrics(predictions, annotations):
    """Return squared IoU sum and directed nearest-center distance for one tile."""
    if not len(annotations):
        return 0.0, 0.0
    if not len(predictions):
        return 0.0, float("inf")

    top_left = np.maximum(predictions[:, None, :2], annotations[:, :2])
    bottom_right = np.minimum(predictions[:, None, 2:], annotations[:, 2:])
    intersection = np.maximum(bottom_right - top_left, 0).prod(axis=2)
    prediction_areas = (predictions[:, 2:] - predictions[:, :2]).prod(axis=1)
    annotation_areas = (annotations[:, 2:] - annotations[:, :2]).prod(axis=1)
    union = prediction_areas[:, None] + annotation_areas - intersection
    iou = intersection / union
    prediction_indices, annotation_indices = linear_sum_assignment(iou, maximize=True)

    prediction_centers = (predictions[:, :2] + predictions[:, 2:]) / 2
    annotation_centers = (annotations[:, :2] + annotations[:, 2:]) / 2
    distances = np.linalg.norm(
        annotation_centers[:, None, :] - prediction_centers, axis=2
    )
    return (
        float(np.square(iou[prediction_indices, annotation_indices]).sum()),
        float(distances.min(axis=1).max()),
    )


def load_tile_annotations(image_label_pairs):
    tiles = {}
    for image_path, label_path in image_label_pairs:
        lines = label_path.read_text(encoding="utf-8").splitlines()
        labels = np.array(
            [line.split() for line in lines if line.strip()], dtype=float
        ).reshape(-1, 5)
        with Image.open(image_path) as image:
            scale = np.array(image.size)
        centers = labels[:, 1:3] * scale
        half_sizes = labels[:, 3:5] * scale / 2
        tiles[image_path.resolve()] = np.column_stack(
            (centers - half_sizes, centers + half_sizes)
        )

    if not any(len(boxes) for boxes in tiles.values()):
        raise ValueError("The validation split has no annotated boxes.")
    return tiles


def score_checkpoint(checkpoint, tiles, predict_settings):
    squared_iou_sum = 0.0
    max_distance = 0.0
    prediction_count = 0
    seen = set()
    results = YOLO(str(checkpoint)).predict(
        source=[str(path) for path in tiles], stream=True, **predict_settings
    )
    for result in results:
        image_path = Path(result.path).resolve()
        if image_path in seen or image_path not in tiles:
            raise RuntimeError(f"Unexpected validation result for {image_path}.")
        seen.add(image_path)
        predictions = result.boxes.xyxy.cpu().numpy().astype(float)
        squared_iou, distance = whiteboard_tile_metrics(predictions, tiles[image_path])
        squared_iou_sum += squared_iou
        max_distance = max(max_distance, distance)
        prediction_count += len(predictions)

    if seen != tiles.keys():
        raise RuntimeError(
            "The checkpoint did not return results for every validation tile."
        )

    quality = (
        np.sqrt(squared_iou_sum) / prediction_count
        if prediction_count
        else float("nan")
    )
    return {
        "predictions": prediction_count,
        "Q": quality,
        "D_pixels": max_distance,
        "one_minus_Q_plus_D": 1 - quality + max_distance,
    }
