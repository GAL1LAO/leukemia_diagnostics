"""Prepare a leakage-safe, single-class YOLO dataset from Hoefener ROIs."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
from collections import Counter
from pathlib import Path

FORBIDDEN_PATIENT_ID = "A6BBC91AE73DD21C0533F735470A9CD0"
DEFAULT_SOURCE = Path(
    "C:/Users/Tim Knupfer/.cache/huggingface/hub/"
    "datasets--MarrLab--test_hemato_smears/snapshots/"
    "a112fb724ebba2f4b2fc6c08fcd385b8bfa14622/"
    "annotated_data/Hoefener_ROIs"
)
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "hoefener_dataset"


def _link_or_copy(source: Path, destination: Path) -> None:
    if destination.exists():
        return
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def _single_class_label(source: Path, destination: Path) -> int:
    lines: list[str] = []
    for line_number, line in enumerate(
        source.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"Invalid YOLO label at {source}:{line_number}.")
        coordinates = [float(value) for value in fields[1:]]
        if any(not 0.0 <= value <= 1.0 for value in coordinates):
            raise ValueError(f"Out-of-range YOLO coordinate at {source}:{line_number}.")
        lines.append("0 " + " ".join(fields[1:]))
    destination.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)


def prepare_dataset(
    source: str | Path = DEFAULT_SOURCE,
    output: str | Path = DEFAULT_OUTPUT,
    *,
    validation_fraction: float = 0.2,
    seed: int = 42,
) -> Path:
    """Create hard-linked images and single-class labels split by slide ID."""

    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1.")

    source_path = Path(source).resolve()
    output_path = Path(output).resolve()
    manifest_path = source_path / "roi_manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"ROI manifest does not exist: {manifest_path}")

    with manifest_path.open(newline="", encoding="utf-8") as manifest_file:
        source_rows = list(csv.DictReader(manifest_file))
    forbidden_rows = [
        row for row in source_rows if row["slide_id"] == FORBIDDEN_PATIENT_ID
    ]
    rows = [row for row in source_rows if row not in forbidden_rows]
    if not forbidden_rows:
        raise ValueError("The forbidden patient was not found in the source manifest.")
    if any(row["slide_id"] == FORBIDDEN_PATIENT_ID for row in rows):
        raise AssertionError("Forbidden patient remained after filtering.")

    slide_ids = sorted({row["slide_id"] for row in rows})
    random.Random(seed).shuffle(slide_ids)
    validation_slide_count = max(1, round(len(slide_ids) * validation_fraction))
    validation_slides = set(slide_ids[:validation_slide_count])
    training_slides = set(slide_ids[validation_slide_count:])
    if training_slides & validation_slides:
        raise AssertionError("Training and validation slides overlap.")

    for split in ("train", "val"):
        (output_path / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_path / "labels" / split).mkdir(parents=True, exist_ok=True)

    output_rows: list[dict[str, str | int]] = []
    box_counts: Counter[str] = Counter()
    seen_names: set[str] = set()
    for row in rows:
        image_source = source_path / row["image_path"]
        label_source = source_path / row["label_path"]
        if not image_source.is_file() or not label_source.is_file():
            raise FileNotFoundError(
                f"Missing image/label pair: {image_source}, {label_source}"
            )
        if image_source.name in seen_names:
            raise ValueError(f"Duplicate image name in manifest: {image_source.name}")
        seen_names.add(image_source.name)

        split = "val" if row["slide_id"] in validation_slides else "train"
        image_destination = output_path / "images" / split / image_source.name
        label_destination = output_path / "labels" / split / label_source.name
        _link_or_copy(image_source, image_destination)
        box_counts[split] += _single_class_label(label_source, label_destination)
        output_rows.append(
            {
                "split": split,
                "slide_id": row["slide_id"],
                "roi_id": row["roi_id"],
                "image": str(image_destination),
                "label": str(label_destination),
            }
        )

    split_manifest_path = output_path / "split_manifest.csv"
    with split_manifest_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=["split", "slide_id", "roi_id", "image", "label"],
        )
        writer.writeheader()
        writer.writerows(output_rows)

    dataset_yaml = output_path / "dataset.yaml"
    dataset_yaml.write_text(
        "\n".join(
            [
                f'path: "{output_path.as_posix()}"',
                "train: images/train",
                "val: images/val",
                "names:",
                "  0: cell",
                "",
            ]
        ),
        encoding="utf-8",
    )
    summary = {
        "source": str(source_path),
        "forbidden_patient_id": FORBIDDEN_PATIENT_ID,
        "excluded_roi_count": len(forbidden_rows),
        "training_slide_count": len(training_slides),
        "validation_slide_count": len(validation_slides),
        "training_image_count": sum(row["split"] == "train" for row in output_rows),
        "validation_image_count": sum(row["split"] == "val" for row in output_rows),
        "training_box_count": box_counts["train"],
        "validation_box_count": box_counts["val"],
        "seed": seed,
    }
    (output_path / "preparation_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return dataset_yaml


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=str(DEFAULT_SOURCE))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    prepare_dataset(
        args.source,
        args.output,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )
