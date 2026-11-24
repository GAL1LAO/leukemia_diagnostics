"""Export the Hoefener ROIs, cross-validate YOLO, and optionally fit all ROIs."""

import argparse
import csv
from datetime import datetime
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch
from ultralytics import YOLO

from .config import TrainingConfig
from .dataset import export_hf_folds
from .metrics import load_tile_annotations, score_checkpoint


def fit_detector(config, dataset_yaml, output, run_name, device):
    model = YOLO(config.weights)
    model.train(
        data=str(dataset_yaml),
        imgsz=config.tile_size,
        epochs=config.epochs,
        batch=config.batch_size,
        device=device,
        workers=0,
        seed=config.seed,
        mosaic=0.0,
        amp=False,
        patience=0,
        val=False,
        project=str(output / "runs"),
        name=run_name,
    )
    return Path(model.trainer.last).resolve()


def cross_validate(config, fold_yamls, output, device):
    with (output / "tile_manifest.csv").open(newline="", encoding="utf-8") as handle:
        manifest = list(csv.DictReader(handle))
    q_settings = {
        "imgsz": config.tile_size,
        "conf": config.q_confidence,
        "iou": config.q_nms_iou,
        "max_det": config.q_max_detections,
        "device": device,
        "verbose": False,
    }
    rows = []
    metrics_csv = output / datetime.now().strftime("fold_metrics_%Y%m%d-%H%M%S-%f.csv")
    with metrics_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "fold",
                "precision",
                "recall",
                "map50",
                "map50_95",
                "Q",
                "predictions",
                "checkpoint",
            ),
        )
        writer.writeheader()
        for fold, data_yaml in fold_yamls.items():
            checkpoint = fit_detector(config, data_yaml, output, f"fold_{fold}", device)
            scores = (
                YOLO(str(checkpoint))
                .val(
                    data=str(data_yaml),
                    imgsz=config.tile_size,
                    batch=config.batch_size,
                    device=device,
                    workers=0,
                    project=str(checkpoint.parent.parent),
                    name="held_out",
                )
                .box
            )
            tiles = load_tile_annotations(
                (output / row["image"], output / row["label"])
                for row in manifest
                if int(row["fold"]) == fold
            )
            whiteboard = score_checkpoint(checkpoint, tiles, q_settings)
            row = {
                "fold": fold,
                "precision": scores.mp,
                "recall": scores.mr,
                "map50": scores.map50,
                "map50_95": scores.map,
                "Q": whiteboard["Q"],
                "predictions": whiteboard["predictions"],
                "checkpoint": checkpoint,
            }
            rows.append(row)
            writer.writerow(row)
            handle.flush()
            print(f"Fold {fold}: Q={row['Q']:.6g} ({row['predictions']} predictions)")

    for metric in ("precision", "recall", "map50", "map50_95"):
        values = [row[metric] for row in rows]
        print(f"{metric}: {np.mean(values):.3f} (SD {np.std(values, ddof=1):.3f})")
    print(f"Fold metrics: {metrics_csv}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--prepare-only", action="store_true", help="Export tiles and splits only."
    )
    modes.add_argument(
        "--fit-final",
        action="store_true",
        help="Also train on all ROIs after cross-validation.",
    )
    modes.add_argument(
        "--final-only",
        action="store_true",
        help="Train on all ROIs without cross-validation.",
    )
    args = parser.parse_args()
    config = TrainingConfig.load(args.config)
    output = config.output_dir / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    fold_yamls, full_yaml = export_hf_folds(
        config.dataset,
        output,
        config.folds,
        config.patient_by_slide,
        tile_size=config.tile_size,
        seed=config.seed,
    )
    copyfile(args.config, output / "training_config.yaml")
    print(f"Training run: {output}")
    if args.prepare_only:
        return

    device = config.device
    if device == "auto":
        device = 0 if torch.cuda.is_available() else "cpu"
    if not args.final_only:
        cross_validate(config, fold_yamls, output, device)
    if args.fit_final or args.final_only:
        checkpoint = fit_detector(config, full_yaml, output, "all_patients", device)
        print(f"Final checkpoint: {checkpoint}")


if __name__ == "__main__":
    main()
