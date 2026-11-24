# Hoefener YOLO training pipeline

Run this pipeline from the repository root using the Python environment in
[Setup](../README.md#setup). The pipeline reads the exported Hoefener ROI images
and YOLO labels directly and runs without a notebook.

## Prepare the inputs

1. Put the ROI export in `hf_data/annotated_data/Hoefener_ROIs/`, or set
   `dataset` in [yolo_training.yaml](../configs/yolo_training.yaml). The export
   must contain `roi_manifest.csv`, `classes.txt`, and the image and label pairs
   referenced by the manifest.
2. Set `weights` to a generic pretrained YOLO checkpoint. The example expects
   `_data/yolo_cell_boxes/weights/yolo11n.pt`. For cross-validation, use weights
   that have never been trained on the held-out slides.
3. If Ultralytics is missing from the repository environment, install it there.

   ```powershell
   py -m uv pip install --python .venv/Scripts/python.exe "ultralytics>=8.3,<9"
   ```

Paths in the YAML are relative to the YAML file. The default settings use five
folds, 1024 × 1024 tiles, 50 epochs per fold, and a fixed seed. `device: auto`
uses CUDA when available and falls back to CPU.

## Run training

```powershell
.venv/Scripts/python.exe -m yolo_training.train configs/yolo_training.yaml
```

The pipeline splits the data by slide, so all ROIs and tiles from one slide stay
in the same fold. If one patient has multiple slides, map those slide IDs to the
same patient ID in `patient_by_slide`. Tiles are exported at native pixel scale.
Boxes labeled `artifact` are excluded, and the remaining boxes are mapped to the
single `cell` class.

| Option | Behavior |
| --- | --- |
| Default | Train and evaluate every fold. |
| `--prepare-only` | Export tiles, labels, and fold assignments. |
| `--fit-final` | Run cross-validation, then train a fresh model on all ROIs. |
| `--final-only` | Train a fresh model on all ROIs without cross-validation. |

Use the fold results to assess performance on held-out slides. Use the all-ROI
checkpoint when you want one model for inference on new slides.

## Find the outputs

Each run creates a timestamped folder under
`_data/yolo_cell_boxes/hoefener/` by default.

| Output | Contents |
| --- | --- |
| `tile_manifest.csv` | Slide and group IDs, ROI IDs, fold assignments, and tile paths. |
| `fold_metrics_*.csv` | Held-out precision, recall, mAP50, mAP50–95, whiteboard `Q`, prediction count, and checkpoint path for each completed fold. |
| `runs/fold_<n>/weights/last.pt` | Final checkpoint for fold `<n>`. |
| `runs/all_patients/weights/last.pt` | Final all-ROI checkpoint, created when requested. |

The whiteboard score is `Q = sqrt(sum(q_i²)) / n`, with `q_i` the matched box IoU
and `n` the number of retained predictions. Read it alongside the prediction
count, since its maximum is `1 / sqrt(n)`. The `q_*` settings in the YAML
control this evaluation. Training uses the standard YOLO detection loss.
