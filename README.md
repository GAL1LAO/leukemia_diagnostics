# End-to-End_AI_for_Bone_Marrow_Smear_Based_Leukemia_Diagnostics
Project with Helmholz and TUM as a part of the Computational Method for Single Cell Biology

## Setup

The project requires Python 3.11 or newer and uses `uv` to create the virtual
environment and install dependencies. The `wsi2sc` pipeline is included as a Git
submodule and installed in editable mode from `third_party/wsi2sc`. You need
GitHub access to that repository before initializing the submodule.

For a fresh clone, include all submodules:

```powershell
git clone --recurse-submodules https://github.com/GAL1LAO/leukemia_diagnostics.git
Set-Location leukemia_diagnostics
```

If the repository is already cloned, initialize or update the submodule instead:

```powershell
git submodule update --init --recursive
```

Install `uv`, then create `.venv` and synchronize all project, third-party, and
development dependencies declared in `pyproject.toml`:

```powershell
py -m pip install uv
py -m uv sync --locked
```

Verify that the third-party package is available:

```powershell
.\.venv\Scripts\python.exe -c "import wsi2sc; print(wsi2sc.__version__)"
```

To run the project notebooks in VS Code, open a notebook and select the Python
interpreter under `.venv` as its kernel.

[`notebooks/wsi2sc_core_functions.ipynb`](notebooks/wsi2sc_core_functions.ipynb)
documents the submodule's core configuration, reader, sampling, factory, and
pipeline APIs with guarded examples for the local DICOM slide.

After changing `pyproject.toml` or updating the submodule, regenerate and apply
the lockfile with `py -m uv lock` followed by `py -m uv sync`. Commit the updated
`uv.lock` whenever dependency resolution changes.

## Downloading the data

The DICOM data is not stored in this repository. Download the image and
annotation series from the original **Bone Marrow WSI – Pediatric Leukemia**
dataset using the identifiers below, and place the series under
`_data/bonemarrowwsi_pediatricleukemia/A6BBC91AE73DD21C0533F735470A9CD0/`.

| Identifier | Value |
| --- | --- |
| Patient ID | `A6BBC91AE73DD21C0533F735470A9CD0` |
| StudyInstanceUID | `1.2.826.0.1.3680043.8.498.59505406792209197618128317514282530941` |
| WSI SeriesInstanceUID | `1.2.826.0.1.3680043.8.498.63168619527270722340105054684865144558` |
| Consensus annotation SeriesInstanceUID | `1.2.826.0.1.3680043.10.511.3.14336815145959892627830061814418131` |
| Annotation session 0 SeriesInstanceUID | `1.2.826.0.1.3680043.10.511.3.79470360671595439788727812397221468` |
| Annotation session 1 SeriesInstanceUID | `1.2.826.0.1.3680043.10.511.3.80443019300040425367918921699554272` |
| Annotation session 3 SeriesInstanceUID | `1.2.826.0.1.3680043.10.511.3.24193110408419274872952557978659298` |
| Annotation session 4 SeriesInstanceUID | `1.2.826.0.1.3680043.10.511.3.95468493484132104867495199664240499` |
| Monolayer ROI SeriesInstanceUID | `1.2.826.0.1.3680043.10.511.3.86657604656478666358399584064332136` |

The SeriesInstanceUID values are the preferred identifiers for retrieving the
exact image and annotation series; the Patient ID alone may refer to multiple
studies or slides.

## Interactive annotation viewer

Install the optional viewer dependencies:

```powershell
.\.venv\Scripts\python.exe -m uv sync --extra viewer
```

Then open the WSI with its DICOM ANN overlays:

```powershell
.\.venv\Scripts\python.exe annotation_classification\visualize_annotations.py
```

The viewer reads image tiles lazily as you pan and zoom and initially focuses on
the first monolayer ROI. Press `N` to move to the next ROI and `O` to return to
the whole-slide overview. Consensus cell labels and both ROI outlines are
visible initially. Individual annotation sessions are loaded as hidden layers
and can be shown from napari's layer list. Use the mouse wheel to zoom and drag
the canvas to pan. Select an annotation layer and enable its text control to
display the cell-type labels. Pass `--wsi` and `--annotations` to view a
different DICOM WSI directory and ANN file or directory. DICOM ANN files contain
vector coordinates rather than image pixels and should not be opened as image
layers directly.

To overlay the quality-passing predicted boxes from a pipeline run as thick
black rectangles, pass its cells CSV:

```powershell
.\.venv\Scripts\python.exe annotation_classification\visualize_annotations.py `
    --cells-csv outputs\wsi2sc\MS_cells.csv
```

New CSV files contain level-0 `x_min`, `y_min`, `x_max`, and `y_max` columns. For
YOLO these are the model's original variable-size boxes. Older center-only CSV
files remain supported: their crop size is read from the adjacent
`MS_profile.json`, or can be supplied explicitly with `--crop-size 192`.

## YOLO11n training, preview, and quality by annotated region

The fine-tuned single-class cell detector is stored at
`outputs/yolo11n/hoefener_cell_detector_best.pt`. Its training split was made
from the external `Hoefener_ROIs` data at slide level; patient
`A6BBC91AE73DD21C0533F735470A9CD0` was excluded before splitting and was not
used for training or validation.

### Prepare the training dataset

Obtain the `Hoefener_ROIs` directory from the external
`MarrLab/test_hemato_smears` dataset. The directory must contain
`roi_manifest.csv` and the image/label paths referenced by that manifest. Build
the local YOLO dataset with:

```powershell
.\.venv\Scripts\python.exe outputs\yolo11n\prepare_hoefener_dataset.py `
    --source "C:\path\to\Hoefener_ROIs" `
    --output "outputs\yolo11n\hoefener_dataset" `
    --validation-fraction 0.2 `
    --seed 42
```

The preparation script:

- removes every ROI belonging to the evaluation patient shown above;
- splits by slide ID rather than ROI, preventing ROIs from the same slide from
  appearing in both training and validation;
- converts all source classes to the single `cell` class; and
- writes `dataset.yaml`, `split_manifest.csv`, and
  `preparation_summary.json` alongside the `images` and `labels` directories.

With the source snapshot used for the checked-in model, the resulting split had
90 training slides (179 ROI images and 20,789 boxes) and 22 validation slides
(44 ROI images and 4,111 boxes). Two ROIs from the evaluation patient were
excluded.

### Train the detector

Run Ultralytics YOLO from the repository root. The following command reproduces
the settings recorded for the current checkpoint:

```powershell
.\.venv\Scripts\yolo.exe detect train `
    model=yolo11n.pt `
    data=outputs/yolo11n/hoefener_dataset/dataset.yaml `
    epochs=100 batch=8 imgsz=640 `
    device=0 workers=4 `
    optimizer=AdamW lr0=0.001 weight_decay=0.0005 `
    seed=42 deterministic=True single_cls=True `
    degrees=180 translate=0.1 scale=0.3 flipud=0.5 fliplr=0.5 `
    mosaic=0.5 close_mosaic=10 `
    patience=25 save_period=10 `
    project=outputs/yolo11n/training name=hoefener_cell_detector
```

Use `device=cpu` if CUDA is unavailable. Ultralytics writes the loss and metric
history, diagnostic plots, periodic checkpoints, and `weights/best.pt` to the
run directory printed at startup. In the current run this directory is
`runs/detect/outputs/yolo11n/training/hoefener_cell_detector/`. Copy the selected
checkpoint to the stable inference location:

```powershell
Copy-Item `
    "runs\detect\outputs\yolo11n\training\hoefener_cell_detector\weights\best.pt" `
    "outputs\yolo11n\hoefener_cell_detector_best.pt"
```

`results.csv` and `results.png` in the run directory show the training and
validation curves; the `Box*.png` and confusion-matrix images provide the
additional validation diagnostics.

### Run inference

Generate the DICOM cell-box CSV with the fine-tuned checkpoint and the wsi2sc
brightness filter using the active `SETTINGS` object:

```powershell
.\.venv\Scripts\python.exe annotation_classification\yolo11n_produce_csv.py
```

Change paths, device, confidence, and model parameters in
`annotation_classification/settings.py` before running it.

### Run the YOLO-to-MIL entry

The MIL entry runs the same YOLO producer and then validates and loads the
generated cell CSV into typed Python dictionaries for the downstream MIL
stage:

```powershell
.\.venv\Scripts\python.exe -m MIL_pipeline.run_full_pipeline
```

Set `quality_pass_only=True` in `SETTINGS` to load only accepted cells. The
callable `run_full_pipeline()` returns both the generated CSV path and the
loaded rows.
Shared default paths, generated artifact locations, and YOLO/crop parameters
are defined in `annotation_classification/settings.py`.

### Preview the detections

Open the whole-slide image, DICOM annotations, monolayer ROIs, and the
quality-passing YOLO boxes together in the napari viewer:

```powershell
.\.venv\Scripts\python.exe annotation_classification\visualize_annotations.py `
    --cells-csv "outputs\yolo11n\MS_cells.csv"
```

The YOLO boxes appear as thick black rectangles. Use the layer list to toggle
the predictions, consensus annotations, individual annotation sessions, and
ROI outlines. Press `N` to cycle through ROIs and `O` to return to the
whole-slide overview. The viewer reads tiles lazily, so it does not load the
complete WSI into memory.

### Evaluate by annotated region

After generating `outputs/yolo11n/MS_cells.csv`, evaluate the YOLO11n
predictions independently for every ROI in every cell-annotation DICOM file:

```powershell
$annDir = Resolve-Path "_data\bonemarrowwsi_pediatricleukemia\A6BBC91AE73DD21C0533F735470A9CD0\ANN"
$roiFile = (Get-ChildItem -LiteralPath $annDir -Filter "*Monolayer*.dcm" | Select-Object -First 1).FullName

.\.venv\Scripts\python.exe -m annotation_classification.benchmarking.quality_pipeline `
    --predictions "outputs\yolo11n\MS_cells.csv" `
    --rois "$roiFile" `
    --annotations "$annDir" `
    --output "outputs\yolo11n\iou_quality_by_region.csv"
```

Passing the ANN directory to `--annotations` makes the pipeline visit all cell
annotation files and emit one CSV row per annotation source and ROI ID. The
monolayer ROI-definition DICOM is excluded automatically.

## Code quality

The setup procedure installs the development tools into `.venv`. To synchronize
them again, run:

```powershell
py -m uv sync --locked
```

Run the same checks used in CI:

```powershell
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
```

Apply safe lint fixes and formatting:

```powershell
.\.venv\Scripts\python.exe -m ruff check --fix .
.\.venv\Scripts\python.exe -m ruff format .
```

### Git hooks

The hook configuration is stored in `.pre-commit-config.yaml`, but Git hooks
themselves are local and are not included when cloning the repository. After a
fresh clone and `py -m uv sync --locked`, register the hooks once:

```powershell
.\.venv\Scripts\python.exe -m pre_commit install
```

Verify the installation by running every hook against the repository:

```powershell
.\.venv\Scripts\python.exe -m pre_commit run --all-files
```

The hooks now run automatically on `git commit`. They fix lint issues and format
staged Python files. If a hook changes a file, review it, stage it again with
`git add`, and repeat the commit. To remove the local hooks, run:

```powershell
.\.venv\Scripts\python.exe -m pre_commit uninstall
```

GitHub Actions independently checks every push and pull request without modifying
files.
