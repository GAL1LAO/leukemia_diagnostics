# Cell feature extraction

Cell type classifier on top of frozen **DinoBloom** embeddings, trained on the
consensus bounding boxes of the PedsLeukBM dataset
(*BoneMarrowWSI-PediatricLeukemia* on NCI Imaging Data Commons).

```
consensus ANN (boxes + labels)
        │
        ▼
crops (one PNG per cell, read locally or streamed from IDC)
        │
        ▼
DinoBloom (frozen)  ──►  embedding per cell   = features for MIL / clustering
        │
        ▼
logistic regression ──►  probability vector per cell
```

The model is the feature extractor: the embedding is the feature vector, the
classifier on top adds the cell type probabilities. Nothing of the backbone is
trained, so a laptop is enough for DinoBloom-S.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .\.venv\Scripts\activate
pip install -r requirements-feature-extraction.txt
```

## Data

The full collection has 246 patients and about 2.4 TB of slides, but only 114
patients have consensus cell labels and all annotations together are a few MB.
Slides therefore do not need to be downloaded: `crops` streams only the tiles
around each cell from the public IDC bucket (no account needed).

| | size |
|---|---|
| consensus ANN, 114 patients | ~3.5 MB |
| all ANN incl. single sessions | ~17 MB |
| one slide (level 0) | ~5 GB |
| all slides | ~2.4 TB |

## Run

All commands from the repository root. Outputs go to
`outputs/feature_extraction/` (gitignored).

```bash
# 0. optional: overview of the collection
python -m feature_extraction.idc_data list

# 1. consensus annotations of all patients (~3.5 MB into _data/)
python -m feature_extraction.idc_data download-annotations

# 2. parse them into one table (one row per cell)
python -m feature_extraction.annotations --data-dir _data

# 3. crops: local slides are used if present, everything else is streamed
python -m feature_extraction.crops --workers 8

# 4. DinoBloom-S embeddings (weights from the authors' Zenodo record)
python -m feature_extraction.embed --size s

# 5. classifier, 5-fold CV grouped by patient
python -m feature_extraction.train --embeddings dinobloom-s --model logreg

# 6. per-patient bags (embeddings + probabilities) for the MIL model
python -m feature_extraction.predict --run dinobloom-s_logreg \
    --embeddings outputs/feature_extraction/embeddings/dinobloom-s.npz
```

### Quick test with patient A only (local Zenodo files)

```bash
python -m feature_extraction.annotations --data-dir Data \
    --patient A6BBC91AE73DD21C0533F735470A9CD0
python -m feature_extraction.crops --data-dir Data --source local
python -m feature_extraction.embed --size s
python -m feature_extraction.train --embeddings dinobloom-s
```

With one patient the split falls back to a split over cells (the script warns).
That is fine to check that everything runs, but the scores are not meaningful.

## Choices and why

- **Consensus labels only.** Single-annotator sessions are useful later for
  inter-rater agreement (`--kind session`), not for training.
- **Non-cell boxes are excluded** (artifact, damaged cell, technically unfit,
  no consensus, platelets, ...), see `NON_CELL_LABELS` in `config.py`.
- **Rare classes** (< `--min-count` cells, default 10) are dropped or merged
  into `other` with `--rare other`. There are 49 label classes in total.
- **Crop size.** At least 256 px of level 0 (≈ 28 µm at 0.11 µm/px), larger
  for big cells, then resized to 224 px. A fixed physical size keeps cell size
  information.
- **Split by patient** (`StratifiedGroupKFold`), otherwise cells of the same
  slide leak between train and test.
- **Metrics**: balanced accuracy and macro F1, because the classes are very
  imbalanced (segmented neutrophils vs. rare precursors).

## DinoBloom weights

| backend | source |
|---|---|
| `zenodo` (default) | original weights of Koch et al., Zenodo record 10908163, linked from github.com/marrlab/DinoBloom, loaded into DINOv2 from torch.hub |
| `hf` | same weights, mirrored by the authors on Hugging Face (`MarrLab/DinoBloom`) |
| `timm` | community conversion `hf-hub:1aurent/vit_*_patch14_224.dinobloom` |
| `random` | untrained network, only for testing the pipeline |

Sizes: `s` 384-d (22M), `b` 768-d (86M), `l` 1024-d (304M), `g` 1536-d (1.1B).

## Ideas for the bonus features

- `--pooling cls+mean` in `embed` (class token + mean patch token)
- kNN or MLP head (`--model knn|mlp`) as comparison
- simple morphometry per crop (box size, nucleus/cytoplasm ratio)
- UMAP of the embeddings coloured by label / patient to look for batch effects
