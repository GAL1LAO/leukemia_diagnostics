# Cell feature extraction

Our part of the pipeline. It turns annotated cells into the input of the MIL
diagnosis model: a frozen embedding and a cell type probability vector per
cell, grouped into one bag per patient.

```
annotations  ->  crops  ->  DinoBloom embeddings  ->  cell type probabilities
   (ROI/DICOM)    192 px        768 numbers, frozen      38 classes, sums to 1
```

The implementation lives in `annotation_classification/`, the interface in
this directory. Consumers import from `feature_extraction.api` and read
[`CONTRACT.md`](CONTRACT.md); nothing downstream should import anything else
from here, so the backbone, the classifier and the dataset can all change
without breaking anyone.

## Why DinoBloom is frozen

DinoBloom is a vision transformer trained by self-supervision on about 380,000
single cell images from blood and bone marrow smears. We do not train it and we
do not fine-tune it: it is a fixed function from a cell image to 768 numbers.
Those numbers are the features, and only the classifier on top of them is
fitted. With this many labelled cells, fitting a classifier on good
pre-computed features is the method that the data supports; training an image
model is not.

## Running it

Data is not in the repository. The ROI export goes under
`_data/hoefener_rois/`, the DICOM slides under
`_data/bonemarrowwsi_pediatricleukemia/` (identifiers in the top-level
README).

```bash
python -m pip install -r requirements-feature-extraction.txt
```

| Step | ROI path (Hoefener) | DICOM path (PedsLeukBM) |
| --- | --- | --- |
| 1. read annotations | `load_roi_annotations.py` | `load_annotations.py` |
| 2. cut crops | `extract_roi_crops.py` | `extract_cell_crops.py` |
| 3. embed | `embed_cells.py` | same |
| 4. fit and score | `cell_classifier.py` | same |
| 5. save a model | `save_model.py` | same |

Both paths produce the same table - `patient_id`, `cell_id`, `label`, bounding
box, `is_cell` - so everything after step 1 is shared. The notebooks run the
whole thing with the reasoning written next to each step:

| Notebook | What it does |
| --- | --- |
| `02_cell_feature_extraction.ipynb` | annotations, crops, embeddings |
| `02b_embedding_space.ipynb` | what the embedding space looks like before any classifier |
| `03_cell_classifier.ipynb` | cross validation on the whole cohort |
| `03_cell_classifier_50_patients.ipynb` | the same on a subset, to see how the scores move with cohort size |

None of that has to be run to use the classifier. The model fitted on the
whole cohort is in `models/dinobloom-B_logreg/` and is part of the repository:
`default_classifier("dinobloom-B_logreg")` loads it, and predicting cells the
model has never seen needs nothing else. The steps above are for changing the
data or the method, not for using the result.

Then write the bags the next part reads:

```bash
python feature_extraction/make_bags.py
```

That reuses the embeddings already on disk, so it needs no GPU and does not
import torch.

## Where it stands

113 patients, 18,413 annotated cells, 38 cell types. Cross-validated with
`StratifiedGroupKFold` over patients: no patient is in training and test at the
same time.

| | |
| --- | --- |
| accuracy | 0.697 |
| balanced accuracy | 0.428 |
| chance (balanced) | 0.030 |
| classes scored | 33 of 38 |
| per-patient balanced accuracy | median 0.51, range 0.24 - 0.87 |

Balanced accuracy is the number to read, not accuracy. The classes are heavily
imbalanced - answering `lymphocytic_blast` to everything already scores about
0.3 accuracy - so a change that raises accuracy while lowering balanced
accuracy has made the model worse for diagnosis, not better.

Five classes have too few patients to be held out and are trained on but not
scored; they are listed as such rather than merged away, because merging would
bake today's data shortage into the pipeline.

The split is by patient on purpose. Splitting cells of one slide measures how
well the model recognises cell types on that slide, where every fold has seen
the same scanner, stain batch and operator - an upper bound, not a result. The
per-patient spread above is what that costs and what it buys: the model is
genuinely better on some slides than on others, and now we can see it.

## Reading the probabilities

Which probabilities you may use depends on whether the cell was in the training
run. For annotated cells, use the out-of-fold vectors from the cross
validation - the fitted model has seen those cells and its predictions on them
look better than they are. `probability_source` in the API makes the choice
explicit and `make_bags.py` defaults to the honest one. See the
`probability_source` section of `CONTRACT.md`.

## Open ends

- `detector_input.py` turns detector output into the API input table. It needs
  `annotation_classification/geometry_serialization.py` from the detection
  branch at runtime; the tests stub it, so they pass without it.
- `oof_probabilities.csv` has to be written from the cross validation notebook
  before `make_bags.py --source out-of-fold` can run. The fitted model in
  `models/` covers the other direction - cells the model has never seen - and
  needs nothing extra.
- The DICOM path covers one patient so far; everything above is the ROI cohort.
