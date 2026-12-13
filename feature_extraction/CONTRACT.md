# Cell feature extraction: interface contract

Version **1.0** (`feature_extraction.api.CONTRACT_VERSION`)

This file fixes what the cell feature extraction subsystem takes in and what it
hands over. It is the agreement between our part (crops → DinoBloom embeddings →
cell type probabilities) and every consumer: the MIL diagnosis model,
evaluation, and the visualisation notebooks.

Consumers import from `feature_extraction.api` only. Nothing else inside
`feature_extraction/` is public, so the implementation stays free to change
(other backbone, other classifier, other dataset) as long as this file holds.

## Input

One `pandas.DataFrame`, one row per cell. Required columns:

| column       | dtype | meaning                                             |
|--------------|-------|-----------------------------------------------------|
| `cell_id`    | str   | unique over the whole table, stable across runs      |
| `patient_id` | str   | groups cells into bags                               |
| `crop_path`  | str   | readable image file containing one single cell       |

Any other column is carried along and ignored. This is deliberately the lowest
common denominator: the same table comes out of the annotation pipeline
(`crops.csv`) and out of the cell detector, so both work without changes here.

Guarantees we check before doing any work (`api.validate_input`):

- all required columns present, no missing values
- `cell_id` unique
- every `crop_path` exists (skip with `check_files=False` for a dry run)

Violations raise, they are never silently dropped. A silently shrinking dataset
is the failure mode that costs the most time to find.

## Output

`dict[patient_id] -> CellFeatures`, one bag per patient.

| field            | type / shape      | meaning                                  |
|------------------|-------------------|------------------------------------------|
| `patient_id`     | str               | the bag's patient                        |
| `cell_ids`       | list[str], len N  | defines the row order of the arrays      |
| `embeddings`     | (N, D) float32    | frozen DinoBloom features                |
| `probabilities`  | (N, C) float32    | cell type probabilities, rows sum to 1   |
| `classes`        | list[str], len C  | column names of `probabilities`          |
| `provenance`     | dict              | how this bag was produced, see below     |

### Invariants

1. `embeddings[i]`, `probabilities[i]` and `cell_ids[i]` describe the same cell.
   Consumers rely on the index position inside one bag, never on sort order.
2. Every input cell appears in exactly one bag. Nothing is lost, nothing is
   duplicated.
3. `classes` is identical across all bags of one run and travels with the data,
   so a consumer never has to guess what column 3 means.
4. `float32`, no `NaN`, no `inf`. Probability rows sum to 1 ± 1e-4.
5. A class the classifier never saw gets a probability column of zeros rather
   than being dropped, so `C` stays constant.

`api.validate_output` checks 1, 2, 4, 5 on every bag before it is returned, and
again when bags are read back from disk. If it raises, the bug is ours.

### Why the probability vector is in the output at all

The probability vector is a deterministic function of the embedding, so it adds
no information for the MIL model. It is there for debugging and interpretation:
it is the only part of our output a human can read, and
`CellFeatures.differential()` turns it into the predicted cell differential,
which a haematologist can compare against their own count.

### `probability_source` — read this before using the probabilities

| value           | when to use it                                              |
|-----------------|-------------------------------------------------------------|
| `"out_of_fold"` | for cells that were part of the classifier's training run    |
| `"model"`       | only for cells the classifier has never seen                 |

`"model"` on training cells produces in-sample probabilities: the classifier has
memorised those exact cells, the vector looks better than it is, and the MIL
model downstream inherits that optimism with no way to correct for it later.
The value used is always recorded in `provenance["probability_source"]`, so a
consumer can tell which it got.

## On disk

`save_bags(features, out_dir)` writes

```
<out_dir>/
    <patient_id>.npz       cell_id, embeddings, probabilities, classes
    manifest.json          contract version, patients, n_cells, classes,
                           embedding_dim, provenance
```

`load_bags(out_dir)` reads it back and validates it. It refuses a directory
written under a different major contract version instead of guessing.

`manifest.json` is the "input and output recorded" part: every run states which
embedding model, which classifier run, which probability source and how many
cells it produced, so a result can be traced back months later.

## Versioning

- **minor** bump (1.0 → 1.1): something is added and old consumers still work
  (a new field, a new optional argument).
- **major** bump (1.x → 2.0): anything that breaks a consumer — a renamed or
  removed field, changed row semantics, a different normalisation of the
  probabilities.

`load_bags` compares major versions and refuses a mismatch.

## The nested dictionary

`as_nested_dict(features)` returns the shape agreed in the team meeting:

```python
{patient_id: {cell_id: {"embedding": (D,), "probabilities": (C,)}}}
```

It is a **view for inspection**, not the training format. It holds one small
array object per cell, so on 25 000 cells it costs far more memory and is much
slower to slice than the matrix it was built from. Train on
`CellFeatures.embeddings`, which is one contiguous `(N, D)` block.

## Usage

```python
import pandas as pd
from feature_extraction.api import (
    default_classifier,
    default_embedder,
    extract_features,
    save_bags,
)

cells = pd.read_csv("outputs/feature_extraction/crops.csv")
oof = pd.read_csv(
    "outputs/feature_extraction/models/dinobloom-s_logreg/oof_probabilities.csv"
)

features = extract_features(
    cells,
    embedder=default_embedder(size="s"),
    classifier=default_classifier("dinobloom-s_logreg"),
    probability_source="out_of_fold",  # these cells were in training
    out_of_fold=oof,
    provenance={"embedding_model": "dinobloom-s", "classifier": "logreg"},
)

save_bags(features, "outputs/feature_extraction/bags/dinobloom-s_logreg")
```

For cells coming from the detector, which the classifier has never seen, drop
`probability_source` and `out_of_fold` and point `--crops` at the detector's
table. Nothing else changes.

## Appendix: HTTP endpoint

If "API call" is meant literally as a service rather than a Python call, it is a
thin wrapper over the same function — the contract above does not change:

```python
# feature_extraction/serve.py
from fastapi import FastAPI
from pydantic import BaseModel

from .api import default_classifier, default_embedder, extract_features

app = FastAPI()
EMBEDDER = default_embedder(size="s")
CLASSIFIER = default_classifier("dinobloom-s_logreg")


class Request(BaseModel):
    cells: list[dict]  # cell_id, patient_id, crop_path


@app.post("/features")
def features(request: Request) -> dict:
    import pandas as pd

    bags = extract_features(
        pd.DataFrame(request.cells), embedder=EMBEDDER, classifier=CLASSIFIER
    )
    return {
        p: {
            "cell_ids": b.cell_ids,
            "embeddings": b.embeddings.tolist(),
            "probabilities": b.probabilities.tolist(),
            "classes": b.classes,
        }
        for p, b in bags.items()
    }
```

JSON is a poor transport for float32 matrices (roughly 10x the bytes), so for
anything beyond a demo the endpoint should return a path to an `.npz` instead of
inline arrays.
