"""Shared paths and constants for the feature extraction pipeline."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Where downloaded DICOM files go (gitignored, see README.md).
DATA_DIR = REPO_ROOT / "_data"

# Everything this pipeline produces (gitignored).
OUTPUT_DIR = REPO_ROOT / "outputs" / "feature_extraction"

IDC_COLLECTION_ID = "bonemarrowwsi_pediatricleukemia"

# Annotation groups that are not a white blood cell type. They are kept in the
# parsed annotation table but excluded from classifier training by default.
NON_CELL_LABELS = frozenset(
    {
        "artifact",
        "damaged_cell",
        "technically_unfit",
        "no_consensus_found",
        "smudge_cell",
        "neutrophil_extracellular_trap",
        "phagocytosis",
        "thrombocyte_aggregate",
        "giant_platelet",
        "thrombocyte",
        "erythrocyte",
        "spicule",  # marrow particle, boxes up to 20000 px
    }
)

# Boxes larger than this (level-0 px, ~110 µm) are not single cells and are skipped.
MAX_BOX_SIDE = 1000

# Patient used for the first experiments (see project notes).
PATIENT_A = "A6BBC91AE73DD21C0533F735470A9CD0"
