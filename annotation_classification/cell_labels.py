"""The cell type vocabulary, shared by both annotation sources.

Kept in a module of its own so that the two loaders cannot drift apart on what
counts as a cell, and so that the ROI path does not have to import pydicom to
find out.
"""

from __future__ import annotations

# Labels that are not one countable cell and cannot be a classification
# target. Everything else in the annotation vocabulary is.
NON_CELL_LABELS = {
    "artifact",
    "damaged_cell",
    "giant_platelet",
    "mitosis",
    "neutrophil_extracellular_trap",
    "no_consensus_found",
    "phagocytosis",
    "smudge_cell",
    "technically_unfit",
    "thrombocyte_aggregate",
}


# Lineage each cell type belongs to. For display only - grouping classes is
# exactly what the classifier must not do, and nothing outside plotting code
# should import this. Thirty eight colours in one scatter is thirty eight
# colours nobody can read; nine lineages can be read at a glance, and the
# question a projection answers is whether the features put a lineage
# together, not whether they separate band from segmented.
LINEAGE = {
    "lymphocytic_blast": "blast",
    "myelocytic_blast": "blast",
    "monocytic_blast": "blast",
    "unknown_blast": "blast",
    "promyelocyte": "neutrophilic",
    "neutrophilic_myelocyte": "neutrophilic",
    "neutrophilic_metamyelocyte": "neutrophilic",
    "neutrophilic_band": "neutrophilic",
    "segmented_neutrophil": "neutrophilic",
    "degranulated_neutrophilic_myelocyte": "neutrophilic",
    "degranulated_neutrophilic_metamyelocyte": "neutrophilic",
    "eosinophilic_myelocyte": "eosinophilic",
    "eosinophilic_metamyelocyte": "eosinophilic",
    "eosinophilic_band": "eosinophilic",
    "segmented_eosinophil": "eosinophilic",
    "basophilic_myelocyte": "basophilic",
    "basophilic_metamyelocyte": "basophilic",
    "basophilic_band": "basophilic",
    "segmented_basophil": "basophilic",
    "proerythroblast": "erythroid",
    "basophilic_erythroblast": "erythroid",
    "polychromatic_erythroblast": "erythroid",
    "orthochromatic_erythroblast": "erythroid",
    "erythrocyte": "erythroid",
    "lymphocyte": "lymphoid",
    "prolymphocyte": "lymphoid",
    "lymphoidocyte": "lymphoid",
    "lymphoid_precursor_cell": "lymphoid",
    "plasma_cell": "lymphoid",
    "monocyte": "monocytic",
    "promonocyte": "monocytic",
    "macrophage": "monocytic",
    "megakaryocyte": "megakaryocytic",
    "promegakaryocyte": "megakaryocytic",
    "micromegakaryocyte": "megakaryocytic",
    "thrombocyte": "megakaryocytic",
    "myeloid_precursor_cell": "precursor",
    "pseudo_gaucher_cell": "other",
}

# The neutrophil maturation series, in biological order. A continuous
# morphological process, so a projection that works should lay it out as a
# path rather than as five unrelated blobs.
NEUTROPHIL_SERIES = [
    "promyelocyte",
    "neutrophilic_myelocyte",
    "neutrophilic_metamyelocyte",
    "neutrophilic_band",
    "segmented_neutrophil",
]
