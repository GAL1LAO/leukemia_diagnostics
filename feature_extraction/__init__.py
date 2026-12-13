"""Cell feature extraction: crops -> DinoBloom embeddings -> cell type probabilities.

Consumers import from :mod:`feature_extraction.api` and from nowhere else in
this package. ``CONTRACT.md`` next to this file is the format they can rely on.
"""

from .api import (
    CONTRACT_VERSION,
    CellFeatures,
    default_classifier,
    default_embedder,
    extract_features,
    load_bags,
    save_bags,
    stored_embedder,
    validate_input,
    validate_output,
)

__all__ = [
    "CONTRACT_VERSION",
    "CellFeatures",
    "default_classifier",
    "default_embedder",
    "extract_features",
    "load_bags",
    "save_bags",
    "stored_embedder",
    "validate_input",
    "validate_output",
]
