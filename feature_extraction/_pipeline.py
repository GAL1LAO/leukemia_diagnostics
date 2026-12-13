"""Bridge from the public API to the pipeline modules.

The pipeline modules live in ``annotation_classification/`` and import each
other by plain module name (``from cell_labels import ...``). That is what
makes them runnable as ``python annotation_classification/embed_cells.py`` and
importable in a notebook after a single ``sys.path`` line. The public API
should not repeat that line in every function that needs one of them, and it
must not import torch at import time, so the lookup lives here and happens on
first use.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parents[1] / "annotation_classification"


def load(name: str):
    """Import a pipeline module, putting its directory on ``sys.path`` once."""
    directory = str(PIPELINE_DIR)
    if directory not in sys.path:
        sys.path.insert(0, directory)
    return importlib.import_module(name)
