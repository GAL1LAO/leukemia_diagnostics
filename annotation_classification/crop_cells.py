from pathlib import Path
from typing import Any

from wsi2sc.config import config_from_dict
from wsi2sc.pipeline import run_pipeline

REPO_ROOT = Path(__file__).resolve().parents[1]
DICOM_IMAGE_DIR = (
    REPO_ROOT
    / "_data"
    / "bonemarrowwsi_pediatricleukemia"
    / "A6BBC91AE73DD21C0533F735470A9CD0"
    / "MS"
)


def load_config(input_path: Path) -> dict[str, Any]:
    """Load the configuration for the crop_cells pipeline."""
    # In a real implementation, this function would load a configuration file
    # from the input_path. For this example, we return the predefined config.
    config = {
        "data": {
            "input_path": str(input_path),
            "input_format": "dicom",
            "mode": "single",
        },
        "monolayer_filter": {"type": "brightness", "enabled": True},
        "detection": {
            "model": "nca",
            "target_mpp": 0.97,
            "device": "auto",
        },
        "cell_processing": {
            "patch_size": 192,
            "quality": {"enabled": True, "threshold": 0.5},
            "features": {"enabled": False},
        },
        "output": {
            "dir": str(REPO_ROOT / "outputs" / "wsi2sc"),
            "skip_existing": False,
        },
    }
    return config


def run_crop_cells_pipeline(input_path: Path) -> None:
    """Run the crop_cells pipeline with the given configuration."""
    config = load_config(input_path)
    # Load the configuration
    cfg = config_from_dict(config)

    # Run the pipeline
    return run_pipeline(cfg)


if __name__ == "__main__":
    run_crop_cells_pipeline(DICOM_IMAGE_DIR)
    print(f"Saved outputs to {REPO_ROOT / 'outputs' / 'wsi2sc'}")
