"""Open the level-0 image of a slide, either from disk or streamed from IDC.

Reading uses highdicom's lazy frame retrieval: only the 1024x1024 tiles that
overlap a requested region are read, so a 5 GB slide never has to be loaded.
For remote slides this means only a few hundred kB per cell are transferred.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import highdicom as hd
import numpy as np
import pandas as pd
import pydicom


def index_local_slides(data_dir: str | Path) -> pd.DataFrame:
    """Table of all local SM instances (one row per pyramid level)."""
    rows = []
    for path in sorted(Path(data_dir).rglob("*.dcm")):
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True, force=True)
        except Exception:  # noqa: BLE001
            continue
        if str(ds.get("Modality", "")) != "SM":
            continue
        rows.append(
            {
                "patient_id": str(ds.get("PatientID", "")),
                "sop_uid": str(ds.SOPInstanceUID),
                "image_type": "\\".join(ds.get("ImageType", [])),
                "columns": int(ds.get("TotalPixelMatrixColumns", ds.Columns)),
                "rows": int(ds.get("TotalPixelMatrixRows", ds.Rows)),
                "path": str(path),
            }
        )
    return pd.DataFrame(rows)


def level0(slides: pd.DataFrame, patient_col: str, width_col: str) -> pd.DataFrame:
    """Keep the largest (full resolution) instance per patient."""
    return slides.sort_values(width_col).groupby(patient_col).tail(1)


class SlideReader:
    """Read RGB regions in level-0 pixel coordinates."""

    def __init__(self, image: hd.Image):
        self.image = image
        self.rows = int(image.TotalPixelMatrixRows)
        self.columns = int(image.TotalPixelMatrixColumns)

    def read_region(self, x0: int, y0: int, size: int) -> np.ndarray:
        """Square region with top-left ``(x0, y0)``; padded white at the edges."""
        out = np.full((size, size, 3), 255, dtype=np.uint8)
        cx0, cy0 = max(x0, 0), max(y0, 0)
        cx1, cy1 = min(x0 + size, self.columns), min(y0 + size, self.rows)
        if cx1 <= cx0 or cy1 <= cy0:
            return out
        region = self.image.get_total_pixel_matrix(
            row_start=cy0,
            row_end=cy1,
            column_start=cx0,
            column_end=cx1,
            dtype=np.uint8,
            as_indices=True,
        )
        out[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0] = region[..., :3]
        return out


@contextmanager
def open_local(path: str | Path):
    yield SlideReader(hd.imread(str(path), lazy_frame_retrieval=True))


@contextmanager
def open_remote(url: str, chunk_size: int = 1_000_000):
    """Stream a slide from the public IDC buckets (``gs://`` or ``s3://``).

    No account or credentials are needed.
    """
    if url.startswith("gs://"):
        from google.cloud import storage

        bucket_name, blob_name = url[len("gs://") :].split("/", 1)
        client = storage.Client.create_anonymous_client()
        blob = client.bucket(bucket_name).blob(blob_name)
        with blob.open(mode="rb", chunk_size=chunk_size) as reader:
            yield SlideReader(hd.imread(reader, lazy_frame_retrieval=True))
    elif url.startswith("s3://"):
        import s3fs

        fs = s3fs.S3FileSystem(anon=True)
        with fs.open(url, mode="rb", block_size=chunk_size) as reader:
            yield SlideReader(hd.imread(reader, lazy_frame_retrieval=True))
    else:
        raise ValueError(f"unsupported url {url!r}")
