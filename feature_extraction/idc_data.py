"""Query and download the PedsLeukBM data from NCI Imaging Data Commons (IDC).

The full collection is ~2.4 TB of slides but only ~17 MB of annotations, so the
default workflow downloads the annotations only and streams the image regions
that are needed (see ``crops.py``).

Examples::

    # overview table of all series (writes outputs/feature_extraction/idc_series.csv)
    python -m feature_extraction.idc_data list

    # consensus bounding boxes of all patients (a few MB)
    python -m feature_extraction.idc_data download-annotations

    # same, plus the five single-annotator sessions
    python -m feature_extraction.idc_data download-annotations --sessions

    # full slides of 2 patients (several GB each, check with --dry-run first)
    python -m feature_extraction.idc_data download-slides --patients 2 --dry-run
"""

from __future__ import annotations

import argparse

import pandas as pd

from .config import DATA_DIR, IDC_COLLECTION_ID, OUTPUT_DIR


def get_client():
    from idc_index import IDCClient

    return IDCClient.client()


def series_table(client=None) -> pd.DataFrame:
    """One row per DICOM series of the collection."""
    client = client or get_client()
    return client.sql_query(
        f"""
        SELECT PatientID, StudyInstanceUID, SeriesInstanceUID, Modality,
               SeriesDescription, series_size_MB, aws_bucket, crdc_series_uuid
        FROM index
        WHERE collection_id = '{IDC_COLLECTION_ID}'
        ORDER BY PatientID, Modality, SeriesDescription
        """
    )


def slide_instance_table(client=None) -> pd.DataFrame:
    """One row per SM instance with its size and cloud location.

    Every slide is a pyramid: several instances per series, the level-0
    (full resolution) instance is the one with the largest pixel matrix.
    """
    client = client or get_client()
    client.fetch_index("sm_instance_index")
    client.fetch_index("sm_index")
    query = f"""
        SELECT i.PatientID, i.SeriesInstanceUID, s.SOPInstanceUID,
               s.TotalPixelMatrixColumns, s.TotalPixelMatrixRows,
               s.PixelSpacing_0, s.instance_size, s.crdc_instance_uuid,
               i.crdc_series_uuid, i.aws_bucket,
               m.admittingDiagnosis_CodeMeaning AS diagnosis
        FROM index i
        JOIN sm_instance_index s ON i.SeriesInstanceUID = s.SeriesInstanceUID
        LEFT JOIN sm_index m ON i.SeriesInstanceUID = m.SeriesInstanceUID
        WHERE i.collection_id = '{IDC_COLLECTION_ID}'
    """
    df = client.sql_query(query)
    df["gcs_url"] = (
        "gs://"
        + df.aws_bucket
        + "/"
        + df.crdc_series_uuid
        + "/"
        + df.crdc_instance_uuid
        + ".dcm"
    )
    df["s3_url"] = df.gcs_url.str.replace("gs://", "s3://", n=1)
    return df


def diagnosis_group(diagnosis: str) -> str:
    """Map the detailed IDC diagnosis to ALL / AML / CML / other."""
    d = str(diagnosis).lower()
    if "mixed phenotype" in d:
        return "MPAL"
    if "lymphoblastic" in d:
        return "ALL"
    if "chronic" in d and "myeloid" in d:
        return "CML"
    aml_words = ("myeloid", "monocytic", "promyelocytic", "myelomonocytic")
    if "acute" in d and any(w in d for w in aml_words):
        return "AML"
    return "other"


def labelled_patients(client=None) -> pd.DataFrame:
    """Patients with consensus cell labels, with their diagnosis."""
    client = client or get_client()
    series = series_table(client)
    labelled = series[series.SeriesDescription.map(is_consensus)].PatientID.unique()
    slides = slide_instance_table(client)
    dx = slides.groupby("PatientID").diagnosis.first()
    df = pd.DataFrame({"PatientID": sorted(labelled)})
    df["diagnosis"] = df.PatientID.map(dx)
    df["group"] = df.diagnosis.map(diagnosis_group)
    return df


def is_consensus(description: str) -> bool:
    return "consensus" in str(description).lower()


def is_session(description: str) -> bool:
    return "session" in str(description).lower()


def cmd_list(args) -> None:
    client = get_client()
    df = series_table(client)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUTPUT_DIR / "idc_series.csv"
    df.to_csv(out, index=False)
    print(f"{df.PatientID.nunique()} patients, {len(df)} series -> {out}")
    print(df.groupby("Modality").series_size_MB.agg(["count", "sum"]).round(1))
    print(df.SeriesDescription.value_counts().to_string())

    slides = slide_instance_table(client)
    out = OUTPUT_DIR / "idc_slide_instances.csv"
    slides.to_csv(out, index=False)
    print(f"slide instances -> {out}")


def cmd_download_annotations(args) -> None:
    client = get_client()
    df = series_table(client)
    keep = df.Modality.eq("ANN") & df.SeriesDescription.map(is_consensus)
    if args.sessions:
        keep |= df.Modality.eq("ANN") & df.SeriesDescription.map(is_session)
    if args.patient:
        keep &= df.PatientID.isin(args.patient)
    sel = df[keep]
    print(
        f"Downloading {len(sel)} annotation series of {sel.PatientID.nunique()} "
        f"patients ({sel.series_size_MB.sum():.1f} MB) to {args.out}"
    )
    client.download_from_selection(
        seriesInstanceUID=sel.SeriesInstanceUID.tolist(),
        downloadDir=str(args.out),
        dry_run=args.dry_run,
    )


def cmd_download_slides(args) -> None:
    client = get_client()
    df = series_table(client)
    sm = df[df.Modality.eq("SM")]
    if args.patient:
        sm = sm[sm.PatientID.isin(args.patient)]
    else:
        # only patients that have consensus labels are useful for training
        labelled = df[df.SeriesDescription.map(is_consensus)].PatientID.unique()
        sm = sm[sm.PatientID.isin(labelled)].head(args.patients)
    print(
        f"{len(sm)} slides, {sm.series_size_MB.sum() / 1024:.1f} GB "
        f"({'dry run' if args.dry_run else 'downloading'})"
    )
    client.download_from_selection(
        seriesInstanceUID=sm.SeriesInstanceUID.tolist(),
        downloadDir=str(args.out),
        dry_run=args.dry_run,
    )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("list", help="write overview tables of the collection")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("download-annotations", help="download ANN series")
    p.add_argument("--sessions", action="store_true", help="also single sessions")
    p.add_argument("--patient", nargs="*", help="restrict to these PatientIDs")
    p.add_argument("--out", default=DATA_DIR)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_download_annotations)

    p = sub.add_parser("download-slides", help="download full WSIs (large!)")
    p.add_argument("--patients", type=int, default=1, help="number of patients")
    p.add_argument("--patient", nargs="*", help="explicit PatientIDs")
    p.add_argument("--out", default=DATA_DIR)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_download_slides)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
