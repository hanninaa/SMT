"""Export slice-level samples from ct_lung_series.json.

One row per nodule using the selected max_slice.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export slice-level max-slice dataset")
    parser.add_argument(
        "--input-json",
        type=str,
        default="./output_vis/ct_lung_dataset/ct_lung_series.json",
        help="Path to ct_lung_series.json",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default="./output_vis/ct_lung_dataset/slice_level_maxslice.csv",
        help="Output CSV path",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default="./output_vis/ct_lung_dataset/slice_level_maxslice.json",
        help="Output JSON path",
    )
    parser.add_argument(
        "--first-reader-per-series",
        action="store_true",
        help="Keep only the first encountered reader_id per series",
    )
    return parser


def _safe_float(value):
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def main() -> None:
    args = build_parser().parse_args()

    input_path = Path(args.input_json).resolve()
    output_csv = Path(args.output_csv).resolve()
    output_json = Path(args.output_json).resolve()

    if not input_path.exists():
        raise FileNotFoundError(f"Input json not found: {input_path}")

    series_items = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(series_items, list):
        raise ValueError("Input JSON must be a list")

    rows: List[Dict] = []

    for series in series_items:
        patient_id = series.get("patient_id")
        study_id = series.get("study_id")
        series_id = series.get("series_id")
        series_dir = series.get("series_dir")
        series_uid = series.get("series_instance_uid")

        xml_clean = series.get("xml_clean") or {}
        chosen_reader_id = None
        if args.first_reader_per_series:
            for nodule in xml_clean.get("nodule_annotations") or []:
                reader_id = nodule.get("reader_id")
                if reader_id not in (None, ""):
                    chosen_reader_id = reader_id
                    break

        for nodule in xml_clean.get("nodule_annotations") or []:
            if not nodule.get("is_usable_nodule", False):
                continue

            if args.first_reader_per_series and nodule.get("reader_id") != chosen_reader_id:
                continue

            max_slice = nodule.get("max_slice") or {}
            image_sop_uid = max_slice.get("image_sop_uid")
            if not image_sop_uid:
                continue

            diameter_mm = _safe_float(max_slice.get("diameter_mm_maxchord"))
            if diameter_mm is None:
                continue

            pixel_spacing = max_slice.get("pixel_spacing")
            row_spacing = None
            col_spacing = None
            if isinstance(pixel_spacing, list) and len(pixel_spacing) >= 2:
                row_spacing = _safe_float(pixel_spacing[0])
                col_spacing = _safe_float(pixel_spacing[1])

            rows.append(
                {
                    "patient_id": patient_id,
                    "study_id": study_id,
                    "series_id": series_id,
                    "series_instance_uid": series_uid,
                    "series_dir": series_dir,
                    "reader_id": nodule.get("reader_id"),
                    "nodule_id": nodule.get("nodule_id"),
                    "session_index": nodule.get("session_index"),
                    "image_sop_uid": image_sop_uid,
                    "image_z_position": _safe_float(max_slice.get("image_z_position")),
                    "roi_index": max_slice.get("roi_index"),
                    "diameter_px_maxchord": _safe_float(max_slice.get("diameter_px_maxchord")),
                    "diameter_mm_maxchord": diameter_mm,
                    "row_spacing_mm": row_spacing,
                    "col_spacing_mm": col_spacing,
                    "selection_metric": max_slice.get("selection_metric"),
                }
            )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)

    if rows:
        with output_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    else:
        output_csv.write_text("", encoding="utf-8")

    output_json.write_text(json.dumps(rows, indent=2, ensure_ascii=True), encoding="utf-8")

    print("=== Slice-level max-slice export done ===")
    print(f"input_json: {input_path}")
    print(f"rows: {len(rows)}")
    print(f"output_csv: {output_csv}")
    print(f"output_json: {output_json}")


if __name__ == "__main__":
    main()
