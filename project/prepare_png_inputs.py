"""Prepare PNG inputs and metadata for API baseline from one LIDC series.

This script is intentionally separate from api_baseline.py so conversion and
inference are decoupled.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pydicom

from src.dataset_builder import build_nodule_records_with_qc


def default_series_dir() -> Path:
    return (
        Path(__file__).resolve().parent.parent
        / "LIDC"
        / "manifest-1600709154662"
        / "LIDC-IDRI"
        / "LIDC-IDRI-0001"
        / "01-01-2000-NA-NA-30178"
        / "3000566.000000-NA-03192"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare PNG files for API baseline")
    parser.add_argument("--series-dir", type=str, default=str(default_series_dir()))
    parser.add_argument("--max-samples", type=int, default=10)
    parser.add_argument(
        "--window-mode",
        type=str,
        default="from_dicom",
        choices=["fixed", "from_dicom"],
        help="Use fixed window or read per-slice WindowCenter/WindowWidth from DICOM.",
    )
    parser.add_argument("--window-center", type=float, default=-600.0)
    parser.add_argument("--window-width", type=float, default=1500.0)
    parser.add_argument("--max-image-side", type=int, default=768)
    parser.add_argument(
        "--only-single-nodule-slices",
        action="store_true",
        help="Keep only slices that contain exactly one unique annotated nodule instance.",
    )
    parser.add_argument("--output-png-dir", type=str, default="./output_vis/api_input_png")
    parser.add_argument("--save-json", type=str, default="./output_vis/api_input_png/prepared_inputs.json")
    return parser


def apply_window_hu(pixel_array: np.ndarray, center: float, width: float) -> np.ndarray:
    min_hu = center - width / 2.0
    max_hu = center + width / 2.0
    clipped = np.clip(pixel_array, min_hu, max_hu)
    normalized = (clipped - min_hu) / max(1e-6, max_hu - min_hu)
    return (normalized * 255.0).astype(np.uint8)


def _first_float(value: object, default: float) -> float:
    if value is None:
        return default
    if isinstance(value, (list, tuple)):
        if not value:
            return default
        value = value[0]
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def resolve_window_from_dicom(
    dcm_path: str,
    fallback_center: float,
    fallback_width: float,
) -> Tuple[float, float]:
    ds = pydicom.dcmread(dcm_path, stop_before_pixels=True)
    center = _first_float(getattr(ds, "WindowCenter", None), fallback_center)
    width = _first_float(getattr(ds, "WindowWidth", None), fallback_width)
    if width <= 1e-6:
        width = fallback_width
    return center, width


def _downsample_to_max_side(image: np.ndarray, max_side: int) -> np.ndarray:
    h, w = image.shape[:2]
    if max_side <= 0 or max(h, w) <= max_side:
        return image

    scale = max_side / float(max(h, w))
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))

    y_idx = np.linspace(0, h - 1, new_h).astype(np.int32)
    x_idx = np.linspace(0, w - 1, new_w).astype(np.int32)
    return image[np.ix_(y_idx, x_idx)]


def dicom_to_png_file(
    dcm_path: str,
    window_center: float,
    window_width: float,
    max_image_side: int,
    output_png_path: Path,
) -> Path:
    ds = pydicom.dcmread(dcm_path)
    arr = ds.pixel_array.astype(np.float32)

    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    hu = arr * slope + intercept

    img = apply_window_hu(hu, center=window_center, width=window_width)
    img = _downsample_to_max_side(img, max_side=max_image_side)

    output_png_path.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(str(output_png_path), img, cmap="gray", format="png")
    return output_png_path


def filter_single_nodule_slices(records: List[Dict]) -> List[Dict]:
    image_to_nodule_keys: Dict[str, set] = defaultdict(set)
    for row in records:
        image_path = str(row.get("image_path", ""))
        nodule_key = (
            row.get("session_index"),
            row.get("reader_id"),
            row.get("nodule_id"),
        )
        image_to_nodule_keys[image_path].add(nodule_key)

    single_nodule_paths = {
        image_path
        for image_path, nodule_keys in image_to_nodule_keys.items()
        if len(nodule_keys) == 1
    }
    return [row for row in records if str(row.get("image_path", "")) in single_nodule_paths]


def main() -> None:
    args = build_parser().parse_args()

    records, warnings, qc = build_nodule_records_with_qc(
        series_dir=args.series_dir,
        tolerance_mm=0.5,
        diameter_method="max_distance",
    )
    source_records = records
    if args.only_single_nodule_slices:
        source_records = filter_single_nodule_slices(source_records)
    selected = source_records[: max(0, args.max_samples)]

    output_png_dir = Path(args.output_png_dir)
    output_png_dir.mkdir(parents=True, exist_ok=True)

    prepared: List[Dict] = []
    total = len(selected)
    print(f"[prepare] selected samples: {total}")
    if args.only_single_nodule_slices:
        print(f"[prepare] single-nodule filter: {len(source_records)} / {len(records)} kept")

    for idx, row in enumerate(selected, start=1):
        dcm_path = row["image_path"]

        if args.window_mode == "from_dicom":
            window_center, window_width = resolve_window_from_dicom(
                dcm_path=dcm_path,
                fallback_center=args.window_center,
                fallback_width=args.window_width,
            )
        else:
            window_center, window_width = args.window_center, args.window_width

        dcm_name = Path(dcm_path).stem
        png_path = output_png_dir / f"sample_{idx:04d}_{dcm_name}.png"
        png_path = dicom_to_png_file(
            dcm_path=dcm_path,
            window_center=window_center,
            window_width=window_width,
            max_image_side=args.max_image_side,
            output_png_path=png_path,
        )

        prepared.append(
            {
                "index": idx,
                "image_path": dcm_path,
                "input_png_path": str(png_path),
                "gt_diameter_mm": row["diameter_mm"],
                "pixel_spacing": row.get("pixel_spacing", [1.0, 1.0]),
                "match_method": row.get("match_method"),
                "window_center": window_center,
                "window_width": window_width,
            }
        )
        print(f"[prepare] {idx}/{total} -> {png_path}")

    output = {
        "config": {
            "series_dir": str(args.series_dir),
            "max_samples": args.max_samples,
            "only_single_nodule_slices": args.only_single_nodule_slices,
            "records_before_filter": len(records),
            "records_after_filter": len(source_records),
            "window_mode": args.window_mode,
            "window_center": args.window_center,
            "window_width": args.window_width,
            "max_image_side": args.max_image_side,
            "output_png_dir": str(output_png_dir),
        },
        "qc": qc,
        "warnings": warnings,
        "records": prepared,
    }

    save_json = Path(args.save_json)
    save_json.parent.mkdir(parents=True, exist_ok=True)
    save_json.write_text(json.dumps(output, ensure_ascii=True, indent=2), encoding="utf-8")

    print(f"[prepare] saved metadata: {save_json}")
    print(f"[prepare] done: {len(prepared)} samples")


if __name__ == "__main__":
    main()
