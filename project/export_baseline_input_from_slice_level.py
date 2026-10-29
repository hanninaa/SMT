"""Export baseline training inputs from slice_level_maxslice.csv.

Pipeline:
1) Read slice-level CSV (1 nodule -> 1 max slice per row)
2) Resolve each row's image_sop_uid to a DICOM path in series_dir
3) Convert DICOM to PNG using fixed window parameters
4) Write baseline_input.csv for model training
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from collections import defaultdict
import concurrent.futures
import os
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image
import numpy as np
import pydicom
from pydicom.multival import MultiValue


def _render_progress(prefix: str, current: int, total: int, width: int = 30, suffix: str = "") -> None:
    if total <= 0:
        print(f"[{prefix}] {current}", flush=True)
        return

    safe_current = min(max(current, 0), total)
    ratio = safe_current / float(total)
    filled = int(round(width * ratio))
    bar = "#" * filled + "-" * (width - filled)
    suffix_text = f" {suffix}" if suffix else ""
    line = f"\r[{prefix}] |{bar}| {safe_current}/{total} ({ratio * 100:6.2f}%){suffix_text}"
    if safe_current >= total:
        print(line, flush=True)
    else:
        print(line, end="", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export PNG files and baseline_input.csv from slice_level_maxslice.csv"
    )
    parser.add_argument(
        "--input-csv",
        type=str,
        default="./output_vis/ct_lung_dataset/slice_level_maxslice.csv",
        help="Path to slice_level_maxslice.csv",
    )
    parser.add_argument(
        "--output-png-dir",
        type=str,
        default="./output_vis/baseline_png",
        help="Directory to save exported PNG files",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default="./output_vis/ct_lung_dataset/baseline_input.csv",
        help="Output CSV path for baseline model input",
    )
    parser.add_argument(
        "--window-mode",
        type=str,
        choices=("fixed", "from_dicom"),
        default="fixed",
        help="Windowing mode: fixed center/width or from DICOM tags",
    )
    parser.add_argument(
        "--window-center",
        type=float,
        default=-600.0,
        help="Fixed window center used when --window-mode fixed",
    )
    parser.add_argument(
        "--window-width",
        type=float,
        default=1500.0,
        help="Fixed window width used when --window-mode fixed",
    )
    parser.add_argument(
        "--max-image-side",
        type=int,
        default=768,
        help="Downsample max side to this value; <=0 means no resize",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=max(1, (os.cpu_count() or 1) - 1),
        help="Number of worker threads to use for I/O and conversion",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if any row cannot resolve SOP UID to DICOM",
    )
    return parser


def _safe_name(text: str) -> str:
    keep = []
    for ch in str(text):
        if ch.isalnum() or ch in ("-", "_"):
            keep.append(ch)
        else:
            keep.append("_")
    out = "".join(keep)
    while "__" in out:
        out = out.replace("__", "_")
    return out.strip("_") or "na"


def _hash_short(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:8]


def _to_float(value: str, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _apply_window_hu(pixel_array: np.ndarray, center: float, width: float) -> np.ndarray:
    min_hu = center - width / 2.0
    max_hu = center + width / 2.0
    clipped = np.clip(pixel_array, min_hu, max_hu)
    normalized = (clipped - min_hu) / max(1e-6, max_hu - min_hu)
    return (normalized * 255.0).astype(np.uint8)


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


def _dicom_to_png(
    dcm_path: Path,
    png_path: Path,
    window_center: float,
    window_width: float,
    max_image_side: int,
) -> None:
    ds = pydicom.dcmread(str(dcm_path))
    arr = ds.pixel_array.astype(np.float32)

    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    hu = arr * slope + intercept

    img = _apply_window_hu(hu, center=window_center, width=window_width)
    img = _downsample_to_max_side(img, max_side=max_image_side)

    png_path.parent.mkdir(parents=True, exist_ok=True)
    # Use PIL for faster, lower-overhead PNG writing than matplotlib
    pil_img = Image.fromarray(img)
    pil_img.save(str(png_path), format="PNG")


def _first_numeric(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, MultiValue):
        if len(value) == 0:
            return None
        value = value[0]
    if isinstance(value, (list, tuple)):
        if not value:
            return None
        value = value[0]
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _resolve_window_from_dicom(dcm_path: Path) -> tuple[float, float] | None:
    try:
        ds = pydicom.dcmread(str(dcm_path), stop_before_pixels=True)
    except Exception:
        return None

    center = _first_numeric(getattr(ds, "WindowCenter", None))
    width = _first_numeric(getattr(ds, "WindowWidth", None))
    if center is None or width is None or width <= 0:
        return None
    return center, width


def _as_float_list(value: object) -> list[float] | None:
    if value is None:
        return None
    if isinstance(value, MultiValue):
        seq = list(value)
    elif isinstance(value, (list, tuple)):
        seq = list(value)
    elif isinstance(value, str):
        seq = [part.strip() for part in value.split("\\") if part.strip()]
    else:
        return None

    try:
        return [float(item) for item in seq]
    except (TypeError, ValueError):
        return None


def _infer_display_laterality(ds: pydicom.dataset.FileDataset) -> dict[str, str]:
    iop = _as_float_list(getattr(ds, "ImageOrientationPatient", None))
    if not iop or len(iop) < 6:
        return {
            "image_orientation_patient": "",
            "patient_right_on_image_side": "unknown",
            "patient_left_on_image_side": "unknown",
        }

    row_x = float(iop[0])
    row_y = float(iop[1])
    row_z = float(iop[2])
    iop_str = "\\".join(f"{v:.6f}" for v in (row_x, row_y, row_z, float(iop[3]), float(iop[4]), float(iop[5])))

    # DICOM patient x-axis increases toward patient left.
    # Positive row direction along image columns means moving to the displayed right
    # goes toward patient left, so patient right lies on the displayed left.
    if abs(row_x) < 1e-6:
        right_side = "unknown"
        left_side = "unknown"
    elif row_x > 0:
        right_side = "left"
        left_side = "right"
    else:
        right_side = "right"
        left_side = "left"

    return {
        "image_orientation_patient": iop_str,
        "patient_right_on_image_side": right_side,
        "patient_left_on_image_side": left_side,
    }


def _build_sop_index(series_dir: Path) -> Dict[str, Path]:
    sop_to_path: Dict[str, Path] = {}
    dcm_files = sorted(series_dir.glob("*.dcm"))

    for dcm_path in dcm_files:
        try:
            ds = pydicom.dcmread(str(dcm_path), stop_before_pixels=True)
            sop_uid = str(getattr(ds, "SOPInstanceUID", "")).strip()
            if sop_uid:
                sop_to_path[sop_uid] = dcm_path
        except Exception:
            continue

    return sop_to_path


def _read_rows(csv_path: Path) -> List[Dict[str, str]]:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader)


def main() -> None:
    args = build_parser().parse_args()

    input_csv = Path(args.input_csv)
    output_png_dir = Path(args.output_png_dir)
    output_csv = Path(args.output_csv)

    if not input_csv.exists():
        raise FileNotFoundError(f"input csv not found: {input_csv}")

    rows = _read_rows(input_csv)
    if not rows:
        raise ValueError("input csv has no rows")

    by_series: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_series[str(row.get("series_dir", ""))].append(row)

    print(f"[info] total rows: {len(rows)}")
    print(f"[info] total series: {len(by_series)}")

    series_sop_index: Dict[str, Dict[str, Path]] = {}
    jobs = int(getattr(args, "jobs", max(1, (os.cpu_count() or 1) - 1)))

    def _build_for_series(series_dir_str: str) -> tuple[str, Dict[str, Path]]:
        series_dir = Path(series_dir_str)
        if not series_dir.exists():
            print(f"[warn] missing series_dir: {series_dir}")
            return series_dir_str, {}
        sop_index = _build_sop_index(series_dir)
        return series_dir_str, sop_index

    total_series = len(by_series)
    indexed_count = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as exe:
        futures = {exe.submit(_build_for_series, s): s for s in sorted(by_series.keys())}
        for fut in concurrent.futures.as_completed(futures):
            s, sop_index = fut.result()
            series_sop_index[s] = sop_index
            indexed_count += 1
            _render_progress(
                prefix="sop-index",
                current=indexed_count,
                total=total_series,
            )

    exported_rows: List[Dict[str, str]] = []
    unresolved: List[Tuple[int, str, str]] = []

    jobs = int(getattr(args, "jobs", max(1, (os.cpu_count() or 1) - 1)))

    def _process_one(item: Tuple[int, Dict[str, str]]) -> Tuple[int, Dict[str, str] | None, tuple | None]:
        idx, row = item
        series_dir_str = str(row.get("series_dir", ""))
        sop_uid = str(row.get("image_sop_uid", "")).strip()

        sop_index = series_sop_index.get(series_dir_str, {})
        dcm_path = sop_index.get(sop_uid)

        if dcm_path is None:
            return idx, None, (idx, series_dir_str, sop_uid)

        patient_id = str(row.get("patient_id", ""))
        nodule_id = str(row.get("nodule_id", ""))
        roi_index = str(row.get("roi_index", ""))

        base_name = (
            f"{idx:05d}_"
            f"{_safe_name(patient_id)}_"
            f"{_safe_name(nodule_id)}_"
            f"roi{_safe_name(roi_index)}_"
            f"{_hash_short(sop_uid)}.png"
        )
        png_path = output_png_dir / base_name

        if args.window_mode == "from_dicom":
            resolved_window = _resolve_window_from_dicom(dcm_path)
            if resolved_window is None:
                return idx, None, (idx, series_dir_str, sop_uid)
            window_center, window_width = resolved_window
        else:
            window_center = float(args.window_center)
            window_width = float(args.window_width)

        try:
            _dicom_to_png(
                dcm_path=dcm_path,
                png_path=png_path,
                window_center=window_center,
                window_width=window_width,
                max_image_side=args.max_image_side,
            )
        except Exception:
            return idx, None, (idx, series_dir_str, sop_uid)

        diameter_mm = _to_float(row.get("diameter_mm_maxchord", ""), default=0.0)
        diameter_px = _to_float(row.get("diameter_px_maxchord", ""), default=0.0)
        row_spacing = _to_float(row.get("row_spacing_mm", ""), default=0.0)
        col_spacing = _to_float(row.get("col_spacing_mm", ""), default=0.0)
        try:
            ds_meta = pydicom.dcmread(str(dcm_path), stop_before_pixels=True)
            orientation_meta = _infer_display_laterality(ds_meta)
        except Exception:
            orientation_meta = {
                "image_orientation_patient": "",
                "patient_right_on_image_side": "unknown",
                "patient_left_on_image_side": "unknown",
            }

        exported = {
            "png_path": str(png_path),
            "diameter_mm_maxchord": f"{diameter_mm:.6f}",
            "diameter_px_maxchord": f"{diameter_px:.6f}",
            "patient_id": patient_id,
            "study_id": str(row.get("study_id", "")),
            "series_id": str(row.get("series_id", "")),
            "nodule_id": nodule_id,
            "reader_id": str(row.get("reader_id", "")),
            "session_index": str(row.get("session_index", "")),
            "roi_index": roi_index,
            "image_sop_uid": sop_uid,
            "row_spacing_mm": f"{row_spacing:.6f}",
            "col_spacing_mm": f"{col_spacing:.6f}",
            "dcm_path": str(dcm_path),
            "window_center": f"{window_center:.3f}",
            "window_width": f"{window_width:.3f}",
            "image_orientation_patient": orientation_meta["image_orientation_patient"],
            "patient_right_on_image_side": orientation_meta["patient_right_on_image_side"],
            "patient_left_on_image_side": orientation_meta["patient_left_on_image_side"],
        }
        return idx, exported, None

    # process with ThreadPoolExecutor to avoid heavy pickling of pydicom objects
    items = list(enumerate(rows, start=1))
    total_rows = len(rows)
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as exe:
        for result in exe.map(_process_one, items):
            row_idx, exported, unresolved_item = result
            if exported is None:
                if unresolved_item is not None:
                    unresolved.append(unresolved_item)
                _render_progress(
                    prefix="png-export",
                    current=row_idx,
                    total=total_rows,
                    suffix=f"ok={len(exported_rows)}, unresolved={len(unresolved)}",
                )
                continue
            exported_rows.append(exported)
            _render_progress(
                prefix="png-export",
                current=row_idx,
                total=total_rows,
                suffix=f"ok={len(exported_rows)}, unresolved={len(unresolved)}",
            )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "png_path",
        "diameter_mm_maxchord",
        "diameter_px_maxchord",
        "patient_id",
        "study_id",
        "series_id",
        "nodule_id",
        "reader_id",
        "session_index",
        "roi_index",
        "image_sop_uid",
        "row_spacing_mm",
        "col_spacing_mm",
        "dcm_path",
        "window_center",
        "window_width",
        "image_orientation_patient",
        "patient_right_on_image_side",
        "patient_left_on_image_side",
    ]

    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(exported_rows)

    print(f"[done] exported rows: {len(exported_rows)}")
    print(f"[done] unresolved rows: {len(unresolved)}")
    print(f"[done] baseline input csv: {output_csv}")
    print(f"[done] png dir: {output_png_dir}")

    if unresolved:
        print("[warn] unresolved examples (first 10):")
        for row_idx, series_dir_str, sop_uid in unresolved[:10]:
            print(f"  row={row_idx}, series_dir={series_dir_str}, sop_uid={sop_uid}")

    if args.strict and unresolved:
        raise RuntimeError(f"strict mode: {len(unresolved)} rows could not resolve SOP UID")


if __name__ == "__main__":
    main()
