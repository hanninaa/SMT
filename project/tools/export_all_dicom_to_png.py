#!/usr/bin/env python3
"""Export all .dcm files under a dataset root to PNGs in a mirrored output dir.

Usage: export_all_dicom_to_png.py --dataset-root /path/to/lidc_idri --output-dir /out/dir --jobs 8
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Optional

import numpy as np
import pydicom
from PIL import Image
from pydicom.multival import MultiValue
import concurrent.futures
import hashlib

# reuse legacy png preparation helpers when available
try:
    from prepare_png_inputs import resolve_window_from_dicom as legacy_resolve_window, dicom_to_png_file as legacy_dicom_to_png_file
except Exception:
    legacy_resolve_window = None
    legacy_dicom_to_png_file = None


def build_parser():
    p = argparse.ArgumentParser(description="Export all DICOM files to PNG")
    p.add_argument("--dataset-root", type=str, required=True)
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--max-image-side", type=int, default=768)
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 1) - 1))
    p.add_argument("--max-files", type=int, default=0, help="If >0, process only the first N DICOM files (for benchmarking)")
    p.add_argument("--fallback-center", type=float, default=-600.0)
    p.add_argument("--fallback-width", type=float, default=1500.0)
    p.add_argument("--flat-output", action="store_true", help="Write PNGs into a flat directory with indexed filenames similar to the legacy exporter")
    p.add_argument("--use-matplotlib", action="store_true", help="Use matplotlib.imsave to write PNGs (more like legacy output).")
    return p


def _first_numeric(value) -> Optional[float]:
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
    except Exception:
        return None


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


def _resolve_window_from_dicom(ds) -> Optional[tuple[float, float]]:
    center = _first_numeric(getattr(ds, "WindowCenter", None))
    width = _first_numeric(getattr(ds, "WindowWidth", None))
    if center is None or width is None or width <= 0:
        return None
    return center, width


def _process_one(dcm_path: Path, dataset_root: Path, out_root: Path, max_side: int, fallback_center: float, fallback_width: float) -> tuple[str, str]:
    try:
        # Prefer using the project's prepare_png_inputs helpers to match legacy behavior
        if legacy_dicom_to_png_file is not None:
            # compute window from dicom (legacy helper) or fallback
            if legacy_resolve_window is not None:
                resolved = legacy_resolve_window(str(dcm_path), fallback_center, fallback_width)
                if resolved is None:
                    window_center, window_width = fallback_center, fallback_width
                else:
                    window_center, window_width = resolved
            else:
                window_center, window_width = fallback_center, fallback_width

            # If flat output is not requested, mirror the directory structure
            rel = dcm_path.relative_to(dataset_root)
            if out_root is not None:
                png_path = out_root / rel.with_suffix(".png")
            else:
                png_path = Path(".") / rel.with_suffix(".png")

            png_path.parent.mkdir(parents=True, exist_ok=True)
            # call legacy writer (uses matplotlib.imsave)
            legacy_dicom_to_png_file(str(dcm_path), window_center, window_width, max_side, png_path)
            return str(dcm_path), str(png_path)

        # fallback implementation if legacy helper not available
        ds = pydicom.dcmread(str(dcm_path))
        arr = ds.pixel_array.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        hu = arr * slope + intercept

        resolved = _resolve_window_from_dicom(ds)
        if resolved is None:
            center, width = fallback_center, fallback_width
        else:
            center, width = resolved

        img = _apply_window_hu(hu, center=center, width=width)
        img = _downsample_to_max_side(img, max_side=max_side)

        # mirror directory structure relative to dataset_root
        rel = dcm_path.relative_to(dataset_root)
        png_path = out_root / rel.with_suffix(".png")
        png_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(img).save(str(png_path), format="PNG")
        return str(dcm_path), str(png_path)
    except Exception as e:
        return str(dcm_path), f"ERROR:{e}"


def main():
    args = build_parser().parse_args()
    dataset_root = Path(args.dataset_root)
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    dcm_files = list(dataset_root.rglob("*.dcm"))
    if args.max_files and args.max_files > 0:
        dcm_files = dcm_files[: args.max_files]
    print(f"Found {len(dcm_files)} DICOM files")

    jobs = int(args.jobs)
    print(f"Using jobs={jobs}")

    mapping_out = out_root / "mapping.csv"
    with mapping_out.open("w", encoding="utf-8") as mf:
        mf.write("dcm_path,png_path\n")

    # prepare flat output naming if requested
    use_flat = bool(args.flat_output)
    use_matplotlib = bool(args.use_matplotlib)
    setattr(export_all_dicom_to_png, "_use_matplotlib", use_matplotlib)

    def worker(p):
        return _process_one(p, dataset_root, out_root, args.max_image_side, args.fallback_center, args.fallback_width)

    # process with optional flat naming
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as exe:
        if use_flat:
            for idx, (dcm_path, png_path) in enumerate(exe.map(worker, dcm_files), start=1):
                # override png_path to flat name
                rel_hash = hashlib.md5(str(dcm_path).encode("utf-8")).hexdigest()[:8]
                fname = f"{idx:05d}_{rel_hash}.png"
                flat_path = out_root / fname
                try:
                    # move/rename generated png to flat path
                    Path(png_path).replace(flat_path)
                    png_path = str(flat_path)
                except Exception:
                    # if original png not created (error), ensure parent dir and try to write directly
                    pass
                with mapping_out.open("a", encoding="utf-8") as mf:
                    mf.write(f"{dcm_path},{png_path}\n")
        else:
            for dcm_path, png_path in exe.map(worker, dcm_files):
                with mapping_out.open("a", encoding="utf-8") as mf:
                    mf.write(f"{dcm_path},{png_path}\n")


if __name__ == "__main__":
    main()
