#!/usr/bin/env python3
"""Run legacy two-step baseline pipeline.

Steps:
0) (optional) create_ct_lung_dataset.py to build ct_lung_series.json from raw LIDC
1) export_slice_level_maxslice.py (from ct_lung_series.json)
2) export_baseline_input_from_slice_level.py (to baseline_input.csv + PNG)
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run legacy two-step baseline pipeline")
    parser.add_argument(
        "--input-json",
        type=str,
        default=None,
        help="Existing ct_lung_series.json; if omitted and file missing, script auto-generates it",
    )
    parser.add_argument(
        "--dataset-root",
        type=str,
        default="./LIDC/manifest-1600709154662/LIDC-IDRI",
        help="Raw LIDC root used when auto-generating ct_lung_series.json",
    )
    parser.add_argument(
        "--xml-root",
        type=str,
        default=None,
        help="Optional XML root used by create_ct_lung_dataset.py for UID-based XML matching",
    )
    parser.add_argument(
        "--ct-output-dir",
        type=str,
        default="./output_vis/ct_lung_dataset",
        help="Output directory for generated ct_lung_series manifests",
    )
    parser.add_argument(
        "--allow-no-xml",
        action="store_true",
        help="Pass through to create_ct_lung_dataset.py",
    )
    parser.add_argument(
        "--single-reader",
        action="store_true",
        help="Pass through to create_ct_lung_dataset.py",
    )
    parser.add_argument(
        "--reader-index",
        type=int,
        default=1,
        help="1-based reader index used only with --single-reader",
    )
    parser.add_argument(
        "--slice-csv",
        type=str,
        default="./output_vis/ct_lung_dataset/slice_level_maxslice.csv",
        help="Intermediate slice-level CSV output",
    )
    parser.add_argument(
        "--slice-json",
        type=str,
        default="./output_vis/ct_lung_dataset/slice_level_maxslice.json",
        help="Intermediate slice-level JSON output",
    )
    parser.add_argument(
        "--first-reader-per-series",
        action="store_true",
        help="Keep only the first reader_id per series when exporting max-slice rows",
    )
    parser.add_argument(
        "--output-png-dir",
        type=str,
        default="./output_vis/baseline_png",
        help="Output baseline PNG directory",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default="./output_vis/ct_lung_dataset/baseline_input.csv",
        help="Final baseline_input.csv path",
    )
    parser.add_argument(
        "--window-mode",
        type=str,
        choices=("fixed", "from_dicom"),
        default="fixed",
        help="Windowing mode for PNG export",
    )
    parser.add_argument("--window-center", type=float, default=-600.0)
    parser.add_argument("--window-width", type=float, default=1500.0)
    parser.add_argument("--max-image-side", type=int, default=768)
    parser.add_argument("--strict", action="store_true")
    return parser


def _run(command: list[str], cwd: Path) -> None:
    print("[run]", " ".join(command), flush=True)
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    subprocess.run(command, cwd=str(cwd), check=True, env=env)


def main() -> None:
    args = build_parser().parse_args()
    project_root = Path(__file__).resolve().parents[1]
    python_exe = sys.executable

    print("[start] legacy clean pipeline", flush=True)
    print(f"[start] project_root={project_root}", flush=True)
    print(f"[start] dataset_root={Path(args.dataset_root).resolve()}", flush=True)
    if args.xml_root:
        print(f"[start] xml_root={Path(args.xml_root).resolve()}", flush=True)

    ct_output_dir = Path(args.ct_output_dir)
    if ct_output_dir.is_absolute():
        resolved_ct_output_dir = ct_output_dir
    else:
        resolved_ct_output_dir = project_root / ct_output_dir

    if args.input_json:
        input_json = Path(args.input_json)
        if not input_json.is_absolute():
            input_json = project_root / input_json
    else:
        input_json = resolved_ct_output_dir / "ct_lung_series.json"

    if not input_json.exists():
        dataset_root = Path(args.dataset_root)
        if not dataset_root.is_absolute():
            dataset_root = project_root / dataset_root

        step0 = [
            python_exe,
            "-u",
            str(project_root / "create_ct_lung_dataset.py"),
            "--dataset-root",
            str(dataset_root),
            "--output-dir",
            str(resolved_ct_output_dir),
        ]
        if args.xml_root:
            xml_root = Path(args.xml_root)
            if not xml_root.is_absolute():
                xml_root = project_root / xml_root
            step0.extend(["--xml-root", str(xml_root)])
        if args.allow_no_xml:
            step0.append("--allow-no-xml")
        if args.single_reader:
            step0.extend(["--single-reader", "--reader-index", str(args.reader_index)])

        print("[stage-0] ct_lung_series.json missing, generating dataset manifest...", flush=True)
        _run(step0, cwd=project_root)
    else:
        print(f"[stage-0] skip generation, found existing input json: {input_json}", flush=True)

    if not input_json.exists():
        raise FileNotFoundError(f"ct_lung_series.json not found after generation: {input_json}")

    step1 = [
        python_exe,
        "-u",
        str(project_root / "export_slice_level_maxslice.py"),
        "--input-json",
        str(input_json),
        "--output-csv",
        str(args.slice_csv),
        "--output-json",
        str(args.slice_json),
    ]

    if args.first_reader_per_series:
        step1.append("--first-reader-per-series")

    step2 = [
        python_exe,
        "-u",
        str(project_root / "export_baseline_input_from_slice_level.py"),
        "--input-csv",
        str(args.slice_csv),
        "--output-png-dir",
        str(args.output_png_dir),
        "--output-csv",
        str(args.output_csv),
        "--window-mode",
        str(args.window_mode),
        "--max-image-side",
        str(args.max_image_side),
    ]

    if args.window_mode == "fixed":
        step2.extend(["--window-center", str(args.window_center), "--window-width", str(args.window_width)])

    if args.strict:
        step2.append("--strict")

    print("[stage-1] exporting slice-level max-slice csv/json...", flush=True)
    _run(step1, cwd=project_root)
    print("[stage-2] exporting png + baseline_input.csv...", flush=True)
    _run(step2, cwd=project_root)

    print("[done] legacy pipeline completed", flush=True)
    print(f"[done] slice csv: {Path(args.slice_csv).resolve()}")
    print(f"[done] baseline csv: {Path(args.output_csv).resolve()}")
    print(f"[done] png dir: {Path(args.output_png_dir).resolve()}")


if __name__ == "__main__":
    main()
