#!/usr/bin/env python3
"""Ablation ② (sequencing): fixed pipeline WITH zoom refinement.

Sequence: BiomedParse -> SAM2 -> zoom_for_measurement -> SAM2 (re-segment the
upscaled ROI) -> Feret. Isolates what the zoom-refinement step adds over the
plain BiomedParse->SAM2->measure pipeline (R0), especially for small nodules
whose native-resolution mask is only a few pixels wide.

Reuses the first SAM2 mask already saved by the FixedPipeline (R0) run. When
zoom is not applicable (empty/fragmented/too-large mask, per the tool's own
rules) the sample falls back to the R0 measurement — i.e. no refinement.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from toolkit.measurement_tool import MeasurementTool  # noqa: E402
from toolkit.sam2_tool import SAM2Tool  # noqa: E402
from toolkit.zoom_in_measurement_tool import ZoomForMeasurementTool  # noqa: E402

_BBOX_RE = __import__("re").compile(r'largest_nodule_bbox"\s*:\s*\[([^\]]+)\]')


def _parse_bbox(text: str) -> Optional[list[float]]:
    m = _BBOX_RE.search(text or "")
    return [float(x) for x in m.group(1).split(",")] if m else None


def _mask_bbox(npz_path: str) -> Optional[list[int]]:
    arrs = np.load(npz_path)
    m = arrs["masks"]
    if m.ndim == 3:
        m = m[0]
    ys, xs = np.where(m > 0)
    if xs.size == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def _final_text(bbox, mm) -> str:
    payload = {}
    if bbox is not None:
        payload["largest_nodule_bbox"] = [int(round(v)) for v in bbox]
    if mm is not None:
        payload["diameter_mm"] = round(float(mm), 2)
    return "```json\n" + json.dumps(payload, ensure_ascii=False, indent=2) + "\n```"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--r0-jsonl", type=Path, required=True)
    ap.add_argument("--npz-dir", type=Path, required=True)
    ap.add_argument("--input-csv", type=Path, required=True)
    ap.add_argument("--output-jsonl", type=Path, required=True)
    ap.add_argument("--zoom-npz-dir", type=Path, default=None)
    args = ap.parse_args()

    zoom_npz_dir = args.zoom_npz_dir or args.output_jsonl.parent / "zoom_npz"
    zoom_npz_dir.mkdir(parents=True, exist_ok=True)

    spacing: dict[int, list[float]] = {}
    with args.input_csv.open() as f:
        for i, row in enumerate(csv.DictReader(f)):
            try:
                spacing[i] = [float(row["row_spacing_mm"]), float(row["col_spacing_mm"])]
            except Exception:
                spacing[i] = [1.0, 1.0]

    meas = MeasurementTool({})
    sam2 = SAM2Tool({})
    zoom = ZoomForMeasurementTool({})
    zoom.work_dir = str(zoom_npz_dir)

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    n_refined = n_fallback = n_skip = 0

    with args.output_jsonl.open("w", encoding="utf-8") as fout:
        for line in args.r0_jsonl.open():
            r = json.loads(line)
            idx = r["sample_index"]
            sp = spacing.get(idx, [1.0, 1.0])
            bbox = _parse_bbox(r.get("assistant_final_text", ""))
            mask1 = args.npz_dir / f"sam2_{idx:05d}.npz"

            r0_mm = None  # R0 measurement on mask1 (fallback)
            refined_mm = None
            status = "skip"

            if r.get("status") == "ok" and mask1.exists():
                try:
                    r0_mm = json.loads(meas.call(json.dumps(
                        {"npz_path": str(mask1), "pixel_spacing": sp}))).get("feret_diameter_mm")
                except Exception:
                    r0_mm = None

                image_path = r.get("image_path")
                try:
                    zres = json.loads(zoom.call(json.dumps({
                        "image_path": image_path, "mask_npz_path": str(mask1),
                        "pixel_spacing": sp})))
                except Exception as exc:
                    zres = {"error": str(exc)}

                if zres.get("zoomed_image_path") and not zres.get("error"):
                    zimg = zres["zoomed_image_path"]
                    zmask = zres["zoomed_mask_path"]
                    new_sp = zres["new_pixel_spacing"]
                    zbbox = _mask_bbox(zmask)
                    if zbbox is not None:
                        sam_npz = str(zoom_npz_dir / f"resam2_{idx:05d}.npz")
                        try:
                            sres = json.loads(sam2.call(json.dumps({
                                "image_path": zimg, "bbox": zbbox,
                                "save_npz_path": sam_npz})))
                            if sres.get("npz_path"):
                                refined_mm = json.loads(meas.call(json.dumps({
                                    "npz_path": sres["npz_path"],
                                    "pixel_spacing": new_sp}))).get("feret_diameter_mm")
                        except Exception:
                            refined_mm = None

            if refined_mm is not None:
                mm = refined_mm; status = "refined"; n_refined += 1
            elif r0_mm is not None:
                mm = r0_mm; status = "fallback_r0"; n_fallback += 1
            else:
                mm = None; status = "no_measure"; n_skip += 1

            final_text = _final_text(bbox, mm)
            out = {
                "sample_index": idx,
                "assistant_final_text": final_text,
                "tool_trace": [{"step": 1, "tool": "biomedparse", "role": "function"},
                               {"step": 2, "tool": "SAM2", "role": "function"},
                               {"step": 3, "tool": "zoom_for_measurement", "role": "function"},
                               {"step": 4, "tool": "SAM2", "role": "function"},
                               {"step": 5, "tool": "measurement", "role": "function"}],
                "final_messages": [
                    {"role": "function", "name": "measurement",
                     "content": json.dumps({"ok": mm is not None,
                                            "feret_diameter_mm": mm,
                                            # `bbox` is the key extract_tool_final_bbox reads;
                                            # keep largest_nodule_bbox too for text-based tools.
                                            "bbox": bbox,
                                            "largest_nodule_bbox": bbox}, ensure_ascii=False)},
                    {"role": "assistant", "content": final_text, "name": None},
                ],
                "controller": "zoom_refine",
                "zoom_status": status,
                "error": None,
            }
            fout.write(json.dumps(out, ensure_ascii=False) + "\n")

    print(f"Done. refined={n_refined} fallback_r0={n_fallback} no_measure={n_skip} "
          f"output={args.output_jsonl}")


if __name__ == "__main__":
    main()