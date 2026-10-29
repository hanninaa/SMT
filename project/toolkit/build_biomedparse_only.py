#!/usr/bin/env python3
"""Ablation ④: BiomedParse mask -> Feret (NO SAM2).

Isolates what SAM2 refinement adds over BiomedParse's own segmentation mask.
Reuses the biomedparse mask + bbox already saved by the FixedPipeline (R0) run,
runs Feret directly on the BiomedParse mask, and emits an agent_runs-compatible
JSONL that plugs into evaluate_measurement_comparison.py as another agent.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from toolkit.measurement_tool import MeasurementTool  # noqa: E402


def _bp_msg(record: dict) -> Optional[dict]:
    for m in record.get("final_messages") or []:
        if m.get("role") == "function" and m.get("name") == "biomedparse":
            try:
                return json.loads(m["content"])
            except Exception:
                return None
    return None


def _final_text(bbox, mm) -> str:
    if bbox is None and mm is None:
        return "Unable to localize a nodule; declining to measure."
    payload = {}
    if bbox is not None:
        payload["largest_nodule_bbox"] = [int(round(v)) for v in bbox]
    if mm is not None:
        payload["diameter_mm"] = round(float(mm), 2)
    return "```json\n" + json.dumps(payload, ensure_ascii=False, indent=2) + "\n```"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--r0-jsonl", type=Path, required=True)
    ap.add_argument("--input-csv", type=Path, required=True)
    ap.add_argument("--output-jsonl", type=Path, required=True)
    args = ap.parse_args()

    import csv
    spacing: dict[int, list[float]] = {}
    with args.input_csv.open() as f:
        for i, row in enumerate(csv.DictReader(f)):
            try:
                spacing[i] = [float(row["row_spacing_mm"]), float(row["col_spacing_mm"])]
            except Exception:
                spacing[i] = [1.0, 1.0]

    meas = MeasurementTool({})
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    n_ok = n_decl = 0
    with args.output_jsonl.open("w", encoding="utf-8") as fout:
        for line in args.r0_jsonl.open():
            r = json.loads(line)
            idx = r["sample_index"]
            sp = spacing.get(idx, [1.0, 1.0])
            bp = _bp_msg(r) if r.get("status") == "ok" else None
            bbox = bp.get("bbox") if bp else None
            mask_npz = bp.get("mask_npz_path") if bp else None

            mm = None
            meas_result = {"ok": False, "skipped": True}
            if mask_npz and Path(mask_npz).exists():
                try:
                    mr = json.loads(meas.call(json.dumps(
                        {"npz_path": mask_npz, "pixel_spacing": sp})))
                    meas_result = mr
                    mm = mr.get("feret_diameter_mm")
                except Exception as exc:
                    meas_result = {"ok": False, "error": str(exc)}

            final_text = _final_text(bbox, mm)
            msgs = [
                {"role": "assistant", "content": "Calling biomedparse.", "name": None},
                {"role": "function", "name": "biomedparse",
                 "content": json.dumps({"ok": bp is not None, "bbox": bbox,
                                        "mask_npz_path": mask_npz}, ensure_ascii=False)},
                {"role": "assistant", "content": "Calling measurement.", "name": None},
                {"role": "function", "name": "measurement",
                 "content": json.dumps(meas_result, ensure_ascii=False)},
                {"role": "assistant", "content": final_text, "name": None},
            ]
            out = {
                "sample_index": idx,
                "assistant_final_text": final_text,
                "tool_trace": [{"step": 1, "tool": "biomedparse", "role": "function"},
                               {"step": 2, "tool": "measurement", "role": "function"}],
                "final_messages": msgs,
                "controller": "biomedparse_only",
                "error": None,
            }
            fout.write(json.dumps(out, ensure_ascii=False) + "\n")
            if mm is not None:
                n_ok += 1
            else:
                n_decl += 1

    print(f"Done. measured={n_ok} no_measure={n_decl} output={args.output_jsonl}")


if __name__ == "__main__":
    main()
