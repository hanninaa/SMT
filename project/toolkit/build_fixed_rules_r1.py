#!/usr/bin/env python3
"""R1 ablation: fixed order + fixed-rule gates (no MLLM controller).

Post-processes the already-computed FixedPipeline (R0) run by applying the THREE
real gate handlers (roi_plausibility_gate, pixel_spacing_validator,
mask_quality_gate) as deterministic rules on each sample's biomedparse bbox and
SAM2 mask. Rule: if ANY gate returns decision == "reject", the sample abstains
(declines); otherwise the R0 measurement is kept unchanged.

Same tools + same gate code as MMCaliper, but the controller is replaced by a
fixed order and a fixed reject rule. Emits an agent_runs-compatible JSONL so it
plugs into evaluate_measurement_comparison.py as another "agent" run.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from toolkit.measurement_toolbox_mcp import MeasurementToolboxMCP  # noqa: E402

_BBOX_RE = re.compile(r'largest_nodule_bbox"\s*:\s*\[([^\]]+)\]')
_DIAM_RE = re.compile(r'diameter_mm"\s*:\s*([0-9.]+)')


def _parse_bbox(text: str) -> Optional[list[float]]:
    m = _BBOX_RE.search(text or "")
    if not m:
        return None
    try:
        return [float(x) for x in m.group(1).split(",")]
    except ValueError:
        return None


def _parse_diam(text: str) -> Optional[float]:
    m = _DIAM_RE.search(text or "")
    return float(m.group(1)) if m else None


def _spacing_by_index(csv_path: Path) -> dict[int, list[float]]:
    out: dict[int, list[float]] = {}
    with csv_path.open() as f:
        for i, row in enumerate(csv.DictReader(f)):
            try:
                out[i] = [float(row["row_spacing_mm"]), float(row["col_spacing_mm"])]
            except (KeyError, ValueError):
                out[i] = [1.0, 1.0]
    return out


def _decline_text() -> str:
    # Must match evaluate_measurement_comparison's AGENT_DECLINE_RE so the eval
    # counts this as an abstention (it keys off assistant_final_text).
    return "Mask not measurement-ready; I decline to report a diameter."


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--r0-jsonl", type=Path, required=True,
                    help="FixedPipeline (R0) output jsonl")
    ap.add_argument("--npz-dir", type=Path, required=True,
                    help="FixedPipeline SAM2 npz dir (sam2_{idx:05d}.npz)")
    ap.add_argument("--input-csv", type=Path, required=True)
    ap.add_argument("--output-jsonl", type=Path, required=True)
    ap.add_argument("--gates", default="roi_plausibility_gate,pixel_spacing_validator,mask_quality_gate",
                    help="comma-separated subset of gates to apply (for per-gate ablation)")
    args = ap.parse_args()
    active_gates = {g.strip() for g in args.gates.split(",") if g.strip()}

    spacing = _spacing_by_index(args.input_csv)
    mcp = MeasurementToolboxMCP()

    recs = [json.loads(l) for l in args.r0_jsonl.open()]
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    n_kept = n_abstain = n_passthrough = 0
    from collections import Counter
    reject_by_gate: Counter = Counter()

    with args.output_jsonl.open("w", encoding="utf-8") as fout:
        for r in recs:
            idx = r["sample_index"]
            out = dict(r)  # start from R0 record, then possibly override
            gate_decisions: dict[str, str] = {}

            # Only R0 samples that actually produced a measurement can be gated;
            # R0 failures (biomedparse_failed etc.) pass through unchanged.
            if r.get("status") != "ok":
                n_passthrough += 1
                out["r1_gate"] = {"applied": False, "reason": r.get("status")}
                fout.write(json.dumps(out, ensure_ascii=False) + "\n")
                continue

            bbox = _parse_bbox(r.get("assistant_final_text", ""))
            sp = spacing.get(idx, [1.0, 1.0])
            npz = args.npz_dir / f"sam2_{idx:05d}.npz"

            rejected = False

            # 1) roi_plausibility_gate on the biomedparse bbox
            if "roi_plausibility_gate" in active_gates and bbox is not None:
                g = mcp.invoke("roi_plausibility_gate",
                               {"bbox_xyxy": bbox, "pixel_spacing": sp})
                dec = str(g.get("decision", "")).lower()
                gate_decisions["roi_plausibility_gate"] = dec
                if dec == "reject":
                    rejected = True
                    reject_by_gate["roi_plausibility_gate"] += 1

            # 2) pixel_spacing_validator
            if "pixel_spacing_validator" in active_gates:
                g = mcp.invoke("pixel_spacing_validator", {"pixel_spacing": sp})
                spq = str(g.get("quality", "")).lower()
                gate_decisions["pixel_spacing_validator"] = spq
                if not g.get("is_valid", True):
                    rejected = True
                    reject_by_gate["pixel_spacing_validator"] += 1

            # 3) mask_quality_gate on the SAM2 mask
            if "mask_quality_gate" in active_gates and npz.exists():
                gargs: dict[str, Any] = {"mask_path": str(npz), "pixel_spacing": sp}
                if bbox is not None:
                    gargs["bbox_xyxy"] = bbox
                g = mcp.invoke("mask_quality_gate", gargs)
                res = g.get("result") or g
                dec = str(res.get("decision", "")).lower()
                gate_decisions["mask_quality_gate"] = dec
                if dec == "reject":
                    rejected = True
                    reject_by_gate["mask_quality_gate"] += 1

            out["r1_gate"] = {"applied": True, "decisions": gate_decisions,
                              "rejected": rejected}

            if rejected:
                # Override to an abstention; keep bbox in text so localization
                # metrics still see the (rejected) box, drop the diameter.
                payload = {}
                if bbox is not None:
                    payload["largest_nodule_bbox"] = [int(round(v)) for v in bbox]
                out["assistant_final_text"] = (
                    "```json\n" + json.dumps(payload, ensure_ascii=False, indent=2)
                    + "\n```\n" + _decline_text()
                ) if payload else _decline_text()
                out["status"] = "gate_rejected"
                n_abstain += 1
            else:
                n_kept += 1

            fout.write(json.dumps(out, ensure_ascii=False) + "\n")

    print(f"Done. kept(measured)={n_kept}  abstained(reject)={n_abstain}  "
          f"passthrough(R0-fail)={n_passthrough}")
    print("reject attribution:", dict(reject_by_gate))
    print("output:", args.output_jsonl)


if __name__ == "__main__":
    main()
