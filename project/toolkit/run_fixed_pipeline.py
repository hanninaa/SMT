#!/usr/bin/env python3
"""Fixed (LLM-free) tool pipeline: BiomedParse -> SAM2 -> Measurement.

For each input sample, call the three tools in a deterministic order and emit
an agent_runs-compatible JSONL line so the result plugs into the existing
evaluation pipeline (evaluate_measurement_comparison.py) as just another
"agent" run.

Each output record has:
  sample_index, image_path, final_messages, tool_trace, assistant_final_text

`final_messages` lists alternating assistant turns and function returns, in
the same shape the agent emits (so `extract_agent_pred` / `_round_counts`
work unchanged). `assistant_final_text` carries the final diameter so
existing decline detection / parsing logic can pick it up.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from toolkit.biomedparse_tool import BiomedParseTool  # noqa: E402
from toolkit.sam2_tool import SAM2Tool  # noqa: E402
from toolkit.measurement_tool import MeasurementTool  # noqa: E402


def _parse_json(text: str) -> dict:
    if not isinstance(text, str):
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {}


def _read_baseline_input(path: Path) -> list[dict]:
    out: list[dict] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        for i, row in enumerate(csv.DictReader(f)):
            out.append({
                "sample_index": i,
                "image_path": row.get("png_path", "").strip(),
                "row_spacing_mm": _to_float(row.get("row_spacing_mm")),
                "col_spacing_mm": _to_float(row.get("col_spacing_mm")),
            })
    return out


def _read_index_filter(path: Path, column: str) -> set[int]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if column not in (reader.fieldnames or []):
            raise ValueError(f"{path} is missing index column {column!r}")
        return {int(row[column]) for row in reader if str(row.get(column, "")).strip()}


def _to_float(value: Any) -> Optional[float]:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _build_messages(
    image_path: str,
    bp_result: dict,
    sam2_result: dict,
    meas_result: dict,
    final_text: str,
) -> tuple[list[dict], list[dict]]:
    """Reproduce the agent_runs message structure: assistant -> function -> ... -> assistant.

    Each function message stores its tool result as a JSON string in `content`.
    The tool_trace mirrors the function calls with a step index.
    """
    msgs: list[dict] = []
    trace: list[dict] = []
    step = 0

    def add_function(name: str, result: dict) -> None:
        nonlocal step
        step += 1
        msgs.append({"role": "assistant", "content": f"Calling {name}.", "name": None})
        msgs.append({"role": "function", "name": name, "content": json.dumps(result, ensure_ascii=False)})
        trace.append({
            "step": step,
            "tool": name,
            "role": "function",
            "args_summary": {
                "keys": sorted(result.keys()),
                "num_keys": len(result),
                "image_path": result.get("image_path"),
                "bbox": result.get("bbox"),
            },
        })

    add_function("biomedparse", bp_result)
    add_function("SAM2", sam2_result)
    add_function("measurement", meas_result)
    msgs.append({"role": "assistant", "content": final_text, "name": None})
    return msgs, trace


def _make_final_text(bbox: Optional[list[float]], mm: Optional[float]) -> str:
    """Format final text in a structure compatible with the eval parsers.

    The evaluation pipeline parses `largest_nodule_bbox` and `diameter_mm`
    from JSON-formatted assistant text (see evaluate_measurement_comparison's
    extract_baseline_text_diameter_mm and extract_baseline_bbox).
    """
    if bbox is None and mm is None:
        return "Unable to localize a nodule; declining to measure."
    payload = {}
    if bbox is not None:
        payload["largest_nodule_bbox"] = [int(round(v)) for v in bbox]
    if mm is not None:
        payload["diameter_mm"] = round(float(mm), 2)
    return "```json\n" + json.dumps(payload, ensure_ascii=False, indent=2) + "\n```"


def _run_one(
    sample: dict,
    bp_tool: BiomedParseTool,
    sam2_tool: SAM2Tool,
    meas_tool: MeasurementTool,
    npz_dir: Path,
) -> dict:
    idx = sample["sample_index"]
    image_path = sample["image_path"]
    pixel_spacing = [sample.get("row_spacing_mm") or 1.0,
                     sample.get("col_spacing_mm") or 1.0]

    out: dict = {
        "sample_index": idx,
        "image_path": image_path,
        "status": "ok",
        "error": None,
    }

    try:
        bp_raw = bp_tool.call(json.dumps({"image_path": image_path,
                                          "pixel_spacing": pixel_spacing}))
        bp_result = _parse_json(bp_raw)
        if not bp_result.get("ok", True) or bp_result.get("bbox") is None:
            out["assistant_final_text"] = _make_final_text(None, None)
            out["final_messages"], out["tool_trace"] = _build_messages(
                image_path, bp_result, {"ok": False, "skipped": True},
                {"ok": False, "skipped": True}, out["assistant_final_text"],
            )
            out["status"] = "biomedparse_failed"
            return out

        bbox = bp_result["bbox"]
        sam_npz = str(npz_dir / f"sam2_{idx:05d}.npz")
        sam_raw = sam2_tool.call(json.dumps({
            "image_path": image_path,
            "bbox": bbox,
            "save_npz_path": sam_npz,
        }))
        sam2_result = _parse_json(sam_raw)
        if not sam2_result.get("ok", True) or not sam2_result.get("npz_path"):
            out["assistant_final_text"] = _make_final_text(bbox, None)
            out["final_messages"], out["tool_trace"] = _build_messages(
                image_path, bp_result, sam2_result,
                {"ok": False, "skipped": True}, out["assistant_final_text"],
            )
            out["status"] = "sam2_failed"
            return out

        meas_raw = meas_tool.call(json.dumps({
            "npz_path": sam2_result["npz_path"],
            "pixel_spacing": pixel_spacing,
            "image_path": image_path,
        }))
        meas_result = _parse_json(meas_raw)
        mm = _to_float(meas_result.get("feret_diameter_mm"))
        out["assistant_final_text"] = _make_final_text(bbox, mm)
        out["final_messages"], out["tool_trace"] = _build_messages(
            image_path, bp_result, sam2_result, meas_result, out["assistant_final_text"],
        )
        if mm is None or not meas_result.get("ok", True):
            out["status"] = "measurement_failed"

    except Exception as exc:  # noqa: BLE001 — capture for the JSONL row, never crash the loop
        out["status"] = "exception"
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["assistant_final_text"] = _make_final_text(None, None)
        out["final_messages"] = [
            {"role": "assistant", "content": out["assistant_final_text"], "name": None}
        ]
        out["tool_trace"] = []
        traceback.print_exc()

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, required=True,
                        help="baseline_input.csv (provides png_path + spacing)")
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--npz-dir", type=Path, default=None,
                        help="directory for SAM2 mask npz files (default: <output_jsonl_dir>/sam2_npz)")
    parser.add_argument("--limit", type=int, default=None,
                        help="process only the first N samples (debug)")
    parser.add_argument("--start", type=int, default=0,
                        help="skip the first START samples (resume)")
    parser.add_argument("--index-csv", type=Path, default=None,
                        help="optional CSV listing exact sample_index values to run")
    parser.add_argument("--index-column", default="legacy_sample_index",
                        help="column in --index-csv containing sample_index values")
    args = parser.parse_args()

    npz_dir = args.npz_dir or args.output_jsonl.parent / "sam2_npz"
    npz_dir.mkdir(parents=True, exist_ok=True)
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    samples = _read_baseline_input(args.input_csv)
    if args.index_csv is not None:
        index_filter = _read_index_filter(args.index_csv, args.index_column)
        samples = [sample for sample in samples if sample["sample_index"] in index_filter]
    if args.start:
        samples = samples[args.start:]
    if args.limit is not None:
        samples = samples[:args.limit]

    bp_tool = BiomedParseTool({})
    sam2_tool = SAM2Tool({})
    meas_tool = MeasurementTool({})

    n_ok = n_fail = 0
    with args.output_jsonl.open("a" if args.start else "w", encoding="utf-8") as f:
        for s in samples:
            result = _run_one(s, bp_tool, sam2_tool, meas_tool, npz_dir)
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
            f.flush()
            if result["status"] == "ok":
                n_ok += 1
            else:
                n_fail += 1
            print(f"[{result['sample_index']:05d}] status={result['status']:25s} "
                  f"ok={n_ok} fail={n_fail}")

    print(f"\nDone. ok={n_ok} fail={n_fail} output={args.output_jsonl}")


if __name__ == "__main__":
    main()
