#!/usr/bin/env python3
"""Oracle upper-bounds for the ablation (Reviewer C1).

Two modes, both emitting agent_runs-compatible JSONL so they plug into
evaluate_measurement_comparison.py as another "agent":

  --mode mask : rasterize the GT edgeMap contour -> mask -> Feret.
                Upper bound on the MEASUREMENT stage given perfect segmentation.
  --mode bbox : GT bbox -> SAM2 -> Feret.
                Upper bound given perfect LOCALIZATION (isolates SAM2+measure).

GT geometry comes from the LIDC XML edgeMap points, matched to baseline_input.csv
rows by (series_id, session_index, nodule_id, image_sop_uid, roi_index) — the same
key the evaluator uses for GT bbox.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from toolkit.measurement_tool import MeasurementTool  # noqa: E402


def _strip(tag: str) -> str:
    return tag.split("}", 1)[1] if "}" in tag else tag


def _first_child_text(elem, name) -> Optional[str]:
    for c in elem:
        if _strip(c.tag) == name and c.text:
            return c.text.strip()
    return None


def _children(elem, name):
    return [c for c in elem if _strip(c.tag) == name]


def build_gt_points_index(xml_root: Path) -> dict[tuple, list[tuple[float, float]]]:
    """key=(series,session,nodule,sop,roi) -> list of (x,y) contour points."""
    index: dict[tuple, list[tuple[float, float]]] = {}
    for xml_path in xml_root.rglob("*.xml"):
        try:
            root = ET.parse(xml_path).getroot()
        except Exception:
            continue
        series_id = ""
        for elem in root.iter():
            if _strip(elem.tag) == "SeriesInstanceUid" and elem.text:
                series_id = elem.text.strip()
                break
        if not series_id:
            continue
        sessions = [e for e in root.iter() if _strip(e.tag) == "readingSession"]
        for si, session in enumerate(sessions, start=1):
            for nod in _children(session, "unblindedReadNodule"):
                nid = _first_child_text(nod, "noduleID") or ""
                if not nid:
                    continue
                for ri, roi in enumerate(_children(nod, "roi"), start=1):
                    sop = _first_child_text(roi, "imageSOP_UID") or ""
                    pts: list[tuple[float, float]] = []
                    for em in _children(roi, "edgeMap"):
                        x = _first_child_text(em, "xCoord")
                        y = _first_child_text(em, "yCoord")
                        if x is not None and y is not None:
                            pts.append((float(x), float(y)))
                    if pts:
                        index[(series_id, str(si), nid, sop, str(ri))] = pts
    return index


def _final_text(bbox, mm) -> str:
    payload = {}
    if bbox is not None:
        payload["largest_nodule_bbox"] = [int(round(v)) for v in bbox]
    if mm is not None:
        payload["diameter_mm"] = round(float(mm), 2)
    if not payload:
        return "No GT geometry available; declining to measure."
    return "```json\n" + json.dumps(payload, ensure_ascii=False, indent=2) + "\n```"


def _bbox_from_points(pts):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return [min(xs), min(ys), max(xs) + 1, max(ys) + 1]


def _rasterize(pts, w, h) -> np.ndarray:
    img = Image.new("L", (w, h), 0)
    if len(pts) >= 3:
        ImageDraw.Draw(img).polygon([(int(round(x)), int(round(y))) for x, y in pts],
                                    outline=1, fill=1)
    else:  # 1-2 points: mark the pixels themselves (degenerate GT)
        for x, y in pts:
            xi, yi = int(round(x)), int(round(y))
            if 0 <= xi < w and 0 <= yi < h:
                img.putpixel((xi, yi), 1)
    return np.array(img, dtype=np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["mask", "bbox"], required=True)
    ap.add_argument("--input-csv", type=Path, required=True)
    ap.add_argument("--xml-root", type=Path, required=True)
    ap.add_argument("--output-jsonl", type=Path, required=True)
    ap.add_argument("--npz-dir", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    args.npz_dir.mkdir(parents=True, exist_ok=True)
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    print("Parsing GT contours from XML...")
    gt = build_gt_points_index(args.xml_root)
    print(f"  {len(gt)} GT ROI contours indexed")

    meas = MeasurementTool({})
    sam2 = None
    if args.mode == "bbox":
        from toolkit.sam2_tool import SAM2Tool  # noqa: E402
        sam2 = SAM2Tool({})

    rows = list(csv.DictReader(args.input_csv.open()))
    if args.limit:
        rows = rows[: args.limit]

    n_ok = n_nogt = n_fail = 0
    with args.output_jsonl.open("w", encoding="utf-8") as fout:
        for idx, row in enumerate(rows):
            key = (str(row.get("series_id", "")), str(row.get("session_index", "")),
                   str(row.get("nodule_id", "")), str(row.get("image_sop_uid", "")),
                   str(row.get("roi_index", "")))
            pts = gt.get(key)
            try:
                sp = [float(row["row_spacing_mm"]), float(row["col_spacing_mm"])]
            except Exception:
                sp = [1.0, 1.0]
            img_path = row.get("png_path", "")

            bbox = _bbox_from_points(pts) if pts else None
            mm = None
            status = "ok"

            if pts is None:
                status = "no_gt"; n_nogt += 1
            else:
                try:
                    with Image.open(img_path) as im:
                        w, h = im.width, im.height
                except Exception:
                    w = h = 512
                npz = args.npz_dir / f"oracle_{idx:05d}.npz"

                if args.mode == "mask":
                    mask = _rasterize(pts, w, h)
                    if mask.sum() == 0:
                        status = "empty_mask"; n_fail += 1
                    else:
                        np.savez(npz, masks=mask[None, ...].astype(np.uint8),
                                 scores=np.array([1.0], dtype=np.float32))
                        try:
                            mm = json.loads(meas.call(json.dumps(
                                {"npz_path": str(npz), "pixel_spacing": sp}))).get("feret_diameter_mm")
                        except Exception:
                            mm = None
                else:  # bbox -> SAM2 -> Feret
                    try:
                        sres = json.loads(sam2.call(json.dumps(
                            {"image_path": img_path, "bbox": [int(round(v)) for v in bbox],
                             "save_npz_path": str(npz)})))
                        if sres.get("npz_path"):
                            mm = json.loads(meas.call(json.dumps(
                                {"npz_path": sres["npz_path"], "pixel_spacing": sp}))).get("feret_diameter_mm")
                    except Exception:
                        mm = None

                if mm is not None:
                    n_ok += 1
                elif status == "ok":
                    status = "measure_failed"; n_fail += 1

            final_text = _final_text(bbox, mm)
            out = {
                "sample_index": idx,
                "image_path": img_path,
                "assistant_final_text": final_text,
                "tool_trace": [{"step": 1, "tool": f"oracle_{args.mode}", "role": "function"},
                               {"step": 2, "tool": "measurement", "role": "function"}],
                "final_messages": [
                    {"role": "function", "name": "measurement",
                     "content": json.dumps({"ok": mm is not None, "feret_diameter_mm": mm,
                                            "bbox": bbox, "mask_bbox_xyxy": bbox}, ensure_ascii=False)},
                    {"role": "assistant", "content": final_text, "name": None},
                ],
                "controller": f"oracle_{args.mode}",
                "status": status,
                "error": None,
            }
            fout.write(json.dumps(out, ensure_ascii=False) + "\n")

    print(f"Done. mode={args.mode} measured={n_ok} no_gt={n_nogt} failed={n_fail} "
          f"total={len(rows)}\noutput={args.output_jsonl}")


if __name__ == "__main__":
    main()
