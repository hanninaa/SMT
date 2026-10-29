#!/usr/bin/env python3
"""Render one max-slice CT crop per physical nodule, keyed to the attribute table.

Uses the SAME pylidc clustering order as build_nodule_attributes.py so the
nodule_idx aligns. Lung window (WL=-600, WW=1500), ~48mm physical crop around
the nodule centroid on its max-area slice, resized to 224x224 grayscale PNG.

Output: project/study/selection_v1/crops/<patient>__nod<idx>.png
"""
from __future__ import annotations
import warnings; warnings.filterwarnings("ignore")
import csv, os, sys
from collections import defaultdict

import numpy as np
for _a, _t in [("int", int), ("float", float), ("bool", bool), ("object", object)]:
    if not hasattr(np, _a):
        setattr(np, _a, _t)
import pylidc as pl
from PIL import Image

SPLIT_CSV = "benchmark/patient_split.csv"
CASES_CSV = "benchmark/measurement_cases.csv"
OUT_DIR = "project/study/selection_v1/crops"
CROP_MM = 48.0
OUT_PX = 224
WL, WW = -600.0, 1500.0


def window(hu):
    lo, hi = WL - WW / 2, WL + WW / 2
    x = (hu.astype(np.float32) - lo) / (hi - lo)
    return np.clip(x, 0, 1)


def load_patient_series():
    ps = defaultdict(set)
    with open(CASES_CSV) as f:
        for r in csv.DictReader(f):
            ps[r["patient_id"]].add(r["series_id"])
    return ps


def pick_scan(pid, series_ids):
    scans = pl.query(pl.Scan).filter(pl.Scan.patient_id == pid).all()
    if not scans:
        return None
    for s in scans:
        if s.series_instance_uid in series_ids:
            return s
    return scans[0]


def max_area_slice(anns):
    """Return (k, representative_annotation) for the max in-plane contour."""
    best_area, best_k, best_ann = -1, None, anns[0]
    for a in anns:
        for c in a.contours:
            m = c.to_matrix(include_k=True)
            xy = m[:, :2].astype(float)
            # shoelace area
            area = 0.5 * abs(np.dot(xy[:, 0], np.roll(xy[:, 1], 1)) -
                             np.dot(xy[:, 1], np.roll(xy[:, 0], 1)))
            if area > best_area:
                best_area, best_k, best_ann = area, int(m[0, 2]), a
    return best_k, best_ann


def main():
    only = set(sys.argv[1:])  # optional patient filter for smoke test
    os.makedirs(OUT_DIR, exist_ok=True)
    pseries = load_patient_series()
    pats = [r["patient_id"] for r in csv.DictReader(open(SPLIT_CSV))]
    if only:
        pats = [p for p in pats if p in only]
    done = fail = 0
    for idx, pid in enumerate(pats):
        if idx % 25 == 0:
            print(f"  [{idx}/{len(pats)}] {pid} (done={done})", file=sys.stderr)
        try:
            scan = pick_scan(pid, pseries.get(pid, set()))
            if scan is None:
                continue
            nods = scan.cluster_annotations()
            if not nods:
                continue
            vol = scan.to_volume(verbose=False)   # (ny, nx, nz)
            sp = scan.pixel_spacing
            half = int(round((CROP_MM / 2.0) / sp))
            for ni, anns in enumerate(nods):
                k, rep = max_area_slice(anns)
                ci, cj, _ = np.median([a.centroid for a in anns], axis=0)
                ci, cj = int(round(ci)), int(round(cj))
                k = int(np.clip(k, 0, vol.shape[2] - 1))
                sl = vol[:, :, k]
                y0, y1 = ci - half, ci + half
                x0, x1 = cj - half, cj + half
                pad = ((max(0, -y0), max(0, y1 - sl.shape[0])),
                       (max(0, -x0), max(0, x1 - sl.shape[1])))
                slp = np.pad(sl, pad, mode="constant", constant_values=-1024)
                y0 += pad[0][0]; y1 += pad[0][0]; x0 += pad[1][0]; x1 += pad[1][0]
                crop = slp[y0:y1, x0:x1]
                img = (window(crop) * 255).astype(np.uint8)
                Image.fromarray(img).resize((OUT_PX, OUT_PX), Image.BILINEAR)\
                    .save(f"{OUT_DIR}/{pid}__nod{ni}.png")
                done += 1
        except Exception as e:
            fail += 1
            print(f"  ! {pid}: {e}", file=sys.stderr)
    print(f"\nrendered {done} crops -> {OUT_DIR}  (failed patients: {fail})")


if __name__ == "__main__":
    main()
