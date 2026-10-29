#!/usr/bin/env python3
"""02: render the ORIGINAL-resolution max-slice + pixel spacing per physical nodule.

Unlike the 224 selection crops (scale-free, for the MLLM/classifier), measurement
needs metric scale: the native-resolution axial max-slice and its row/col spacing
so Feret pixels convert to mm. Renders exactly the nodules the selection stage was
evaluated on (test + calibration multi-nodule candidates), so measurement and
selection share the same physical nodules.

Output: select_and_measure/slices_measure/<patient>__nod<idx>.png (native res,
lung-windowed) + select_and_measure/measure_meta.csv (spacing, GT box, GT diam).
"""
from __future__ import annotations
import warnings; warnings.filterwarnings("ignore")
import csv, os, sys
from collections import defaultdict
import numpy as np
for _a, _t in [("int", int), ("float", float), ("bool", bool), ("object", object)]:
    if not hasattr(np, _a): setattr(np, _a, _t)
import pylidc as pl
from PIL import Image

BASE = "project/study/select_and_measure"
OUT_DIR = f"{BASE}/slices_measure"
OUT_META = f"{BASE}/measure_meta.csv"
ATTR_TABLE = "project/study/selection_v1/nodule_attributes.csv"
CASES_CSV = "benchmark/measurement_cases.csv"
WL, WW = -600.0, 1500.0


def window(hu):
    lo, hi = WL - WW / 2, WL + WW / 2
    return np.clip((hu.astype(np.float32) - lo) / (hi - lo), 0, 1)


def target_nodules():
    """(patient, nodule_idx, split) for every nodule selection was scored on."""
    with open("benchmark/measurement_cohort.csv") as handle:
        return {(r["patient_id"], r["nodule_idx"]): r["split"] for r in csv.DictReader(handle)}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    gt = {(r["patient_id"], r["nodule_idx"]): r for r in csv.DictReader(open(ATTR_TABLE))}
    pseries = defaultdict(set)
    for r in csv.DictReader(open(CASES_CSV)):
        pseries[r["patient_id"]].add(r["series_id"])
    targets = target_nodules()
    by_pat = defaultdict(list)
    for (pid, ni), split in targets.items():
        by_pat[pid].append((ni, split))
    only = set(sys.argv[1:])

    rows = []
    pats = sorted(by_pat)
    for idx, pid in enumerate(pats):
        if only and pid not in only: continue
        if idx % 20 == 0: print(f"  [{idx}/{len(pats)}] {pid}", file=sys.stderr)
        scans = pl.query(pl.Scan).filter(pl.Scan.patient_id == pid).all()
        scan = next((s for s in scans if s.series_instance_uid in pseries.get(pid, set())), scans[0] if scans else None)
        if scan is None: continue
        try:
            nods = scan.cluster_annotations()
            vol = scan.to_volume(verbose=False)         # native (ny, nx, nz)
        except Exception as e:
            print(f"  ! {pid}: {e}", file=sys.stderr); continue
        rs, cs = scan.pixel_spacing, scan.pixel_spacing  # LIDC in-plane isotropic
        for ni, anns in enumerate(nods):
            if (pid, str(ni)) not in targets: continue
            # max-area contour slice + in-plane bbox
            best_area, k, box = -1, None, None
            for a in anns:
                for c in a.contours:
                    m = c.to_matrix(include_k=True); xy = m[:, :2].astype(float)
                    area = 0.5 * abs(np.dot(xy[:, 0], np.roll(xy[:, 1], 1)) - np.dot(xy[:, 1], np.roll(xy[:, 0], 1)))
                    if area > best_area:
                        best_area, k = area, int(m[0, 2])
                        box = [int(xy[:, 0].min()), int(xy[:, 1].min()), int(xy[:, 0].max()), int(xy[:, 1].max())]
            k = int(np.clip(k, 0, vol.shape[2] - 1))
            img = (window(vol[:, :, k]) * 255).astype(np.uint8)   # native full slice
            Image.fromarray(img).save(f"{OUT_DIR}/{pid}__nod{ni}.png")
            g = gt[(pid, str(ni))]
            rows.append({"patient_id": pid, "nodule_idx": ni, "split": targets[(pid, str(ni))],
                         "slice_k": k, "row_spacing_mm": round(rs, 4), "col_spacing_mm": round(cs, 4),
                         "gt_x0": box[0], "gt_y0": box[1], "gt_x1": box[2], "gt_y1": box[3],
                         "cx": g["cx"], "cy": g["cy"], "gt_diam_mm": g["diam_mm"]})

    fields = ["patient_id", "nodule_idx", "split", "slice_k", "row_spacing_mm", "col_spacing_mm",
              "gt_x0", "gt_y0", "gt_x1", "gt_y1", "cx", "cy", "gt_diam_mm"]
    mode = "a" if (only and os.path.exists(OUT_META)) else "w"
    with open(OUT_META, mode, newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if mode == "w": w.writeheader()
        w.writerows(rows)
    print(f"rendered {len(rows)} measure-slices -> {OUT_DIR}  (meta: {OUT_META})")


if __name__ == "__main__":
    main()
