#!/usr/bin/env python3
"""Build a PHYSICAL-NODULE baseline_input for the ReAct controller (so Table 4 is
on the same unit/subset as selection & s2). For each test physical nodule: crop the
ROI (GT box + pad) from its original-res max-slice, save a persistent png, and
write (a) phys_baseline_input.csv for run_controller_batch, (b) phys_react_gt.csv
with GT box in the crop frame + GT diameter for evaluation."""
import csv, os
import numpy as np
from PIL import Image

BASE = "project/study/select_and_measure"
SLICES = f"{BASE}/slices_measure"
META = f"{BASE}/measure_meta.csv"
CROPS = f"{BASE}/phys_crops"; os.makedirs(CROPS, exist_ok=True)
PAD = 40

inp, gt = [], []
for i, r in enumerate(r for r in csv.DictReader(open(META)) if r["split"] == "test"):
    pid, ni = r["patient_id"], r["nodule_idx"]
    sl = np.array(Image.open(f"{SLICES}/{pid}__nod{ni}.png"))
    H, W = sl.shape
    r0, r1 = int(r["gt_x0"]), int(r["gt_x1"])   # gt_x = ROW
    c0, c1 = int(r["gt_y0"]), int(r["gt_y1"])   # gt_y = COL
    rlo, rhi = max(0, r0 - PAD), min(H, r1 + PAD)
    clo, chi = max(0, c0 - PAD), min(W, c1 + PAD)
    abspath = os.path.abspath(f"{CROPS}/{pid}__nod{ni}.png")
    Image.fromarray(sl[rlo:rhi, clo:chi]).save(abspath)
    inp.append({"png_path": abspath, "row_spacing_mm": r["row_spacing_mm"],
                "col_spacing_mm": r["col_spacing_mm"], "patient_id": pid, "nodule_id": ni,
                "legacy_sample_index": len(inp)})
    gt.append({"sample_index": len(gt), "patient_id": pid, "nodule_idx": ni,
               "gt_x0": c0 - clo, "gt_y0": r0 - rlo, "gt_x1": c1 - clo, "gt_y1": r1 - rlo,  # image [x=col,y=row]
               "gt_diam_mm": r["gt_diam_mm"], "row_spacing_mm": r["row_spacing_mm"], "col_spacing_mm": r["col_spacing_mm"]})

with open(f"{BASE}/phys_baseline_input.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(inp[0].keys())); w.writeheader(); w.writerows(inp)
with open(f"{BASE}/phys_react_gt.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(gt[0].keys())); w.writeheader(); w.writerows(gt)
print(f"wrote {len(inp)} physical-nodule crops + baseline_input + gt")
