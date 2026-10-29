#!/usr/bin/env python3
"""ORACLE row for Table 4 (physical-nodule unit): GT box -> SAM2 -> Feret on the
test physical nodules (same crops as s2/ReAct). Official tolerance. Upper bound on
what the measurement tools can do when localization is perfect. Needs SAM2 (6060).
Output: t4_oracle_phys.csv"""
import os, sys, json, csv
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from PIL import Image
from toolkit.sam2_tool import SAM2Tool
from toolkit.measurement_tool import MeasurementTool

BASE = "project/study/select_and_measure"
SLICES = f"{BASE}/slices_measure"; META = f"{BASE}/measure_meta.csv"
NPZ = f"{BASE}/oracle_npz"; os.makedirs(NPZ, exist_ok=True)
PAD = 40

def iou_cov(p, g):
    ix = max(0, min(p[2], g[2]) - max(p[0], g[0])); iy = max(0, min(p[3], g[3]) - max(p[1], g[1]))
    inter = ix*iy; ap = (p[2]-p[0])*(p[3]-p[1]); ag = (g[2]-g[0])*(g[3]-g[1])
    return (inter/(ap+ag-inter) if ap+ag-inter > 0 else 0.0), (inter/ag if ag > 0 else 0.0)
def posc(p, g): i, c = iou_cov(p, g); return i >= 0.1 or c >= 0.5
def tol(gt): return max(1.5, .30*gt) if gt < 6 else (max(2., .25*gt) if gt <= 8 else max(2.5, .20*gt))

sam, meas = SAM2Tool({}), MeasurementTool({})
rows = [r for r in csv.DictReader(open(META)) if r["split"] == "test"]
out = []
for i, r in enumerate(rows):
    if i % 25 == 0: print(f"  {i}/{len(rows)}", flush=True)
    pid, ni = r["patient_id"], r["nodule_idx"]
    sl = np.array(Image.open(f"{SLICES}/{pid}__nod{ni}.png")); H, W = sl.shape
    r0, r1 = int(r["gt_x0"]), int(r["gt_x1"]); c0, c1 = int(r["gt_y0"]), int(r["gt_y1"])
    rlo, rhi = max(0, r0-PAD), min(H, r1+PAD); clo, chi = max(0, c0-PAD), min(W, c1+PAD)
    cimg = os.path.abspath(f"{NPZ}/{pid}_{ni}.png"); Image.fromarray(sl[rlo:rhi, clo:chi]).save(cimg)
    gbox = [c0-clo, r0-rlo, c1-clo, r1-rlo]
    gtd = float(r["gt_diam_mm"]); sp = [float(r["row_spacing_mm"]), float(r["col_spacing_mm"])]
    npz = os.path.abspath(f"{NPZ}/{pid}_{ni}.npz"); feret, mb = None, None
    try:
        so = json.loads(sam.call(json.dumps({"image_path": cimg, "bbox": [int(x) for x in gbox], "save_npz_path": npz})))
        if so.get("npz_path"):
            m = np.load(so["npz_path"])["masks"]; m = (m[0] if m.ndim == 3 else m) > 0
            if m.sum() > 0:
                ys, xs = np.where(m); mb = [int(xs.min()), int(ys.min()), int(xs.max())+1, int(ys.max())+1]
                mo = json.loads(meas.call(json.dumps({"npz_path": so["npz_path"], "pixel_spacing": sp})))
                feret = mo.get("feret_diameter_mm")
    except Exception as e: pass
    pc = posc(mb, gbox) if mb else False
    wt = feret is not None and abs(feret - gtd) <= tol(gtd)
    out.append({"patient_id": pid, "nodule_idx": ni, "gt_mm": gtd, "feret_mm": feret,
                "posc": pc, "within_tol": wt, "tms": pc and wt})

with open(f"{BASE}/t4_oracle_phys.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
n = len(out)
print(f"=== ORACLE (physical nodules, official tol, n={n}) ===")
print(f"  PosC {100*sum(r['posc'] for r in out)/n:.0f}%   TMS {100*sum(r['tms'] for r in out)/n:.0f}%")
