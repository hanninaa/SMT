#!/usr/bin/env python3
"""s2: measure each physical nodule (tools only, no MLLM). Stage 2 of the unified
task. Selection already identifies WHICH nodule and roughly where, so we measure
the pointed-to nodule (M1): crop an ROI around the nodule (GT box padded), run
BiomedParse -> SAM2 -> Feret, convert to mm, and score TMS against the consensus
GT diameter. Emits per-nodule measurement + geometry features for the Stage-3 gate.

Needs BiomedParse (6061) and SAM2 (6060) services up.
Output: select_and_measure/s2_measurements.csv
"""
import os, sys, json, csv, tempfile
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from PIL import Image
from toolkit.biomedparse_tool import BiomedParseTool
from toolkit.sam2_tool import SAM2Tool
from toolkit.measurement_tool import MeasurementTool

BASE = "project/study/select_and_measure"
SLICES = f"{BASE}/slices_measure"
META = f"{BASE}/measure_meta.csv"
OUT = f"{BASE}/s2_measurements.csv"
TMP = tempfile.mkdtemp(prefix="s2_"); NPZ = f"{BASE}/s2_npz"; os.makedirs(NPZ, exist_ok=True)
PAD = 40
IOU_THR, COV_THR = 0.1, 0.5


def iou(a, b):
    if not a or not b: return 0.0, 0.0
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy; aa = (a[2] - a[0]) * (a[3] - a[1]); bb = (b[2] - b[0]) * (b[3] - b[1])
    return (inter / (aa + bb - inter) if aa + bb - inter > 0 else 0.0), (inter / bb if bb > 0 else 0.0)

def posc(p, g):
    i, c = iou(p, g); return i >= IOU_THR or c >= COV_THR

def tol_mm(gt):
    if gt < 6: return max(1.5, 0.3 * gt)
    if gt <= 8: return max(2.0, 0.25 * gt)
    return max(2.5, 0.2 * gt)


def main():
    only = set(sys.argv[1:])
    rows = [r for r in csv.DictReader(open(META))]
    if only: rows = [r for r in rows if r["patient_id"] in only]
    bp, sam, meas = BiomedParseTool({}), SAM2Tool({}), MeasurementTool({})
    out = []
    for i, r in enumerate(rows):
        if i % 25 == 0: print(f"  {i}/{len(rows)}", flush=True)
        pid, ni = r["patient_id"], r["nodule_idx"]
        sl = np.array(Image.open(f"{SLICES}/{pid}__nod{ni}.png"))
        H, W = sl.shape                                  # rows, cols
        # meta gt_x* = ROW (first axis), gt_y* = COL (second axis)  [pylidc (i,j)=(row,col)]
        r0, r1 = int(r["gt_x0"]), int(r["gt_x1"])
        c0, c1 = int(r["gt_y0"]), int(r["gt_y1"])
        rlo, rhi = max(0, r0 - PAD), min(H, r1 + PAD)
        clo, chi = max(0, c0 - PAD), min(W, c1 + PAD)
        crop = sl[rlo:rhi, clo:chi]
        cimg = f"{TMP}/{pid}_{ni}.png"; Image.fromarray(crop).save(cimg)
        gt_box_c = [c0 - clo, r0 - rlo, c1 - clo, r1 - rlo]   # image [x=col, y=row] in crop frame
        gtd = float(r["gt_diam_mm"]); sp = [float(r["row_spacing_mm"]), float(r["col_spacing_mm"])]
        rec = {"patient_id": pid, "nodule_idx": ni, "split": r["split"], "gt_mm": gtd}
        try: bo = json.loads(bp.call(json.dumps({"image_path": cimg})))
        except Exception as e: bo = {"error": str(e)}
        bbox = bo.get("bbox"); rec["bp_ok"] = bbox is not None
        rec["bp_prob"] = bo.get("prob_peak"); rec["bp_fg"] = bo.get("foreground_pixels")
        rec["bp_posc"] = posc(bbox, gt_box_c) if (bbox and gt_box_c) else False
        feret, mbbox = None, None
        if bbox:
            npz = f"{NPZ}/{pid}_{ni}.npz"
            try: so = json.loads(sam.call(json.dumps({"image_path": cimg, "bbox": [int(x) for x in bbox], "save_npz_path": npz})))
            except Exception as e: so = {"error": str(e)}
            if so.get("npz_path"):
                m = np.load(so["npz_path"])["masks"]; m = (m[0] if m.ndim == 3 else m) > 0
                area = int(m.sum())
                if area > 0:
                    ys, xs = np.where(m)
                    mbbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
                    try:
                        from scipy import ndimage
                        lab, nc = ndimage.label(m); sizes = ndimage.sum(m, lab, range(1, nc + 1))
                        rec["ncomp"] = int(nc); rec["largest_frac"] = round(float(max(sizes) / area), 3)
                    except Exception: rec["ncomp"] = 1; rec["largest_frac"] = 1.0
                    bw, bh = mbbox[2] - mbbox[0], mbbox[3] - mbbox[1]
                    rec["area"] = area; rec["fill"] = round(area / max(1, bw * bh), 3)
                    rec["border"] = bool(m[0, :].any() or m[-1, :].any() or m[:, 0].any() or m[:, -1].any())
                    io, _ = iou(mbbox, bbox); rec["mask_vs_bp_iou"] = round(io, 3)
                    bpa = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]); rec["area_expand"] = round((bw * bh) / max(1, bpa), 2)
                    mcx, mcy = (mbbox[0] + mbbox[2]) / 2, (mbbox[1] + mbbox[3]) / 2
                    bcx, bcy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
                    rec["center_shift_px"] = round(((mcx - bcx) ** 2 + (mcy - bcy) ** 2) ** 0.5, 1)
                    try:
                        mo = json.loads(meas.call(json.dumps({"npz_path": so["npz_path"], "pixel_spacing": sp})))
                        feret = mo.get("feret_diameter_mm")
                    except Exception: feret = None
                    rec["feret_mm"] = feret
                    diag = ((bw * sp[1]) ** 2 + (bh * sp[0]) ** 2) ** 0.5
                    rec["feret_over_diag"] = round(feret / diag, 2) if (feret and diag) else None
        rec["final_posc"] = posc(mbbox, gt_box_c) if (mbbox and gt_box_c) else False
        rec["within_tol"] = bool(feret is not None and abs(feret - gtd) <= tol_mm(gtd))
        rec["trusted"] = bool(rec["final_posc"] and rec["within_tol"])
        out.append(rec)

    keys = sorted({k for r in out for k in r})
    mode = "a" if (only and os.path.exists(OUT)) else "w"
    with open(OUT, mode, newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        if mode == "w": w.writeheader()
        w.writerows(out)
    n = len(out)
    for sp in ("test", "calibration"):
        s = [r for r in out if r["split"] == sp]
        if s:
            print(f"{sp}: n={len(s)}  BP-box {100*sum(r['bp_ok'] for r in s)/len(s):.0f}%  "
                  f"posc {100*sum(r['bp_posc'] for r in s)/len(s):.0f}%  TMS {100*sum(r['trusted'] for r in s)/len(s):.0f}%")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
