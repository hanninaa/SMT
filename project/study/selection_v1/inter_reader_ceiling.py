#!/usr/bin/env python3
"""Inter-reader agreement ceiling per attribute (no API).

For every physical nodule with >= MIN_READERS radiologists, leave-one-reader-out:
each reader's 1-5 rating vs the median of the OTHER readers. The mean |error| is
how well a single radiologist matches the consensus -> the fair ceiling any
2D model estimate should be compared against. Also reports rating spread.
"""
import warnings; warnings.filterwarnings("ignore")
import csv
from collections import defaultdict
import numpy as np
for _a, _t in [("int", int), ("float", float), ("bool", bool), ("object", object)]:
    if not hasattr(np, _a): setattr(np, _a, _t)
import pylidc as pl

ATTRS = ["subtlety", "sphericity", "margin", "lobulation", "spiculation", "texture", "malignancy"]
MIN_READERS = 3
SPLIT = {r["patient_id"]: r["split"] for r in
         csv.DictReader(open("benchmark/patient_split.csv"))}

loo_err = defaultdict(list)   # attr -> list of |reader - median(others)|
spread = defaultdict(list)    # attr -> list of per-nodule std across readers
n_nod = 0
pats = [p for p in SPLIT]
for i, pid in enumerate(pats):
    if i % 100 == 0: print(f"  {i}/{len(pats)}", flush=True)
    scans = pl.query(pl.Scan).filter(pl.Scan.patient_id == pid).all()
    if not scans: continue
    try:
        nods = scans[0].cluster_annotations()
    except Exception:
        continue
    for anns in nods:
        if len(anns) < MIN_READERS: continue
        n_nod += 1
        for a in ATTRS:
            vals = np.array([float(getattr(x, a)) for x in anns])
            spread[a].append(float(np.std(vals)))
            for j in range(len(vals)):
                others = np.median(np.delete(vals, j))
                loo_err[a].append(abs(vals[j] - others))

print(f"\nnodules with >= {MIN_READERS} readers: {n_nod}\n")
print(f"{'attribute':<14}{'inter-reader MAE':>18}{'mean std':>10}   (lower MAE = radiologists agree more)")
for a in ATTRS:
    mae = np.mean(loo_err[a]) if loo_err[a] else float('nan')
    sd = np.mean(spread[a]) if spread[a] else float('nan')
    print(f"{a:<14}{mae:>18.2f}{sd:>10.2f}")
