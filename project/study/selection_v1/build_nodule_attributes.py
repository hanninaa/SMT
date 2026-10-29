#!/usr/bin/env python3
"""Build a per-nodule attribute table for the canonical split.

Uses pylidc's bundled annotation DB: clusters reader annotations into physical
nodules, aggregates the 9 LIDC characteristics (median across readers), plus
diameter, centroid and reader-consensus level. No XML parsing, no DICOM needed.

Output: one row per (patient, physical nodule) with the patient's canonical
split attached. This is the candidate universe for the selection task.
"""
from __future__ import annotations
import warnings; warnings.filterwarnings("ignore")
import csv, sys
from collections import defaultdict

import numpy as np
# pylidc 0.2.3 compat with modern numpy
for _a, _t in [("int", int), ("float", float), ("bool", bool), ("object", object)]:
    if not hasattr(np, _a):
        setattr(np, _a, _t)
import pylidc as pl

SPLIT_CSV = "benchmark/patient_split.csv"
CASES_CSV = "benchmark/measurement_cases.csv"
OUT_CSV = "project/study/selection_v1/nodule_attributes.csv"

CHARS = ["subtlety", "internalStructure", "calcification", "sphericity",
         "margin", "lobulation", "spiculation", "texture", "malignancy"]


def load_split():
    split = {}
    with open(SPLIT_CSV) as f:
        for r in csv.DictReader(f):
            split[r["patient_id"]] = r["split"]
    return split


def load_patient_series():
    """Map patient -> set of canonical series_ids (to pick the right scan)."""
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


def main():
    split = load_split()
    pseries = load_patient_series()
    rows = []
    pats = sorted(split)
    for idx, pid in enumerate(pats):
        if idx % 50 == 0:
            print(f"  [{idx}/{len(pats)}] {pid}", file=sys.stderr)
        try:
            scan = pick_scan(pid, pseries.get(pid, set()))
            if scan is None:
                continue
            nods = scan.cluster_annotations()
        except Exception as e:
            print(f"  ! {pid}: {e}", file=sys.stderr)
            continue
        for ni, anns in enumerate(nods):
            med = {c: float(np.median([getattr(a, c) for a in anns])) for c in CHARS}
            cx, cy, cz = np.median([a.centroid for a in anns], axis=0)
            row = {
                "patient_id": pid,
                "series_uid": scan.series_instance_uid,
                "split": split[pid],
                "nodule_idx": ni,
                "n_readers": len(anns),
                "diam_mm": round(float(np.median([a.diameter for a in anns])), 3),
                "cx": round(float(cx), 1), "cy": round(float(cy), 1), "cz": round(float(cz), 1),
            }
            for c in CHARS:
                row[c] = round(med[c], 2)
            rows.append(row)

    fields = ["patient_id", "series_uid", "split", "nodule_idx", "n_readers",
              "diam_mm", "cx", "cy", "cz"] + CHARS
    import os
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # summary
    by_split = defaultdict(lambda: defaultdict(int))
    nod_per_scan = defaultdict(lambda: defaultdict(int))
    for r in rows:
        by_split[r["split"]]["nodules"] += 1
        nod_per_scan[r["split"]][r["patient_id"]] += 1
    print(f"\nwrote {len(rows)} nodules -> {OUT_CSV}")
    print(f"{'split':<12}{'scans':>8}{'nodules':>10}{'>=2nod scans':>14}{'multinod%':>10}")
    for s in ["train", "calibration", "test"]:
        scans = nod_per_scan[s]
        m2 = sum(1 for v in scans.values() if v >= 2)
        tot = len(scans)
        pct = 100.0 * m2 / tot if tot else 0.0
        print(f"{s:<12}{tot:>8}{by_split[s]['nodules']:>10}{m2:>14}{pct:>9.1f}%")


if __name__ == "__main__":
    main()
