#!/usr/bin/env python3
"""Construct the CLOSED-set selection queries from the nodule attribute table.

A closed query = "select the nodule that is most/least <attribute>" among the
candidate nodules of a scan. Uses correct LIDC scale directions; both poles are
emitted where clinically meaningful. Only ordinal attributes are used
(internalStructure/calcification are categorical -> excluded).

Validity: candidate = nodule seen by >= MIN_READERS radiologists; scan must have
>= 2 candidates; the target must be the STRICT unique argmax/argmin on the
attribute. `margin` (target vs runner-up) is recorded so difficulty can be
stratified downstream.
"""
from __future__ import annotations
import csv, os
from collections import defaultdict

ATTR_TABLE = "project/study/selection_v1/nodule_attributes.csv"
OUT_CSV = "project/study/selection_v1/closed_queries.csv"
MIN_READERS = 2

# attribute -> {pole: (direction, phrasing)}  direction: 'max' or 'min'
# phrasings are attribute-explicit (this is the CLOSED, controlled set).
POLES = {
    "malignancy":  [("max", "the nodule that looks most likely to be malignant"),
                    ("min", "the nodule that looks most likely to be benign")],
    "spiculation": [("max", "the most spiculated nodule"),
                    ("min", "the nodule with the smoothest, non-spiculated border")],
    "lobulation":  [("max", "the most lobulated nodule"),
                    ("min", "the nodule with no lobulation")],
    "margin":      [("max", "the nodule with the sharpest, best-defined margin"),
                    ("min", "the nodule with the most poorly-defined margin")],
    "sphericity":  [("max", "the roundest nodule"),
                    ("min", "the most elongated / linear nodule")],
    "subtlety":    [("max", "the most obvious, easily-seen nodule"),
                    ("min", "the most subtle, hard-to-detect nodule")],
    "texture":     [("max", "the most solid nodule"),
                    ("min", "the most ground-glass / non-solid nodule")],
}


def main():
    rows = [r for r in csv.DictReader(open(ATTR_TABLE))]
    scans = defaultdict(list)
    for r in rows:
        if int(r["n_readers"]) < MIN_READERS:
            continue
        scans[(r["patient_id"], r["split"])].append(r)
    scans = {k: v for k, v in scans.items() if len(v) >= 2}

    out = []
    for (pid, split), cands in scans.items():
        idxs = [c["nodule_idx"] for c in cands]
        for attr, poles in POLES.items():
            vals = [(c["nodule_idx"], float(c[attr])) for c in cands]
            for direction, phrasing in poles:
                if direction == "max":
                    best = max(v for _, v in vals)
                    winners = [i for i, v in vals if v == best]
                    runner = max([v for _, v in vals if v != best], default=best)
                    margin = best - runner
                else:
                    best = min(v for _, v in vals)
                    winners = [i for i, v in vals if v == best]
                    runner = min([v for _, v in vals if v != best], default=best)
                    margin = runner - best
                if len(winners) != 1:
                    continue  # not uniquely resolvable
                out.append({
                    "patient_id": pid, "split": split,
                    "attribute": attr, "pole": direction,
                    "query_text": phrasing,
                    "target_nodule_idx": winners[0],
                    "candidate_nodule_idxs": "|".join(idxs),
                    "n_candidates": len(cands),
                    "margin": round(margin, 2),
                })

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    fields = ["patient_id", "split", "attribute", "pole", "query_text",
              "target_nodule_idx", "candidate_nodule_idxs", "n_candidates", "margin"]
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(out)

    # summary
    by = defaultdict(lambda: defaultdict(int))
    for q in out:
        by[q["split"]]["all"] += 1
        if q["margin"] >= 2: by[q["split"]]["margin>=2"] += 1
        if q["margin"] >= 1: by[q["split"]]["margin>=1"] += 1
    print(f"wrote {len(out)} closed queries -> {OUT_CSV}  (MIN_READERS={MIN_READERS})")
    print(f"{'split':<12}{'queries':>9}{'margin>=1':>11}{'margin>=2':>11}")
    for s in ["train", "calibration", "test"]:
        print(f"{s:<12}{by[s]['all']:>9}{by[s]['margin>=1']:>11}{by[s]['margin>=2']:>11}")
    print("\nper-attribute (test, margin>=1):")
    pa = defaultdict(int)
    for q in out:
        if q["split"] == "test" and q["margin"] >= 1:
            pa[q["attribute"]] += 1
    for a, n in sorted(pa.items(), key=lambda x: -x[1]):
        print(f"  {a:<14}{n}")


if __name__ == "__main__":
    main()
