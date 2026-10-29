#!/usr/bin/env python3
"""Build cross-organ (breast) arm-C selection queries from CBIS-DDSM mass cases.
Zero-shot analog of the LIDC arm-C task: a numbered grid of N mass crops + an
attribute query ("which mass has spiculated margins?") -> pick the number. GT =
the crop whose margin equals the queried class; the N-1 distractors are drawn from
OTHER margin classes so exactly one matches. Uses the TEST split as targets (no
training anywhere; the whole point is zero-shot transfer).

Resolves each abnormality's CROPPED jpg via dicom_info SeriesDescription=="cropped
images" (the cropped-series UID often also contains the ROI-mask jpg).
Output: cross_organ/breast_queries.csv + breast_candidates.csv
"""
import csv, os, random
from collections import defaultdict

ROOT = "Breast"
N = 4                       # candidates per grid (random baseline = 25%)
CLEAN = ["CIRCUMSCRIBED", "SPICULATED", "ILL_DEFINED", "OBSCURED", "MICROLOBULATED"]
QTEXT = {
    "CIRCUMSCRIBED": "the mass with circumscribed (well-defined, sharply demarcated) margins",
    "SPICULATED": "the mass with spiculated margins (fine lines radiating from the edge)",
    "ILL_DEFINED": "the mass with ill-defined (poorly defined, indistinct) margins",
    "OBSCURED": "the mass with obscured margins (partly hidden by superimposed tissue)",
    "MICROLOBULATED": "the mass with microlobulated margins (small undulating lobulations)",
}
random.seed(0)

# per-image SeriesDescription so we can pick the crop, not the mask
desc = {}   # (series_uid, basename) -> description ; and series_uid -> list of (localjpg, desc)
by_series = defaultdict(list)
for r in csv.DictReader(open(f"{ROOT}/csv/dicom_info.csv")):
    ip = r["image_path"]                       # CBIS-DDSM/jpeg/<uid>/<file>.jpg
    parts = ip.split("/")
    if len(parts) < 2: continue
    uid = parts[-2]; local = f"{ROOT}/jpeg/{uid}/{parts[-1]}"
    by_series[uid].append((local, r["SeriesDescription"]))

def resolve_crop(cropped_path):
    uid = cropped_path.strip().strip('"').split("\n")[0].strip().split("/")[-2]
    imgs = by_series.get(uid, [])
    crop = [p for p, d in imgs if "cropped" in d.lower() and os.path.exists(p)]
    if crop: return crop[0]
    any_ = [p for p, d in imgs if os.path.exists(p)]     # fallback: only image present
    return any_[0] if len(any_) == 1 else None

# build candidate pool from mass cases (test targets + train as extra distractor pool)
cand = []   # dict: jpg, margin, patient_id, split
for split, f in [("test", "mass_case_description_test_set.csv"), ("train", "mass_case_description_train_set.csv")]:
    for r in csv.DictReader(open(f"{ROOT}/csv/{f}")):
        m = r["mass margins"].strip()
        if m not in CLEAN: continue
        jpg = resolve_crop(r["cropped image file path"])
        if not jpg: continue
        cand.append({"jpg": jpg, "margin": m, "patient_id": r["patient_id"], "split": split})

with open("project/study/cross_organ/breast_candidates.csv", "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=["jpg", "margin", "patient_id", "split"]); w.writeheader(); w.writerows(cand)

pool_by_margin = defaultdict(list)
for c in cand: pool_by_margin[c["margin"]].append(c)
targets = [c for c in cand if c["split"] == "test"]

queries = []
for i, t in enumerate(targets):
    rng = random.Random(i)
    other = [m for m in CLEAN if m != t["margin"]]
    rng.shuffle(other)
    distractors = []
    for m in other:
        pick = rng.choice([c for c in pool_by_margin[m] if c["jpg"] != t["jpg"]])
        distractors.append(pick)
        if len(distractors) == N - 1: break
    cands = [t] + distractors
    queries.append({"query_id": i, "target_margin": t["margin"], "query_text": QTEXT[t["margin"]],
                    "target_patient": t["patient_id"], "target_jpg": t["jpg"],
                    "cand_jpgs": "|".join(c["jpg"] for c in cands),
                    "cand_margins": "|".join(c["margin"] for c in cands)})

with open("project/study/cross_organ/breast_queries.csv", "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(queries[0].keys())); w.writeheader(); w.writerows(queries)

from collections import Counter
print(f"candidates: {len(cand)} (test targets {len(targets)}); queries {len(queries)}, N={N}, random={100//N}%")
print("target margin dist:", dict(Counter(q["target_margin"] for q in queries)))
