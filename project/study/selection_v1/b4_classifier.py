#!/usr/bin/env python3
"""B4: cheap trained classifier baseline (arm A) for the selection task.

Frozen ImageNet ResNet-18 (local HF weights) as backbone + linear head trained on
train-split (>=3 reader) nodule crops to regress the 7 LIDC attributes (1-5).
Then predict on the SAME test candidate crops the 30B saw, run the SAME selection
eval, and compare to the MLLM's 63%. Also per-attribute MAE vs ceiling.

Run: python b4_classifier.py
"""
import warnings; warnings.filterwarnings("ignore")
import csv, random, os
from collections import defaultdict
import numpy as np
import torch, torch.nn as nn
from PIL import Image
from transformers import AutoModelForImageClassification

random.seed(0); torch.manual_seed(0); np.random.seed(0)
DEV = "cuda:0"
BACKBONE = os.environ["RESNET18_BACKBONE"]
CROPS = "project/study/selection_v1/crops"
ATTRS = ["subtlety", "sphericity", "margin", "lobulation", "spiculation", "texture", "malignancy"]
CEIL = {"subtlety": 0.73, "sphericity": 0.74, "margin": 0.73, "lobulation": 0.70,
        "spiculation": 0.60, "texture": 0.39, "malignancy": 0.78}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

rows = [r for r in csv.DictReader(open("project/study/selection_v1/nodule_attributes.csv"))]
gt = {(r["patient_id"], r["nodule_idx"]): r for r in rows}

def load_batch(keys):
    ims = []
    for pid, ni in keys:
        im = Image.open(f"{CROPS}/{pid}__nod{ni}.png").convert("RGB").resize((224, 224))
        ims.append(torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255.0)
    x = torch.stack(ims)
    return (x - MEAN) / STD

print("loading ResNet-18 backbone ...", flush=True)
clf = AutoModelForImageClassification.from_pretrained(BACKBONE).to(DEV).eval()
backbone = clf.resnet  # -> pooler_output (B,512,1,1)

@torch.inference_mode()
def feats(keys, bs=64):
    out = []
    for i in range(0, len(keys), bs):
        x = load_batch(keys[i:i + bs]).to(DEV)
        p = backbone(x).pooler_output.flatten(1)  # (b,512)
        out.append(p.cpu())
    return torch.cat(out)

# ---- train set: train split, >=3 readers ----
train_keys = [(r["patient_id"], r["nodule_idx"]) for r in rows
              if r["split"] == "train" and int(r["n_readers"]) >= 3]
Xtr = feats(train_keys)
Ytr = torch.tensor([[float(gt[k][a]) for a in ATTRS] for k in train_keys])
print(f"train nodules: {len(train_keys)}  feat dim: {Xtr.shape[1]}", flush=True)

# standardize features
mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
Xtr_n = (Xtr - mu) / sd

# ---- linear head: 512 -> 7, MSE ----
head = nn.Linear(Xtr.shape[1], len(ATTRS))
opt = torch.optim.Adam(head.parameters(), lr=1e-2, weight_decay=1e-3)
lossf = nn.MSELoss()
for ep in range(300):
    opt.zero_grad(); pred = head(Xtr_n); loss = lossf(pred, Ytr); loss.backward(); opt.step()
print(f"final train MSE: {loss.item():.3f}", flush=True)

# ---- predict the SAME test candidates the 30B saw ----
test_keys = [(r["patient_id"], r["nodule_idx"]) for r in
             csv.DictReader(open("benchmark/measurement_cohort.csv")) if r["split"] == "test"]
Xte = (feats(test_keys) - mu) / sd
with torch.inference_mode():
    Pte = head(Xte).clamp(1, 5).numpy()
est = {test_keys[i]: {a: float(Pte[i, j]) for j, a in enumerate(ATTRS)} for i in range(len(test_keys))}

# ---- selection accuracy (same eval as MLLM) + per-attr, with bootstrap CI ----
recs = []
for q in csv.DictReader(open("project/study/selection_v1/closed_queries.csv")):
    if q["split"] != "test" or float(q["margin"]) < 1: continue
    cands = q["candidate_nodule_idxs"].split("|")
    if not all((q["patient_id"], c) in est for c in cands): continue
    a = q["attribute"]; sc = [(c, est[(q["patient_id"], c)][a]) for c in cands]
    best = max(s for _, s in sc) if q["pole"] == "max" else min(s for _, s in sc)
    w = [c for c, s in sc if abs(s - best) < 1e-6]
    recs.append({"pid": q["patient_id"], "attr": a, "hit": (q["target_nodule_idx"] in w) / len(w), "rand": 1.0 / len(cands)})

byp = defaultdict(list)
for r in recs: byp[r["pid"]].append(r)
pats = list(byp)
def acc(rs, a=None): rs = [r for r in rs if a is None or r["attr"] == a]; return (sum(r["hit"] for r in rs) / len(rs), len(rs)) if rs else (None, 0)
def ci(a=None, B=2000):
    v = []
    for _ in range(B):
        s = [r for p in (random.choice(pats) for _ in pats) for r in byp[p]]
        m, n = acc(s, a)
        if m is not None: v.append(m)
    v.sort(); return v[int(.025 * len(v))], v[int(.975 * len(v))]

print("\n=== B4 CLASSIFIER selection accuracy (test, margin>=1) ===")
print(f"{'attribute':<12}{'n':>5}{'clf':>7}{'95% CI':>15}{'MLLM':>7}")
mllm_ref = {"subtlety": 48, "sphericity": 54, "margin": 62, "lobulation": 80, "spiculation": 74, "texture": 56, "malignancy": 66, "OVERALL": 63}
for a in ATTRS + [None]:
    m, n = acc(recs, a)
    if n == 0: continue
    lo, hi = ci(a); name = a or "OVERALL"
    print(f"{name:<12}{n:>5}{100*m:>6.0f}%  [{100*lo:>3.0f},{100*hi:>3.0f}]{mllm_ref.get(name,'-'):>6}%")

print("\n=== B4 per-attribute MAE vs ceiling (test candidates) ===")
for a in ATTRS:
    errs = [abs(round(est[k][a]) - round(float(gt[k][a]))) for k in test_keys if k in gt]
    mae = sum(errs) / len(errs)
    print(f"  {a:<12}{mae:.2f}  (ceiling {CEIL[a]}, MLLM had it too)")

# cache classifier predictions for B5 / RQ4 reuse
import csv as _csv
with open("project/study/selection_v1/clf_attrs_test.csv", "w", newline="") as f:
    w = _csv.DictWriter(f, fieldnames=["patient_id", "nodule_idx"] + [f"clf_{a}" for a in ATTRS])
    w.writeheader()
    for k in test_keys:
        w.writerow({"patient_id": k[0], "nodule_idx": k[1], **{f"clf_{a}": round(est[k][a], 3) for a in ATTRS}})
print("\nwrote clf_attrs_test.csv")
