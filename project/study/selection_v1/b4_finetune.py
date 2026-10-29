#!/usr/bin/env python3
"""B4-finetuned: the fine-tuned classifier baseline. Fine-tune the whole ResNet-18
(local ImageNet weights) end-to-end on train (>=3 reader) nodule crops to regress
the 7 attributes, with augmentation + val early-stopping. Then selection eval on
the same test candidates vs the 30B MLLM."""
import warnings; warnings.filterwarnings("ignore")
import csv, random, os
from collections import defaultdict
import numpy as np
import torch, torch.nn as nn
from PIL import Image
import torchvision.transforms as T
from transformers import AutoModelForImageClassification

random.seed(0); torch.manual_seed(0); np.random.seed(0)
DEV = "cuda:0"
BACKBONE = os.environ["RESNET18_BACKBONE"]
CROPS = "project/study/selection_v1/crops"
ATTRS = ["subtlety", "sphericity", "margin", "lobulation", "spiculation", "texture", "malignancy"]
CEIL = {"subtlety": .73, "sphericity": .74, "margin": .73, "lobulation": .70, "spiculation": .60, "texture": .39, "malignancy": .78}
NORM = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
AUG = T.Compose([T.RandomHorizontalFlip(), T.RandomRotation(15), T.RandomResizedCrop(224, scale=(0.8, 1.0)), T.ToTensor(), NORM])
PLAIN = T.Compose([T.Resize((224, 224)), T.ToTensor(), NORM])

rows = [r for r in csv.DictReader(open("project/study/selection_v1/nodule_attributes.csv"))]
gt = {(r["patient_id"], r["nodule_idx"]): r for r in rows}

def img(pid, ni): return Image.open(f"{CROPS}/{pid}__nod{ni}.png").convert("RGB")
def batch(keys, tf): return torch.stack([tf(img(*k)) for k in keys])
def targets(keys): return torch.tensor([[float(gt[k][a]) for a in ATTRS] for k in keys])

train_keys = [(r["patient_id"], r["nodule_idx"]) for r in rows if r["split"] == "train" and int(r["n_readers"]) >= 3]
random.shuffle(train_keys)
nval = int(0.15 * len(train_keys)); val_keys, fit_keys = train_keys[:nval], train_keys[nval:]
Yval = targets(val_keys)
print(f"fit={len(fit_keys)} val={len(val_keys)}", flush=True)

model = AutoModelForImageClassification.from_pretrained(BACKBONE)
model.classifier[1] = nn.Linear(512, len(ATTRS))
model.config.num_labels = len(ATTRS)
model = model.to(DEV)
opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
lossf = nn.MSELoss()

@torch.inference_mode()
def predict(keys, bs=64):
    model.eval(); out = []
    for i in range(0, len(keys), bs):
        x = batch(keys[i:i + bs], PLAIN).to(DEV)
        out.append(model(x).logits.cpu())
    return torch.cat(out).clamp(1, 5)

best_mae, best_state, bad = 9e9, None, 0
for ep in range(60):
    model.train(); random.shuffle(fit_keys)
    for i in range(0, len(fit_keys), 32):
        k = fit_keys[i:i + 32]
        x = batch(k, AUG).to(DEV); y = targets(k).to(DEV)
        opt.zero_grad(); loss = lossf(model(x).logits, y); loss.backward(); opt.step()
    vmae = (predict(val_keys) - Yval).abs().mean().item()
    if vmae < best_mae - 1e-3: best_mae, best_state, bad = vmae, {k: v.cpu().clone() for k, v in model.state_dict().items()}, 0
    else: bad += 1
    if ep % 5 == 0 or bad >= 8: print(f"  ep{ep} val_mae={vmae:.3f} best={best_mae:.3f}", flush=True)
    if bad >= 8: break
model.load_state_dict(best_state)
print(f"best val MAE={best_mae:.3f}", flush=True)

test_keys = [(r["patient_id"], r["nodule_idx"]) for r in csv.DictReader(open("benchmark/measurement_cohort.csv")) if r["split"] == "test"]
P = predict(test_keys).numpy()
est = {test_keys[i]: {a: float(P[i, j]) for j, a in enumerate(ATTRS)} for i in range(len(test_keys))}

recs = []
for q in csv.DictReader(open("project/study/selection_v1/closed_queries.csv")):
    if q["split"] != "test" or float(q["margin"]) < 1: continue
    cands = q["candidate_nodule_idxs"].split("|")
    if not all((q["patient_id"], c) in est for c in cands): continue
    a = q["attribute"]; sc = [(c, est[(q["patient_id"], c)][a]) for c in cands]
    best = max(s for _, s in sc) if q["pole"] == "max" else min(s for _, s in sc)
    w = [c for c, s in sc if abs(s - best) < 1e-6]
    recs.append({"pid": q["patient_id"], "attr": a, "target": q["target_nodule_idx"], "hit": (q["target_nodule_idx"] in w) / len(w)})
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
mllm = {"subtlety": 48, "sphericity": 54, "margin": 62, "lobulation": 80, "spiculation": 74, "texture": 56, "malignancy": 66, "OVERALL": 63}
print("\n=== B4-FINETUNED selection accuracy (test, margin>=1) ===")
print(f"{'attribute':<12}{'n':>5}{'clf':>7}{'95% CI':>15}{'MLLM':>7}")
for a in ATTRS + [None]:
    m, n = acc(recs, a)
    if n == 0: continue
    lo, hi = ci(a); name = a or "OVERALL"
    print(f"{name:<12}{n:>5}{100*m:>6.0f}%  [{100*lo:>3.0f},{100*hi:>3.0f}]{mllm.get(name):>6}%")
print("\n=== B4-FT per-attr MAE vs ceiling ===")
for a in ATTRS:
    e = [abs(round(est[k][a]) - round(float(gt[k][a]))) for k in test_keys if k in gt]
    print(f"  {a:<12}{sum(e)/len(e):.2f}  (ceiling {CEIL[a]})")

# ---- end-to-end + TMS|correct + save predictions (added for main table) ----
def _tb(x): return str(x).strip().lower() in ("1", "true")
_tms = {(r["patient_id"], r["nodule_idx"]): _tb(r["trusted"])
        for r in csv.DictReader(open("project/study/select_and_measure/s2_measurements.csv"))}
for r in recs:
    r["e2e"] = r["hit"] * (1 if _tms.get((r["pid"], r["target"]), False) else 0)
def _ci_key(key, B=2000):
    byp2 = defaultdict(list)
    for r in recs: byp2[r["pid"]].append(r)
    ps = list(byp2); pt = sum(r[key] for r in recs) / len(recs); v = []
    for _ in range(B):
        s = [r for p in (random.choice(ps) for _ in ps) for r in byp2[p]]
        v.append(sum(r[key] for r in s) / len(s))
    v.sort(); return 100*pt, 100*v[int(.025*B)], 100*v[int(.975*B)]
# TMS|correct: weighted by hit
_num = sum(r["hit"] * (1 if _tms.get((r["pid"], r["target"]), False) else 0) for r in recs)
_den = sum(r["hit"] for r in recs)
p, lo, hi = _ci_key("e2e")
print("\n=== B4-FINETUNED end-to-end ===")
print(f"  selection n={len(recs)}")
print(f"  end-to-end = {p:.0f} [{lo:.0f},{hi:.0f}]")
print(f"  TMS|correct-selection = {100*_num/_den:.0f}%  (weighted)")
with open("project/study/selection_v1/specialist_preds.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["patient_id", "attr", "target", "hit", "e2e"])
    for r in recs: w.writerow([r["pid"], r["attr"], r["target"], r["hit"], r["e2e"]])
print("  saved -> specialist_preds.csv")
