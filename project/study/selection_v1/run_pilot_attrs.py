#!/usr/bin/env python3
"""Step 2 pilot: run 30B (API) all-7-JSON attribute sensor on candidate crops of
N multi-nodule test scans (all candidates >=3 readers). Resumable + cached to CSV
so API is never re-spent. Light concurrency to cut wall-time.

Usage: AGENT_* env set; python run_pilot_attrs.py --n 40 --workers 4
"""
import argparse, base64, csv, json, os, re, sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI

CROPS = "project/study/selection_v1/crops"
ATTR_TABLE = "project/study/selection_v1/nodule_attributes.csv"
ATTRS = ["subtlety", "sphericity", "margin", "lobulation", "spiculation", "texture", "malignancy"]
PROMPT = (
    "This is a lung-window CT crop centered on ONE pulmonary nodule. Rate the nodule on each "
    "attribute using an integer 1-5:\n- subtlety: 1=extremely subtle, 5=obvious\n"
    "- sphericity: 1=linear, 5=round\n- margin: 1=poorly defined, 5=sharp\n"
    "- lobulation: 1=none, 5=marked\n- spiculation: 1=none, 5=marked spikes\n"
    "- texture: 1=ground-glass, 5=solid\n- malignancy: 1=benign, 5=highly suspicious\n"
    'Answer ONLY strict JSON: {"subtlety":_,"sphericity":_,"margin":_,"lobulation":_,'
    '"spiculation":_,"texture":_,"malignancy":_}')

KEY = os.getenv("AGENT_API_KEY") or os.getenv("OPENAI_API_KEY")
MODEL = os.getenv("AGENT_MODEL")
if not KEY or not MODEL: sys.exit("set AGENT_API_KEY / AGENT_MODEL")
client = OpenAI(api_key=KEY, base_url=os.getenv("AGENT_MODEL_SERVER", "https://api.openai.com/v1"), timeout=90)


def parse(raw):
    m = re.search(r"\{[^{}]*\}", raw)
    if not m: return None
    try: d = json.loads(m.group(0))
    except Exception: return None
    try: return {a: max(1, min(5, int(round(float(d[a]))))) for a in ATTRS}
    except Exception: return None


def sense(pid, ni):
    b64 = base64.b64encode(open(f"{CROPS}/{pid}__nod{ni}.png", "rb").read()).decode()
    kw = dict(model=MODEL, temperature=0, max_tokens=120, messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        {"type": "text", "text": PROMPT}]}])
    try:
        r = client.chat.completions.create(**kw, extra_body={"enable_thinking": False})
    except Exception:
        try: r = client.chat.completions.create(**kw)
        except Exception as e: return pid, ni, f"<ERR {type(e).__name__}>", None
    raw = (r.choices[0].message.content or "").strip()
    return pid, ni, raw, parse(raw)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=None); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--split", default="test"); ap.add_argument("--out", default=None)
    args = ap.parse_args()
    OUT = args.out or (f"project/study/selection_v1/qwen_attrs_pilot.csv" if args.split == "test"
                       else f"project/study/selection_v1/qwen_attrs_{args.split}.csv")
    with open("benchmark/measurement_cohort.csv") as handle:
        cohort = [r for r in csv.DictReader(handle) if r["split"] == args.split]
    scans = defaultdict(list)
    for r in cohort:
        scans[r["patient_id"]].append(r["nodule_idx"])
    multi = sorted([(p, sorted(v)) for p, v in scans.items()])
    if args.n is not None: multi = multi[:args.n]
    targets = [(p, ni) for p, nis in multi for ni in nis]

    done = {}
    if os.path.exists(OUT):
        for r in csv.DictReader(open(OUT)):
            done[(r["patient_id"], r["nodule_idx"])] = r
    todo = [t for t in targets if t not in done]
    print(f"pilot: {len(multi)} scans, {len(targets)} candidate crops; cached={len(targets)-len(todo)}, to run={len(todo)}", flush=True)

    results = dict(done)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(sense, p, ni) for p, ni in todo]
        for k, fut in enumerate(as_completed(futs), 1):
            pid, ni, raw, est = fut.result()
            results[(pid, ni)] = {"patient_id": pid, "nodule_idx": ni, "raw": raw,
                                  **{f"mllm_{a}": (est[a] if est else "") for a in ATTRS}}
            if k % 10 == 0: print(f"  {k}/{len(todo)}", flush=True)

    fields = ["patient_id", "nodule_idx"] + [f"mllm_{a}" for a in ATTRS] + ["raw"]
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for t in targets: w.writerow(results[t])
    nbad = sum(1 for t in targets if results[t][f"mllm_{ATTRS[0]}"] == "")
    print(f"wrote {len(targets)} -> {OUT} (parse-failed: {nbad})", flush=True)


if __name__ == "__main__":
    main()
