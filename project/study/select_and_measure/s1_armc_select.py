#!/usr/bin/env python3
"""s1 arm C (faithful selection): the MLLM sees the query + all candidate nodule
crops as ONE composite grid image (numbered panels) and returns the number of the
one that matches. Candidate order is shuffled per query (positional-bias guard).
Resumable + cached; one API call per query. Eval set = same queries as arm B.

Env: AGENT_API_KEY / AGENT_MODEL / AGENT_MODEL_SERVER.
Out: select_and_measure/armc_<model>_<split>.csv
"""
import argparse, base64, csv, hashlib, io, os, random, re, sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image, ImageDraw
from openai import OpenAI

CROPS = "project/study/selection_v1/crops"
KEY = os.getenv("AGENT_API_KEY") or os.getenv("OPENAI_API_KEY"); MODEL = os.getenv("AGENT_MODEL")

client = None


def crop(p, n): return Image.open(f"{CROPS}/{p}__nod{n}.png").convert("RGB")

def labeled(img, i):
    w, h = img.size; o = Image.new("RGB", (w, h + 28), "white")
    o.paste(img, (0, 28)); ImageDraw.Draw(o).text((w // 2 - 5, 6), str(i), fill="black"); return o

def grid(order):
    panels = [labeled(crop(p, n), i + 1) for i, (p, n) in enumerate(order)]
    W = sum(p.size[0] for p in panels); H = max(p.size[1] for p in panels)
    g = Image.new("RGB", (W, H), "white"); x = 0
    for p in panels: g.paste(p, (x, 0)); x += p.size[0]
    buf = io.BytesIO(); g.save(buf, "PNG"); return base64.b64encode(buf.getvalue()).decode()

def ask(order, q):
    N = len(order)
    content = [{"type": "text", "text": f"This image shows {N} lung-window CT nodule crops side by side, numbered 1 to {N}."},
               {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{grid(order)}"}},
               {"type": "text", "text": f"Which single nodule is best described as: \"{q}\"? Reply with ONLY its number (1-{N})."}]
    kw = dict(model=MODEL, temperature=0, max_tokens=2000, messages=[{"role": "user", "content": content}])
    try: r = client.chat.completions.create(**kw, extra_body={"enable_thinking": False})
    except Exception:
        try: r = client.chat.completions.create(**kw)
        except Exception as e: return f"<ERR {type(e).__name__}>"
    return (r.choices[0].message.content or "").strip()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="test"); ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if not KEY or not MODEL: ap.error("set AGENT_API_KEY and AGENT_MODEL")
    global client
    client = OpenAI(api_key=KEY, base_url=os.getenv("AGENT_MODEL_SERVER", "https://api.openai.com/v1"), timeout=120)
    with open("benchmark/measurement_cohort.csv") as handle:
        have = {(r["patient_id"], r["nodule_idx"]) for r in csv.DictReader(handle) if r["split"] == args.split}
    queries = [q for q in csv.DictReader(open("project/study/selection_v1/closed_queries.csv"))
               if q["split"] == args.split and float(q["margin"]) >= 1
               and all((q["patient_id"], c) in have for c in q["candidate_nodule_idxs"].split("|"))]

    OUT = f"project/study/select_and_measure/armc_{MODEL}_{args.split}.csv"
    done = {}
    if os.path.exists(OUT):
        for r in csv.DictReader(open(OUT)): done[(r["patient_id"], r["attribute"], r["pole"])] = r
    todo = [q for q in queries if (q["patient_id"], q["attribute"], q["pole"]) not in done]
    print(f"arm C [{MODEL}/{args.split}]: {len(queries)} queries, cached {len(queries)-len(todo)}, run {len(todo)}", flush=True)

    def run_one(q):
        rng = random.Random(int.from_bytes(hashlib.sha256((q["patient_id"] + ":" + q["attribute"] + ":" + q["pole"]).encode()).digest()[:4], "big"))
        cands = q["candidate_nodule_idxs"].split("|")
        order = [(q["patient_id"], c) for c in cands]; rng.shuffle(order)
        tgt_pos = next(i for i, (p, n) in enumerate(order, 1) if n == q["target_nodule_idx"])
        raw = ask(order, q["query_text"])
        nums = [int(x) for x in re.findall(r"\d+", raw) if 1 <= int(x) <= len(order)]
        pick_pos = nums[-1] if nums else -1     # last in-range number (robust to thinking preamble)
        pick = order[pick_pos - 1][1] if 1 <= pick_pos <= len(order) else ""
        return {"patient_id": q["patient_id"], "attribute": q["attribute"], "pole": q["pole"],
                "n_cand": len(cands), "target": q["target_nodule_idx"], "pick": pick,
                "hit": int(pick == q["target_nodule_idx"]), "tgt_pos": tgt_pos, "pick_pos": pick_pos, "raw": raw}

    results = dict(done)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one, q) for q in todo]
        for k, f in enumerate(as_completed(futs), 1):
            r = f.result(); results[(r["patient_id"], r["attribute"], r["pole"])] = r
            if k % 25 == 0: print(f"  {k}/{len(todo)}", flush=True)

    fields = ["patient_id", "attribute", "pole", "n_cand", "target", "pick", "hit", "tgt_pos", "pick_pos", "raw"]
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for q in queries: w.writerow(results[(q["patient_id"], q["attribute"], q["pole"])])

    rs = [results[(q["patient_id"], q["attribute"], q["pole"])] for q in queries]
    ok = [r for r in rs if r["pick"] != ""]
    per = defaultdict(lambda: [0, 0])
    for r in ok: per[r["attribute"]][0] += int(r["hit"]); per[r["attribute"]][1] += 1
    if not ok: raise RuntimeError('No valid selections; check API responses and inputs')
    print(f"\narm C {MODEL} {args.split}: overall {100*sum(int(r['hit']) for r in ok)/len(ok):.0f}% (n={len(ok)}, parse-fail {len(rs)-len(ok)})")
    for a in sorted(per): h, n = per[a]; print(f"  {a:<12}{100*h/n:.0f}%  (n={n})")
    print(f"picked-position dist: {dict(sorted(Counter(r['pick_pos'] for r in ok).items()))}")
    print(f"target-position dist: {dict(sorted(Counter(r['tgt_pos'] for r in ok).items()))}")


if __name__ == "__main__":
    main()
