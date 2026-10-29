#!/usr/bin/env python3
"""Cross-organ arm-C selection (breast, zero-shot). Same protocol as the LIDC
arm-C selector: the MLLM sees the query + all candidate mass crops as ONE numbered
grid and returns the matching number. Candidate order shuffled per query
(positional-bias guard). Resumable; one API call per query.

Env: AGENT_API_KEY / AGENT_MODEL / AGENT_MODEL_SERVER.
Out: cross_organ/breast_armc_<model>.csv
"""
import argparse, base64, csv, io, os, random, re, sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image, ImageDraw

QCSV = "project/study/cross_organ/breast_queries.csv"
PANEL = 224
KEY = os.getenv("AGENT_API_KEY") or os.getenv("OPENAI_API_KEY"); MODEL = os.getenv("AGENT_MODEL")
if not KEY or not MODEL: sys.exit("set AGENT_API_KEY / AGENT_MODEL")
from openai import OpenAI
client = OpenAI(api_key=KEY, base_url=os.getenv("AGENT_MODEL_SERVER", "https://api.openai.com/v1"), timeout=120)


def crop(path):
    img = Image.open(path).convert("RGB")
    return img.resize((PANEL, PANEL), Image.BILINEAR)

def labeled(img, i):
    w, h = img.size; o = Image.new("RGB", (w, h + 28), "white")
    o.paste(img, (0, 28)); ImageDraw.Draw(o).text((w // 2 - 5, 6), str(i), fill="black"); return o

def grid(paths):
    panels = [labeled(crop(p), i + 1) for i, p in enumerate(paths)]
    W = sum(p.size[0] for p in panels); H = max(p.size[1] for p in panels)
    g = Image.new("RGB", (W, H), "white"); x = 0
    for p in panels: g.paste(p, (x, 0)); x += p.size[0]
    buf = io.BytesIO(); g.save(buf, "PNG"); return base64.b64encode(buf.getvalue()).decode()

def ask(paths, q):
    n = len(paths)
    content = [{"type": "text", "text": f"This image shows {n} breast mammography mass crops side by side, numbered 1 to {n}."},
               {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{grid(paths)}"}},
               {"type": "text", "text": f"Which single mass is best described as: \"{q}\"? Reply with ONLY its number (1-{n})."}]
    kw = dict(model=MODEL, temperature=0, max_tokens=2000, messages=[{"role": "user", "content": content}])
    try: r = client.chat.completions.create(**kw, extra_body={"enable_thinking": False})
    except Exception:
        try: r = client.chat.completions.create(**kw)
        except Exception as e: return f"<ERR {type(e).__name__}>"
    return (r.choices[0].message.content or "").strip()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    queries = list(csv.DictReader(open(QCSV)))
    if args.limit: queries = queries[:args.limit]
    OUT = f"project/study/cross_organ/breast_armc_{MODEL}.csv"
    done = {}
    if os.path.exists(OUT):
        for r in csv.DictReader(open(OUT)): done[r["query_id"]] = r
    todo = [q for q in queries if q["query_id"] not in done]
    print(f"breast arm C [{MODEL}]: {len(queries)} queries, cached {len(queries)-len(todo)}, run {len(todo)}", flush=True)

    def run_one(q):
        rng = random.Random(int(q["query_id"]))
        cands = q["cand_jpgs"].split("|"); margins = q["cand_margins"].split("|")
        order = list(range(len(cands))); rng.shuffle(order)
        paths = [cands[i] for i in order]
        tgt_pos = order.index(0) + 1                       # cand 0 is always the target
        raw = ask(paths, q["query_text"])
        nums = [int(x) for x in re.findall(r"\d+", raw) if 1 <= int(x) <= len(paths)]
        pick_pos = nums[-1] if nums else -1
        pick_orig = order[pick_pos - 1] if 1 <= pick_pos <= len(paths) else -1
        return {"query_id": q["query_id"], "target_margin": q["target_margin"], "target_patient": q["target_patient"],
                "n_cand": len(cands), "pick_margin": margins[pick_orig] if pick_orig >= 0 else "",
                "hit": int(pick_orig == 0), "parsed": int(pick_pos > 0), "tgt_pos": tgt_pos, "pick_pos": pick_pos, "raw": raw[:60]}

    results = dict(done)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, q): q for q in todo}
        for k, f in enumerate(as_completed(futs), 1):
            r = f.result(); results[r["query_id"]] = r
            if k % 25 == 0: print(f"  {k}/{len(todo)}", flush=True)

    fields = ["query_id", "target_margin", "target_patient", "n_cand", "pick_margin", "hit", "parsed", "tgt_pos", "pick_pos", "raw"]
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for q in queries: w.writerow(results[q["query_id"]])

    rs = [results[q["query_id"]] for q in queries]
    ok = [r for r in rs if int(r["parsed"])]
    per = defaultdict(lambda: [0, 0])
    for r in ok: per[r["target_margin"]][0] += int(r["hit"]); per[r["target_margin"]][1] += 1
    print(f"\nbreast arm C {MODEL}: overall {100*sum(int(r['hit']) for r in ok)/len(ok):.0f}% (n={len(ok)}, parse-fail {len(rs)-len(ok)}, random 25%)")
    for a in sorted(per): h, n = per[a]; print(f"  {a:<16}{100*h/n:.0f}%  (n={n})")
    print(f"picked-position dist: {dict(sorted(Counter(r['pick_pos'] for r in ok).items()))}")


if __name__ == "__main__":
    main()
