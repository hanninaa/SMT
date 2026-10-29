#!/usr/bin/env python3
"""Batch driver for controller-strategy baselines (ReAct / Reflexion / MedAgents).

Reconstructs the notebook's per-sample run loop as a reproducible script:
iterate baseline_input.csv, run the chosen controller on each sample, and append
an agent_runs-compatible JSONL line. Output plugs straight into
evaluate_measurement_comparison.py as another `--agent`.

Example:
  AGENT_API_KEY=sk-... python toolkit/run_controller_batch.py \
      --controller react \
      --input-csv ./data/output/match/ct_lung_dataset/baseline_input.csv \
      --output-jsonl lidc/qwen2.5-vl-7b-instruct/agent_runs/ReAct_outputs.jsonl \
      --limit 5           # dry-run first
"""
from __future__ import annotations

import argparse
import csv
import json
import queue
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from toolkit.controllers.base import (  # noqa: E402
    DEFAULT_TOOLS,
    LEGACY_FULL_TOOLS,
    build_messages_from_baseline,
)


def make_controller(name: str, tool_profile: str):
    tool_names = LEGACY_FULL_TOOLS if tool_profile == "legacy_full" else DEFAULT_TOOLS
    if name == "react":
        from toolkit.controllers.react import ReActController
        return ReActController(tool_names=tool_names)
    if name == "mmcaliper":
        from toolkit.controllers.mmcaliper import MMCaliperController
        return MMCaliperController(tool_names=tool_names)
    # reflexion / medagents land here once implemented
    raise ValueError(f"Unknown controller: {name!r} (available: react, mmcaliper)")


def load_index_filter(path: Path, column: str) -> set[int]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if column not in (reader.fieldnames or []):
            raise ValueError(f"{path} is missing index column {column!r}")
        return {int(row[column]) for row in reader if str(row.get(column, "")).strip()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--controller", required=True, choices=["react", "mmcaliper"],
                    help="control scaffold to run")
    ap.add_argument("--tool-profile", choices=["no_fine", "legacy_full"], default="no_fine",
                    help="no_fine is the new main protocol; legacy_full keeps zoom_for_measurement")
    ap.add_argument("--input-csv", type=Path, required=True)
    ap.add_argument("--output-jsonl", type=Path, required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None,
                    help="process only the first N samples (dry-run/debug)")
    ap.add_argument("--workers", type=int, default=1,
                    help="concurrent API workers (each gets its own controller)")
    ap.add_argument("--resume", action="store_true",
                    help="skip sample_index values already present in output jsonl")
    ap.add_argument("--index-csv", type=Path, default=None,
                    help="optional CSV listing exact sample_index values to run")
    ap.add_argument("--index-column", default="legacy_sample_index",
                    help="column in --index-csv containing sample_index values")
    args = ap.parse_args()

    messages = build_messages_from_baseline(args.input_csv)
    subset = list(enumerate(messages))
    index_filter = None
    if args.index_csv is not None:
        index_filter = load_index_filter(args.index_csv, args.index_column)
        subset = [(i, m) for (i, m) in subset if i in index_filter]
    subset = subset[args.start:]
    if args.limit is not None:
        subset = subset[:args.limit]

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    # Resume: skip indices already written (concurrency-safe re-runs).
    done: set[int] = set()
    if args.resume and args.output_jsonl.exists():
        for line in args.output_jsonl.open():
            try:
                done.add(json.loads(line)["sample_index"])
            except Exception:
                pass
        subset = [(i, m) for (i, m) in subset if i not in done]

    index_msg = f"  index_filter={len(index_filter)}" if index_filter is not None else ""
    print(f"controller={args.controller}  tool_profile={args.tool_profile}  workers={args.workers}"
          f"{index_msg}  to_run={len(subset)}  already_done={len(done)}  output={args.output_jsonl}")

    # Pre-build one controller per worker BEFORE threads start: prepare_function_list
    # mutates the global TOOL_REGISTRY, so construction must be serialized.
    pool: "queue.Queue" = queue.Queue()
    for _ in range(max(1, args.workers)):
        pool.put(make_controller(args.controller, args.tool_profile))

    write_lock = threading.Lock()
    counters = {"ok": 0, "err": 0}

    def worker(item):
        idx, message = item
        ctrl = pool.get()
        try:
            return ctrl.make_record(idx, message)
        finally:
            pool.put(ctrl)

    mode = "a" if (args.start or args.resume) else "w"
    with args.output_jsonl.open(mode, encoding="utf-8") as f:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            futures = [ex.submit(worker, item) for item in subset]
            for n, fut in enumerate(as_completed(futures), 1):
                record = fut.result()
                with write_lock:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    f.flush()
                    counters["err" if record["error"] else "ok"] += 1
                if n % 20 == 0 or n == len(subset):
                    print(f"progress {n}/{len(subset)}  "
                          f"ok={counters['ok']} err={counters['err']}", flush=True)

    print(f"\nDone. ok={counters['ok']} err={counters['err']} output={args.output_jsonl}")


if __name__ == "__main__":
    main()
