#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .bootstrap import patient_bootstrap
from .config import EvaluationConfig
from .io import (
    apply_gt_inclusion_criteria,
    read_standard_csv,
    validate_shared_samples,
    write_csv,
)
from .metrics import annotate_rows, summarize_by_bucket, summarize_by_method
from .selective import aurc, risk_coverage_curve


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified final-paper evaluator")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--iou-threshold", type=float, default=0.10)
    parser.add_argument("--gt-coverage-threshold", type=float, default=0.50)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()

    config = EvaluationConfig(args.iou_threshold, args.gt_coverage_threshold)
    raw_rows = read_standard_csv(args.input)
    validate_shared_samples(raw_rows)
    raw_rows, excluded_rows = apply_gt_inclusion_criteria(
        raw_rows, minimum_gt_mm=config.minimum_gt_mm
    )
    rows = annotate_rows(raw_rows, config)
    summary = summarize_by_method(rows)
    bucket_summary = summarize_by_bucket(rows)
    curve = risk_coverage_curve(rows)
    aurc_by_method = aurc(curve)

    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[str(row["method"])].append(row)
    confidence_intervals = {
        method: patient_bootstrap(items, repetitions=args.bootstrap)
        for method, items in sorted(groups.items())
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "summary.csv", summary)
    write_csv(args.output_dir / "size_stratified.csv", bucket_summary)
    write_csv(args.output_dir / "risk_coverage.csv", curve)
    write_csv(args.output_dir / "excluded_samples.csv", excluded_rows)
    (args.output_dir / "statistics.json").write_text(
        json.dumps(
            {"aurc": aurc_by_method, "patient_bootstrap_95ci": confidence_intervals},
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
