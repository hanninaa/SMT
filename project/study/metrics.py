from __future__ import annotations

import math
import statistics
from collections import defaultdict
from typing import Iterable

from .config import EvaluationConfig


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def annotate_rows(rows: Iterable[dict], config: EvaluationConfig) -> list[dict]:
    annotated: list[dict] = []
    for source in rows:
        row = dict(source)
        gt_mm = float(row["gt_mm"])
        prediction_available = row.get("pred_mm") is not None
        answered = bool(row["answered"]) and prediction_available
        iou = row.get("loc_iou")
        coverage = row.get("gt_coverage")
        localization_known = iou is not None or coverage is not None
        position_correct = localization_known and (
            (iou is not None and iou >= config.iou_threshold)
            or (coverage is not None and coverage >= config.gt_coverage_threshold)
        )
        tolerance = row.get("tolerance_mm")
        if tolerance is None:
            tolerance = config.tolerance_mm(gt_mm)
        abs_error = abs(float(row["pred_mm"]) - gt_mm) if prediction_available else None
        candidate_trusted = (
            bool(position_correct and abs_error <= tolerance)
            if prediction_available
            else None
        )
        trusted = bool(answered and candidate_trusted)
        row.update(
            {
                "prediction_available": prediction_available,
                "answered": answered,
                "position_correct": position_correct,
                "tolerance_mm": tolerance,
                "abs_error_mm": abs_error,
                "candidate_trusted": candidate_trusted,
                "trusted": trusted,
                "size_bucket": config.size_bucket(gt_mm),
            }
        )
        annotated.append(row)
    return annotated


def summarize(rows: Iterable[dict]) -> dict:
    items = list(rows)
    n = len(items)
    answered = [row for row in items if row["answered"]]
    pos_correct = [row for row in items if row["position_correct"]]
    trusted = [row for row in items if row["trusted"]]
    mae_a2 = [
        float(row["abs_error_mm"])
        for row in items
        if row["answered"] and row["position_correct"] and row["abs_error_mm"] is not None
    ]
    return {
        "n": n,
        "patients": len({str(row["patient_id"]) for row in items}),
        "coverage": len(answered) / n if n else math.nan,
        "pos_correct": len(pos_correct) / n if n else math.nan,
        "mae_a2_mm": _mean(mae_a2),
        "tms": len(trusted) / n if n else math.nan,
        "answered_precision": len(trusted) / len(answered) if answered else math.nan,
        "unflagged_wrong": (len(answered) - len(trusted)) / n if n else math.nan,
    }


def summarize_by_method(rows: Iterable[dict]) -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[str(row["method"])].append(row)
    return [{"method": method, **summarize(groups[method])} for method in sorted(groups)]


def summarize_by_bucket(rows: Iterable[dict]) -> list[dict]:
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(str(row["method"]), str(row["size_bucket"]))].append(row)
    return [
        {"method": method, "size_bucket": bucket, **summarize(items)}
        for (method, bucket), items in sorted(groups.items())
    ]
