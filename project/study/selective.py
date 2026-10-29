from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable


def risk_coverage_curve(rows: Iterable[dict]) -> list[dict]:
    """Return per-method curves ranked by a held-out confidence score.

    Every sample must have a confidence score, including samples rejected at the
    method's default operating point. Higher confidence means more measurable.
    Risk is one minus trusted precision among the selected prefix.
    """

    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[str(row["method"])].append(row)

    output: list[dict] = []
    for method, items in sorted(groups.items()):
        ranked = sorted(
            (
                row
                for row in items
                if row.get("confidence") is not None
                and row.get("candidate_trusted") is not None
            ),
            key=lambda row: float(row["confidence"]),
            reverse=True,
        )
        trusted_so_far = 0
        for rank, row in enumerate(ranked, start=1):
            trusted_so_far += int(bool(row["candidate_trusted"]))
            precision = trusted_so_far / rank
            output.append(
                {
                    "method": method,
                    "selected_n": rank,
                    "total_n": len(items),
                    "coverage": rank / len(items),
                    "trusted_precision": precision,
                    "risk": 1.0 - precision,
                    "threshold": float(row["confidence"]),
                }
            )
    return output


def aurc(curve: Iterable[dict]) -> dict[str, float]:
    groups: dict[str, list[float]] = defaultdict(list)
    for row in curve:
        groups[str(row["method"])].append(float(row["risk"]))
    return {
        method: (sum(risks) / len(risks) if risks else math.nan)
        for method, risks in groups.items()
    }
