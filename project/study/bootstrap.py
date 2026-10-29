from __future__ import annotations

import random
from collections import defaultdict
from typing import Callable, Iterable

from .metrics import summarize


def patient_bootstrap(
    rows: Iterable[dict],
    *,
    repetitions: int = 2000,
    seed: int = 2026,
    statistic: Callable[[list[dict]], dict] = summarize,
) -> dict[str, dict[str, float]]:
    """Cluster bootstrap that resamples patients, preserving within-patient rows."""

    by_patient: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_patient[str(row["patient_id"])].append(row)
    patient_ids = sorted(by_patient)
    if not patient_ids:
        raise ValueError("Cannot bootstrap an empty dataset")

    rng = random.Random(seed)
    samples: dict[str, list[float]] = defaultdict(list)
    for _ in range(repetitions):
        selected = [rng.choice(patient_ids) for _ in patient_ids]
        replicate = [row for patient_id in selected for row in by_patient[patient_id]]
        for name, value in statistic(replicate).items():
            if isinstance(value, (int, float)) and name not in {"n", "patients"}:
                if value == value:  # exclude NaN
                    samples[name].append(float(value))

    intervals: dict[str, dict[str, float]] = {}
    for name, values in samples.items():
        values.sort()
        lo = values[int(0.025 * (len(values) - 1))]
        hi = values[int(0.975 * (len(values) - 1))]
        intervals[name] = {"lower": lo, "upper": hi}
    return intervals
