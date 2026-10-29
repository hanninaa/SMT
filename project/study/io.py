from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


REQUIRED_COLUMNS = {
    "sample_id",
    "patient_id",
    "method",
    "gt_mm",
    "answered",
    "loc_iou",
    "gt_coverage",
    "pred_mm",
}


def _optional_float(value: Any) -> float | None:
    if value is None or str(value).strip() == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Expected a number, got {value!r}") from exc


def _bool(value: Any) -> bool:
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "y"}:
        return True
    if normalized in {"0", "false", "no", "n"}:
        return False
    raise ValueError(f"Expected a boolean, got {value!r}")


def read_standard_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")

        rows: list[dict] = []
        for line_number, raw in enumerate(reader, start=2):
            try:
                gt_mm = _optional_float(raw["gt_mm"])
                if gt_mm is None:
                    raise ValueError("gt_mm cannot be empty")
                rows.append(
                    {
                        **raw,
                        "gt_mm": gt_mm,
                        "answered": _bool(raw["answered"]),
                        "loc_iou": _optional_float(raw["loc_iou"]),
                        "gt_coverage": _optional_float(raw["gt_coverage"]),
                        "pred_mm": _optional_float(raw["pred_mm"]),
                        "confidence": _optional_float(raw.get("confidence")),
                        "tolerance_mm": _optional_float(raw.get("tolerance_mm")),
                    }
                )
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def validate_shared_samples(rows: list[dict]) -> None:
    """Require every method to be evaluated on the exact same sample IDs."""

    by_method: dict[str, set[str]] = {}
    for row in rows:
        by_method.setdefault(str(row["method"]), set()).add(str(row["sample_id"]))
    if len(by_method) < 2:
        return
    reference_method = sorted(by_method)[0]
    reference = by_method[reference_method]
    problems: list[str] = []
    for method, sample_ids in sorted(by_method.items()):
        missing = reference - sample_ids
        extra = sample_ids - reference
        if missing or extra:
            problems.append(
                f"{method}: missing={len(missing)} extra={len(extra)} "
                f"relative to {reference_method}"
            )
    if problems:
        raise ValueError("Methods do not share one test set: " + "; ".join(problems))


def apply_gt_inclusion_criteria(rows: list[dict], *, minimum_gt_mm: float) -> tuple[list[dict], list[dict]]:
    """Apply method-independent eligibility rules before comparing methods."""

    included: list[dict] = []
    excluded: list[dict] = []
    for row in rows:
        if float(row["gt_mm"]) < minimum_gt_mm:
            excluded.append({**row, "exclusion_reason": f"gt_mm<{minimum_gt_mm:g}"})
        else:
            included.append(row)
    return included, excluded
