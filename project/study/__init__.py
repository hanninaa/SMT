"""Reproducible evaluation utilities for the nodule-measurement study."""

from .config import EvaluationConfig
from .metrics import annotate_rows, summarize
from .selective import risk_coverage_curve

__all__ = [
    "EvaluationConfig",
    "annotate_rows",
    "summarize",
    "risk_coverage_curve",
]
