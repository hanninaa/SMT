from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvaluationConfig:
    """Paper metric configuration.

    The default size-dependent tolerances follow Equation (5) of the paper. Sensitivity experiments should instantiate this class with other
    localization thresholds; tolerance variants can be supplied in the input
    CSV through a `tolerance_mm` column.
    """

    iou_threshold: float = 0.10
    gt_coverage_threshold: float = 0.50
    minimum_gt_mm: float = 3.0

    def tolerance_mm(self, gt_mm: float) -> float:
        if gt_mm < 6.0:
            return max(1.5, 0.30 * gt_mm)
        if gt_mm <= 8.0:
            return max(2.0, 0.25 * gt_mm)
        return max(2.5, 0.20 * gt_mm)

    @staticmethod
    def size_bucket(gt_mm: float) -> str:
        if gt_mm < 5.0:
            return "small"
        if gt_mm < 13.0:
            return "medium"
        return "big"
