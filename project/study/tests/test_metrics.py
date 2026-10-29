from __future__ import annotations

import unittest

from study.config import EvaluationConfig
from study.io import apply_gt_inclusion_criteria
from study.metrics import annotate_rows, summarize
from study.selective import aurc, risk_coverage_curve


class MetricTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = annotate_rows(
            [
                {"sample_id": "a", "patient_id": "p1", "method": "m", "gt_mm": 4.0,
                 "answered": True, "pred_mm": 4.5, "loc_iou": 0.2,
                 "gt_coverage": 0.3, "confidence": 0.9, "tolerance_mm": None},
                {"sample_id": "b", "patient_id": "p2", "method": "m", "gt_mm": 10.0,
                 "answered": True, "pred_mm": 10.5, "loc_iou": 0.0,
                 "gt_coverage": 0.1, "confidence": 0.2, "tolerance_mm": None},
                {"sample_id": "c", "patient_id": "p3", "method": "m", "gt_mm": 15.0,
                 "answered": False, "pred_mm": None, "loc_iou": None,
                 "gt_coverage": None, "confidence": 0.1, "tolerance_mm": None},
            ],
            EvaluationConfig(),
        )

    def test_summary(self) -> None:
        result = summarize(self.rows)
        self.assertAlmostEqual(result["coverage"], 2 / 3)
        self.assertAlmostEqual(result["pos_correct"], 1 / 3)
        self.assertAlmostEqual(result["tms"], 1 / 3)
        self.assertAlmostEqual(result["answered_precision"], 1 / 2)
        self.assertAlmostEqual(result["mae_a2_mm"], 0.5)

    def test_risk_coverage(self) -> None:
        curve = risk_coverage_curve(self.rows)
        self.assertEqual(len(curve), 2)
        self.assertEqual(curve[0]["trusted_precision"], 1.0)
        self.assertAlmostEqual(aurc(curve)["m"], (0.0 + 0.5) / 2)

    def test_gt_inclusion_rule(self) -> None:
        included, excluded = apply_gt_inclusion_criteria(
            [{"gt_mm": 2.9}, {"gt_mm": 3.0}, {"gt_mm": 4.0}],
            minimum_gt_mm=3.0,
        )
        self.assertEqual(len(included), 2)
        self.assertEqual(len(excluded), 1)


if __name__ == "__main__":
    unittest.main()
