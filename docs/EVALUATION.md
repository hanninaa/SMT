# Evaluation conventions

## Cohorts and outputs

- Selection: 397 queries, 76 test patients, referencing 194 physical nodules.
- Measurement: 424 physical nodules, 142 test patients.
- Gate calibration: 143 physical nodules from calibration patients only.
- Breast transfer: 332 four-candidate queries; bootstrap clusters by target patient.
- Canonical patient split: 400 train / 100 calibration / 374 test.

`summary.csv` contains rates in [0,1] and errors in mm; each row records its own denominator and patient count. Parsed and all-query selection scores are both reported. Invalid selections count as failures in the all-query score. Baselines with tied attribute scores receive fractional credit, matching the archived analysis. Independent Gemini scoring covers 313 queries, so it is not a fully paired 397-query comparison.

End-to-end success is selection correctness AND target measurement success. The random baseline is the analytic expectation `mean(1 / candidate_count)`, with patient-level bootstrap, not a single random draw. The largest-nodule heuristic uses reference diameters as in the archived comparison, not a deployed size estimator. The fine-tuned ResNet baseline is replayed from archived query-level predictions; the other baselines are recomputed from per-nodule estimates.

## Measurement

PosC = predicted/reference box IoU >= 0.1 OR reference-box coverage >= 0.5. TMS requires PosC and absolute diameter error within Equation (5) of the supplied accepted PDF:

```text
d < 6 mm:       max(1.5, 0.30*d)
6 <= d <= 8 mm: max(2.0, 0.25*d)
d > 8 mm:       max(2.5, 0.20*d)
```

This gives fixed 54.5%, ReAct 59.2%, oracle 94.3%, reproducing the Table 4 point estimates after rounding.

The supplied PDF has numerical inconsistencies: its measurement discussion quotes an oracle value of 92%, while Table 4 gives 94%; Table 3's middle/large-bin TMS values (61% / 23%) differ from Equation (5) recomputation (63.2% / 25.5%). They correspond to a stricter tolerance used by older analysis scripts. This release follows the explicitly stated Equation (5) and reports the discrepancy. It does not change predictions or labels to reproduce inconsistent numbers. The Table 3 MAE values do reproduce: approximately 0.65 / 1.35 / 3.87 mm, conditional on localized, measured nodules.

## Trust

`replay.py` refits the archived full-calibration geometric gate and recomputes the 0.875 test AUROC, MLLM judge AUROC and descriptive risk–coverage curves. Coverage cutoffs on a test-set ranking describe that curve; they are not deployment thresholds.

`calibrate_gate.py` implements Section 4.3's five-fold **patient-grouped** calibration. Each fold fits its own imputation, standardization and logistic regression. The threshold maximizes calibration OOF coverage subject to >=80% OOF precision; it is fixed before scoring test data. The refitted model achieves approximately 45.0% test coverage and 84.8% answered precision with this release's deterministic folds. No historical locked threshold was available to compare against.

For numeric replay the archived feature encoding is preserved: the textual `False` border feature is treated as missing and imputed with the calibration median. Changing it to zero would change the model and its AUROC. This convention is explicit in both scripts. Localization failures receive score zero and are always rejected by thresholded reporting.

## Confidence intervals and reproducibility

Patient-bootstrap means resampling patients with replacement and including all their observations. The release uses NumPy's generator with seed 0, 2,000 replicates and percentile intervals. The original analysis used Python's random generator and different call orders, so finite-bootstrap CI endpoints can differ slightly; point estimates are unchanged. Full API reruns can also differ because model revisions and original panel-shuffle process seeds were not frozen.
