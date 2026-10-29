# Evaluation conventions

## Cohorts and outputs

- Selection: 397 queries, 76 test patients, referencing 194 physical nodules.
- Measurement: 424 physical nodules, 142 test patients.
- Gate calibration: 143 physical nodules from calibration patients only.
- Canonical patient split: 400 train / 100 calibration / 374 test.

`summary.csv` contains rates in [0,1]; each row records its denominator and patient count. Parsed and all-query selection scores are both reported. Invalid selections count as failures in the all-query score.

End-to-end success is selection correctness AND target measurement success. This release evaluates the main Qwen3.5-Plus selector, fixed measurement pipeline and geometric trust gate.

## Measurement

PosC = predicted/reference box IoU >= 0.1 OR reference-box coverage >= 0.5. TMS requires PosC and absolute diameter error within Equation (5) of the supplied accepted PDF:

```text
d < 6 mm:       max(1.5, 0.30*d)
6 <= d <= 8 mm: max(2.0, 0.25*d)
d > 8 mm:       max(2.5, 0.20*d)
```

The fixed pipeline achieves 54.5% TMS on 424 test nodules using Equation (5). Some size-stratified numbers in the paper use an earlier, stricter tolerance; this release follows Equation (5) consistently.

## Trust

`replay.py` refits the archived full-calibration geometric gate and recomputes the 0.875 test AUROC and descriptive risk–coverage curves. Coverage cutoffs on a test-set ranking describe that curve; they are not deployment thresholds.

`calibrate_gate.py` implements Section 4.3's five-fold **patient-grouped** calibration. Each fold fits its own imputation, standardization and logistic regression. The threshold maximizes calibration OOF coverage subject to >=80% OOF precision; it is fixed before scoring test data. The refitted model achieves approximately 45.0% test coverage and 84.8% answered precision with this release's deterministic folds. No historical locked threshold was available to compare against.

For numeric replay the archived feature encoding is preserved: the textual `False` border feature is treated as missing and imputed with the calibration median. Changing it to zero would change the model and its AUROC. This convention is explicit in both scripts. Localization failures receive score zero and are always rejected by thresholded reporting.

## Confidence intervals and reproducibility

Patient-bootstrap means resampling patients with replacement and including all their observations. The release uses NumPy's generator with seed 0, 2,000 replicates and percentile intervals. The original analysis used Python's random generator and different call orders, so finite-bootstrap CI endpoints can differ slightly; point estimates are unchanged. Full API reruns can also differ because model revisions and original panel-shuffle process seeds were not frozen.
