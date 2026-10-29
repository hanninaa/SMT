#!/usr/bin/env python3
"""Patient-grouped calibration protocol from Section 4.3; no test-set tuning."""
import argparse
import json
from pathlib import Path

import numpy as np
from replay import ROOT, FEATURES, rows, boolean, numeric, measurement_hit, auroc


def matrix(cohort):
    # Match the released historical model's feature encoding.
    return np.array([[1. if k == 'border' and boolean(r[k]) else numeric(r.get(k))
                      for k in FEATURES] for r in cohort])


def fit(x, y):
    med = np.nanmedian(x, 0); med[~np.isfinite(med)] = 0
    x = np.where(np.isfinite(x), x, med)
    mu, sd = x.mean(0), x.std(0); sd[sd == 0] = 1
    x = (x - mu) / sd
    w, b = np.zeros(x.shape[1]), 0.
    for _ in range(3000):
        p = 1 / (1 + np.exp(-(x @ w + b))); g = p - y
        w -= .2 * (x.T @ g / len(y) + w / len(y)); b -= .2 * g.mean()
    return med, mu, sd, w, b


def score(model, x, cohort):
    med, mu, sd, w, b = model
    x = (np.where(np.isfinite(x), x, med) - mu) / sd
    result = 1 / (1 + np.exp(-(x @ w + b)))
    return np.where([boolean(r['bp_ok']) for r in cohort], result, 0.)


def select_threshold(scores, labels, target):
    valid = []
    for threshold in np.unique(scores[scores > 0]):
        accepted = scores >= threshold
        if labels[accepted].mean() >= target:
            valid.append((int(accepted.sum()), float(threshold)))
    return max(valid)[1] if valid else float('inf')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--measurements', type=Path, default=ROOT / 'results/inputs/s2_measurements.csv')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/reproduced/calibrated_gate.json')
    parser.add_argument('--precision-target', type=float, default=.8)
    args = parser.parse_args()
    if not 0 < args.precision_target <= 1:
        parser.error('precision target must lie in (0,1]')
    measurements = rows(args.measurements)
    cal = [r for r in measurements if r['split'] == 'calibration']
    test = [r for r in measurements if r['split'] == 'test']
    cal_ids, test_ids = {r['patient_id'] for r in cal}, {r['patient_id'] for r in test}
    if cal_ids & test_ids:
        raise ValueError('Calibration/test patient overlap')
    if len(cal_ids) < 5:
        raise ValueError('Five-fold patient CV requires at least five calibration patients')
    x, y = matrix(cal), np.array([measurement_hit(r) for r in cal], dtype=float)
    patients = np.array(sorted(cal_ids)); np.random.default_rng(0).shuffle(patients)
    folds = np.array_split(patients, 5)
    oof = np.zeros(len(cal)); fold_sizes = []
    for patients_in_fold in folds:
        validation = np.array([r['patient_id'] in patients_in_fold for r in cal])
        training = ~validation
        model = fit(x[training], y[training])
        cohort = [r for r, included in zip(cal, validation) if included]
        oof[validation] = score(model, x[validation], cohort)
        fold_sizes.append(int(validation.sum()))
    threshold = select_threshold(oof, y, args.precision_target)
    model = fit(x, y)
    probabilities = score(model, matrix(test), test)
    labels = np.array([measurement_hit(r) for r in test], dtype=int)
    accepted = (probabilities >= threshold) & (probabilities > 0)
    cal_accepted = (oof >= threshold) & (oof > 0)
    result = dict(protocol='patient_grouped_5fold_fold_local_preprocessing',
                  precision_target=args.precision_target,
                  threshold=threshold if np.isfinite(threshold) else None,
                  threshold_none_means='abstain_all',
                  calibration_n=len(cal), test_n=len(test), fold_sizes=fold_sizes,
                  calibration_oof_auroc=auroc(oof, y),
                  calibration_oof_precision=float(y[cal_accepted].mean()) if cal_accepted.any() else None,
                  test_auroc=auroc(probabilities, labels),
                  test_coverage=float(accepted.mean()),
                  test_answered_precision=float(labels[accepted].mean()) if accepted.any() else None,
                  parameters=dict(features=FEATURES, median=model[0].tolist(), mean=model[1].tolist(),
                                  std=model[2].tolist(), weights=model[3].tolist(), intercept=float(model[4])))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'parameters'}, indent=2))


if __name__ == '__main__':
    main()
