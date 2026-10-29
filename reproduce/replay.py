#!/usr/bin/env python3
"""Recompute selection, measurement, end-to-end and trust from released predictions."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ['bp_prob', 'bp_fg', 'ncomp', 'largest_frac', 'area', 'fill', 'border',
            'mask_vs_bp_iou', 'area_expand', 'center_shift_px', 'feret_over_diag']


def rows(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def boolean(value):
    return str(value).lower() in {'1', 'true', 'yes'}


def tolerance(gt):
    return max(1.5, .30 * gt) if gt < 6 else max(2., .25 * gt) if gt <= 8 else max(2.5, .20 * gt)


def measurement_hit(row):
    return (boolean(row['final_posc']) and bool(row['feret_mm'])
            and abs(float(row['feret_mm']) - float(row['gt_mm'])) <= tolerance(float(row['gt_mm'])))


def cluster_ci(records, cluster, value, boots, seed):
    grouped = {}
    for row in records:
        grouped.setdefault(row[cluster], []).append(float(value(row)))
    if not grouped:
        raise ValueError('Empty evaluation cohort')
    sums = np.array([sum(v) for v in grouped.values()])
    counts = np.array([len(v) for v in grouped.values()])
    rng = np.random.default_rng(seed)
    sample = rng.integers(0, len(counts), size=(boots, len(counts)))
    estimates = sums[sample].sum(1) / counts[sample].sum(1)
    lo, hi = np.quantile(estimates, [.025, .975])
    return dict(n=len(records), patients=len(grouped), estimate=float(sums.sum() / counts.sum()),
                ci_low=float(lo), ci_high=float(hi))


def auroc(scores, labels):
    positive, negative = scores[labels == 1], scores[labels == 0]
    if not len(positive) or not len(negative):
        raise ValueError('AUROC requires both classes')
    return float(((positive[:, None] > negative).sum()
                  + .5 * (positive[:, None] == negative).sum()) / (len(positive) * len(negative)))


def numeric(value):
    try:
        return float(value)
    except (ValueError, TypeError):
        return np.nan


def gate_scores(measurements):
    def features(row):
        return [1.0 if k == 'border' and boolean(row[k]) else numeric(row.get(k)) for k in FEATURES]
    calibration = [r for r in measurements if r['split'] == 'calibration']
    test = [r for r in measurements if r['split'] == 'test']
    xc = np.array([features(r) for r in calibration])
    xt = np.array([features(r) for r in test])
    # Preserve the archived feature encoding: textual False becomes missing and
    # is filled by the calibration median. A revised encoding is a new model.
    # Archived labels follow Equation (5) of the accepted paper.
    yc = np.array([boolean(r['trusted']) for r in calibration], dtype=float)
    med = np.nanmedian(xc, axis=0); med[~np.isfinite(med)] = 0
    xc = np.where(np.isfinite(xc), xc, med)
    xt = np.where(np.isfinite(xt), xt, med)
    mu, sd = xc.mean(0), xc.std(0); sd[sd == 0] = 1
    xc, xt = (xc - mu) / sd, (xt - mu) / sd
    w, b = np.zeros(xc.shape[1]), 0.
    for _ in range(3000):
        probability = 1 / (1 + np.exp(-(xc @ w + b)))
        gradient = probability - yc
        w -= .2 * (xc.T @ gradient / len(yc) + w / len(yc))
        b -= .2 * gradient.mean()
    scores = 1 / (1 + np.exp(-(xt @ w + b)))
    scores = np.where([boolean(r['bp_ok']) for r in test], scores, 0.)
    labels = np.array([boolean(r['trusted']) for r in test], dtype=int)
    order = np.argsort(-scores, kind='stable')
    curve = []
    for coverage in [1., .8, .6, .4, .2]:
        k = max(1, round(len(test) * coverage))
        curve.append(dict(coverage=k / len(test), answered=k,
                          precision=float(labels[order[:k]].mean())))
    return dict(calibration_n=len(calibration), test_n=len(test),
                label_definition='archived_s2_trusted', auroc=auroc(scores, labels),
                risk_coverage=curve,
                parameters=dict(features=FEATURES, median=med.tolist(), mean=mu.tolist(),
                                std=sd.tolist(), weights=w.tolist(), intercept=float(b)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=ROOT / 'results/inputs')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/reproduced')
    parser.add_argument('--bootstrap', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if args.bootstrap < 100:
        parser.error('--bootstrap must be >= 100')
    source = args.inputs
    measurements = rows(source / 's2_measurements.csv')
    test = [r for r in measurements if r['split'] == 'test']
    lookup = {(r['patient_id'], r['nodule_idx']): r for r in test}
    if len(lookup) != len(test):
        raise ValueError('Duplicate physical nodule keys')
    summary = []
    def add(section, model, cohort, cluster, value):
        summary.append(dict(section=section, model=model,
                            **cluster_ci(cohort, cluster, value, args.bootstrap, args.seed)))
    for path in sorted(source.glob('armc_*_test.csv')):
        model = path.name[len('armc_'):-len('_test.csv')]
        cohort = rows(path)
        parsed = [r for r in cohort if r['pick'] != '']
        # Match the archived paper protocol, while reporting parse failures.
        add('selection_parsed', model, parsed, 'patient_id', lambda r: int(r['hit']))
        add('selection_all', model, cohort, 'patient_id', lambda r: int(r['hit']) if r['pick'] else 0)
        for row in parsed:
            key = (row['patient_id'], row['target'])
            if key not in lookup:
                raise ValueError(f'Missing measurement for {key}')
        add('end_to_end_archived', model, parsed, 'patient_id',
            lambda r: int(r['hit']) * boolean(lookup[(r['patient_id'], r['target'])]['trusted']))
        add('end_to_end_equation5', model, parsed, 'patient_id',
            lambda r: int(r['hit']) * measurement_hit(lookup[(r['patient_id'], r['target'])]))
    add('measurement_equation5', 'fixed', test, 'patient_id', measurement_hit)
    trust = gate_scores(measurements)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'summary.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(summary)
    (args.output / 'trust.json').write_text(json.dumps(trust, indent=2) + '\n')
    provenance = dict(seed=args.seed, bootstrap=args.bootstrap,
                      inputs={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in sorted(source.glob('*.csv'))})
    (args.output / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    for r in summary:
        if r['section'] in {'selection_parsed', 'measurement_equation5'}:
            print(f"{r['section']:25} {r['model']:30} n={r['n']:4} "
                  f"{100*r['estimate']:.1f}% [{100*r['ci_low']:.1f}, {100*r['ci_high']:.1f}]")
    print(f"Trust AUROC: {trust['auroc']:.3f}; outputs: {args.output}")


if __name__ == '__main__':
    main()
