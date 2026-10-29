import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'reproduce'))
from replay import tolerance, measurement_hit
from calibrate_gate import select_threshold
import numpy as np


class ReproductionTests(unittest.TestCase):
    def test_equation5_boundaries(self):
        self.assertAlmostEqual(tolerance(5.9), 1.77)
        self.assertAlmostEqual(tolerance(6), 2.)
        self.assertAlmostEqual(tolerance(8), 2.)
        self.assertAlmostEqual(tolerance(13), 2.6)
        self.assertFalse(measurement_hit(dict(final_posc='False', feret_mm='6', gt_mm='6')))
        self.assertFalse(measurement_hit(dict(final_posc='True', feret_mm='', gt_mm='6')))

    def test_threshold_ties_and_empty_feasible_set(self):
        scores = np.array([.9, .8, .8, 0.])
        labels = np.array([1., 1., 0., 1.])
        self.assertEqual(select_threshold(scores, labels, .8), .9)
        self.assertEqual(select_threshold(scores, np.zeros(4), .8), float('inf'))

    def test_released_predictions_reproduce_paper_point_estimates(self):
        with tempfile.TemporaryDirectory() as temp:
            subprocess.run([sys.executable, str(ROOT / 'reproduce/replay.py'), '--output', temp],
                           check=True, stdout=subprocess.PIPE, text=True)
            with open(Path(temp) / 'summary.csv') as handle:
                summary = {(r['section'], r['model']): r for r in csv.DictReader(handle)}
            row = summary['selection_parsed', 'qwen3.5-plus']
            self.assertEqual(int(row['n']), 397)
            self.assertEqual(int(row['patients']), 76)
            self.assertAlmostEqual(float(row['estimate']), 282/397)
            self.assertAlmostEqual(float(summary['measurement_equation5', 'fixed']['estimate']), 231/424)
            self.assertAlmostEqual(float(summary['measurement_equation5', 'react']['estimate']), 251/424)
            self.assertAlmostEqual(float(summary['measurement_equation5', 'oracle']['estimate']), 400/424)
            trust = json.loads((Path(temp) / 'trust.json').read_text())
            self.assertAlmostEqual(trust['auroc'], .8745485947558487)
            self.assertAlmostEqual(trust['mllm_judge_auroc_archived_labels'], .8054976111970931)

    def test_test_labels_do_not_affect_calibration(self):
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            source = ROOT / 'results/inputs/s2_measurements.csv'
            with source.open() as handle:
                reader = csv.DictReader(handle); fields = reader.fieldnames; cohort = list(reader)
            changed = temp / 'changed.csv'
            for r in cohort:
                if r['split'] == 'test':
                    hit = measurement_hit(r)
                    r['feret_mm'] = str(float(r['gt_mm']) + (100 if hit else 0))
                    r['final_posc'] = 'True'
            with changed.open('w') as handle:
                writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(cohort)
            outputs = []
            for index, inputs in enumerate([source, changed]):
                output = temp / f'gate{index}.json'
                subprocess.run([sys.executable, str(ROOT/'reproduce/calibrate_gate.py'),
                                '--measurements', str(inputs), '--output', str(output)],
                               check=True, stdout=subprocess.PIPE, text=True)
                outputs.append(json.loads(output.read_text()))
            self.assertEqual(outputs[0]['threshold'], outputs[1]['threshold'])
            self.assertEqual(outputs[0]['parameters'], outputs[1]['parameters'])
            self.assertEqual(outputs[0]['calibration_n'], 143)


if __name__ == '__main__':
    unittest.main()
