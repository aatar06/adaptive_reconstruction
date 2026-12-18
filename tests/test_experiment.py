import csv
import io
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import yaml

from adaptive.run import run, validate
from adaptive.training import train_folds

ROOT = Path(__file__).resolve().parents[1]


class ExperimentTest(unittest.TestCase):
    def setUp(self):
        self.cfg = yaml.safe_load((ROOT / 'configs/kitti.yaml').read_text())
        self.cfg['replay'] = ROOT / self.cfg['replay']

    def test_replay_matches_report(self):
        with tempfile.TemporaryDirectory() as folder:
            self.cfg['output'] = folder
            with redirect_stdout(io.StringIO()):
                rows = {r['method']: r for r in run(self.cfg)}
            report = ROOT / 'reports/pose_second/trajectory.csv'
            with report.open() as f:
                expected = {r['method']: r for r in csv.DictReader(f)}
            for method in ('full', 'velocity', 'ar2', 'forecast', 'current', 'interpolate'):
                for metric in ('ate_m', 'lag1_rpe_m', 'lag1_rpe_deg', 'lag10_rpe_m', 'lag10_rpe_deg'):
                    self.assertAlmostEqual(rows[method][metric], float(expected[method][metric]), places=5)
            out = Path(folder) / 'replay'
            with (out / 'gap_errors.csv').open() as f:
                gaps = [r for r in csv.DictReader(f) if r['method'] == 'current']
            self.assertEqual(Counter(int(r['step']) for r in gaps), {1: 589, 2: 567, 3: 224, 4: 18, 5: 2})
            self.assertAlmostEqual(np.mean([float(r['rel_deg']) for r in gaps]),
                                   float(expected['current']['gap_mae_deg']), places=6)
            self.assertFalse((out / 'timing.csv').exists())
            with np.load(out / 'ridge_07.npz') as model:
                self.assertNotIn('07', model['train'])
                self.assertEqual(len(model['train']), 9)
                self.assertEqual(model['current'].shape, (21, 6))
                self.assertEqual(model['forecast'].shape, (21, 60))

    def test_held_out_labels_never_affect_weights(self):
        clips = {}
        for name in ('00', '07', '09'):
            with np.load(self.cfg['replay'] / (name + '.npz')) as f:
                clips[name] = dict(f)
        h = np.arange(1, 11) / 10
        before = dict(train_folds(clips, h, .1))
        clips['07']['gt'][13, 1, 3] += 10
        after = dict(train_folds(clips, h, .1))
        for mode in ('forecast', 'current'):
            np.testing.assert_array_equal(before['07'][mode], after['07'][mode])

    def test_changed_budget_rejects_wrong_cut3r_poses(self):
        self.cfg['budget'] = 41
        with np.load(self.cfg['replay'] / '00.npz') as clip:
            with self.assertRaisesRegex(ValueError, 'rgb'):
                validate(clip, self.cfg)
