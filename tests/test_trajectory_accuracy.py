import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from adaptive.metrics import relative, scores


class TrajectoryAccuracyTest(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(6) * 0.1
        self.gt = np.tile(np.eye(4), (6, 1, 1))
        self.gt[:, :2, 3] = np.column_stack((np.arange(6), [0, 0, 0, 1, 1, 1]))
        self.controls = np.array([0, 2, 4])

    def test_one_similarity_transform_for_every_lag(self):
        p = self.gt.copy()
        q = Rotation.from_euler('z', 35, degrees=True).as_matrix()
        p[:, :3, :3] = q @ p[:, :3, :3]
        p[:, :3, 3] = 3 * (p[:, :3, 3] @ q.T) + 7
        v = scores(p, self.gt, self.t, self.controls, [1, 2])
        for k in ['ate_m', 'lag1_rpe_m', 'lag2_rpe_m', 'lag2_rpe_deg', 'control_rpe_m']:
            self.assertAlmostEqual(v[k], 0)
        self.assertEqual(v['lag2_pairs'], 4)
        self.assertEqual(v['control_pairs'], 2)
        self.assertAlmostEqual(v['lag2_dt_ms'], 200.)

    def test_hidden_jump_does_not_change_control_scale_or_poses(self):
        p = self.gt.copy()
        p[1, 1, 3] += 3
        v = scores(p, self.gt, self.t, self.controls, [1, 2])
        self.assertAlmostEqual(v['control_rpe_m'], 0)
        self.assertAlmostEqual(v['ate_m'], 3 / np.sqrt(6))
        self.assertAlmostEqual(v['lag1_rpe_m'], 3 * np.sqrt(2 / 5))
        self.assertAlmostEqual(v['lag2_rpe_m'], 3 / 2)

    def test_local_coordinates_and_rotations(self):
        p = self.gt.copy()
        p[1, :3, :3] = Rotation.from_euler('z', 90, degrees=True).as_matrix()
        v = scores(p, self.gt, self.t, self.controls, [1])
        self.assertAlmostEqual(v['ate_m'], 0)
        self.assertAlmostEqual(v['lag1_rpe_deg'], 90 * np.sqrt(2 / 5))
        self.assertAlmostEqual(v['lag1_rpe_m'], np.sqrt(2 / 5))
        for lag in (0, -1, len(p)):
            with self.assertRaises(ValueError):
                relative(p, lag)
