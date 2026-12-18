import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from adaptive.memory import SceneBound
from adaptive.sampling import anchors, decisions, interval_slots, select


class SamplingTest(unittest.TestCase):
    def test_budget_and_anchors(self):
        signal = np.random.default_rng(13).random(200)
        fixed = anchors(len(signal))
        self.assertEqual(list(interval_slots(fixed, 60)), [1] + 19 * [2])
        for method in ("holt", "grid"):
            for budget in (21, 41, 60, 81, 199, 200):
                chosen = select(signal, budget, method)
                self.assertEqual(len(chosen), budget)
                self.assertTrue(np.isin(fixed, chosen).all())
        with self.assertRaises(ValueError):
            select(signal, 20)

    def test_stationary_scene_and_no_lookahead(self):
        zero = np.zeros(200)
        np.testing.assert_array_equal(select(zero, 60), select(zero, 60, "grid"))
        signal = np.random.default_rng(8).random(200)
        changed = signal.copy()
        changed[130:] += 100
        before = list(decisions(signal, 200, 60))
        after = list(decisions(changed, 200, 60))
        self.assertEqual(before[:130], after[:130])

    def test_scene_memory_keeps_distinct_poses(self):
        gate = SceneBound(.3)
        pose = np.eye(4)
        self.assertTrue(gate.accept(pose, 2.))
        pose[0, 3] = .58
        self.assertFalse(gate.accept(pose))
        pose[0, 3] = .61
        self.assertTrue(gate.accept(pose))
        pose[0, 3] = 0.
        self.assertFalse(gate.accept(pose))
        pose[:3, :3] = Rotation.from_euler("z", .4).as_matrix()
        self.assertTrue(gate.accept(pose))
