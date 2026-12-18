import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from adaptive.models import AR2, PoseStream, at_time, fill, interpolate


class TestPoseStream(unittest.TestCase):
    def setUp(self):
        self.h = np.arange(1, 11) / 10
        self.t = np.arange(16) * 0.104
        self.ids = np.array([0, 3, 9, 12, 15])
        self.flow = np.arange(16 * 20, dtype=float).reshape(16, 20) * 1e-5
        self.p = np.tile(np.eye(4), (5, 1, 1))
        self.p[:, 0, 3] = [0, 1, 1.6, 1.7, 2]
        rng = np.random.default_rng(19)
        self.model = dict(seconds=self.h, forecast=rng.normal(size=(21, 60)) * 0.03,
                          current=rng.normal(size=(21, 6)) * 0.03)

    def test_all_modes_ignore_future_and_keep_measured_poses(self):
        for mode in ['velocity', 'ar2', 'forecast', 'current']:
            a = fill(self.p, self.ids, self.t, self.flow, self.model, mode)
            p, f = self.p.copy(), self.flow.copy()
            f[8:] += 5
            p[2:, :3, 3] += 8
            b = fill(p, self.ids, self.t, f, self.model, mode)
            np.testing.assert_array_equal(a[:8], b[:8])
            np.testing.assert_array_equal(a[self.ids], self.p)
            self.assertTrue(np.isfinite(a).all())

    def test_current_observation_only_affects_current_branch(self):
        for mode in ['forecast', 'current', 'ar2']:
            a = fill(self.p, self.ids, self.t, self.flow, self.model, mode)
            changed = self.flow.copy()
            changed[8] += .3
            b = fill(self.p, self.ids, self.t, changed, self.model, mode)
            self.assertEqual(np.array_equal(a[8], b[8]), mode!='current')
            if mode != 'current':
                np.testing.assert_array_equal(a[2], self.p[0])

    def test_local_displacements_are_mapped_into_world_axes(self):
        model = dict(current=np.zeros((21, 6)), seconds=self.h)
        model['current'][-1, 0] = 3.
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler('z', 90, degrees=True).as_matrix()
        stream = PoseStream('current', model)
        stream.step(0., pose, None)
        pred = stream.step(.2, None, np.zeros(20))
        np.testing.assert_allclose(pred[:3, 3], [0, .6, 0], atol=1e-14)

    def test_non_grid_and_longest_actual_elapsed(self):
        rates = self.h[:, None] * np.arange(1, 7)
        np.testing.assert_allclose(at_time(self.h, rates, .522121), .522121 * np.arange(1, 7))
        np.testing.assert_array_equal(at_time(self.h, rates, 1.), rates[-1])
        with self.assertRaises(ValueError):
            at_time(self.h, rates, 1.001)

    def test_current_uses_each_observed_pair_until_reset(self):
        weights = np.zeros((21, 6))
        weights[0, 0] = 1.
        stream = PoseStream("current", {"current": weights})
        stream.step(0., np.eye(4), None)
        flow = np.zeros(20)
        flow[0] = 2.
        self.assertAlmostEqual(stream.step(.1, None, flow)[0, 3], 2.)
        self.assertAlmostEqual(stream.step(.31, None, flow)[0, 3], 4.)
        stream.step(.4, np.eye(4), flow)
        self.assertAlmostEqual(stream.step(.5, None, flow)[0, 3], 2.)

    def test_ar2_learns_from_measurements(self):
        state = AR2()
        for i in range(10):
            v = (-1.) ** i * np.array([1., 0., 0., 0., 1., 0.])
            result = state.observe(v)
        self.assertLess(result @ v, 0)
        self.assertTrue(np.isfinite(state.observe(np.zeros(6))).all())

    def test_interpolation_uses_shortest_arc(self):
        poses = np.tile(np.eye(4), (2, 1, 1))
        poses[:, :3, :3] = Rotation.from_euler("z", [[170.], [-170.]], degrees=True).as_matrix()
        out = interpolate(poses, np.array([0, 2]), np.arange(3.))
        np.testing.assert_allclose(out[1, :3, :3], np.diag([-1., -1., 1.]), atol=1e-12)
