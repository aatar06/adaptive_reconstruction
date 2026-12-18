"""Camera motion from measured velocities or dense optical flow."""
import numpy as np
from scipy.spatial.transform import Rotation


def increments(left, right):
    """Centre displacement in world axes and rotation vector in local camera axes."""
    translation = right[:3, 3] - left[:3, 3]
    rotation = Rotation.from_matrix(left[:3, :3].T @ right[:3, :3]).as_rotvec()
    return np.r_[translation, rotation]


class AR2:
    """Two-lag autoregression. Share coefficients within XYZ, separately for rotation."""

    def __init__(self, forgetting=0.95):
        self.forgetting = forgetting
        self.weights = np.array([[1., 0.], [1., 0.]])
        self.precision = np.tile(0.5 * np.eye(2), (2, 1, 1))
        self.history = []

    def observe(self, velocity):
        v = velocity.reshape(2, 3)
        if len(self.history) == 2:
            # Only an observed next interval can provide a regression target.
            x = np.stack(self.history, axis=-1)
            for i in range(2):
                scale = np.linalg.norm(x[i])
                if scale < 1e-9:
                    continue
                design = x[i] / scale
                prior = self.forgetting * self.precision[i]
                self.precision[i] = prior + design.T @ design
                rhs = prior @ self.weights[i] + design.T @ (v[i] / scale)
                self.weights[i] = np.linalg.solve(self.precision[i], rhs)
        self.history = [v, *self.history[:1]]
        if len(self.history) == 1:
            return velocity
        return np.einsum("ijk,ik->ij", np.stack(self.history, axis=-1), self.weights).ravel()


def advance(origin, displacement, rotation_vector, fraction):
    """Centre travels in world axes. Rotate along the shortest SO(3) arc in the local frame."""
    pose = np.eye(4)
    pose[:3, 3] = origin[:3, 3] + fraction * displacement
    pose[:3, :3] = origin[:3, :3] @ Rotation.from_rotvec(fraction * rotation_vector).as_matrix()
    return pose


def fit_ridge(features, targets, penalty):
    """Ridge with separate RMS scales for global and local flow, folded into the weights."""
    x = np.asarray(features, float)
    if x.ndim != 2 or x.shape[1] != 20 or not np.isfinite(penalty) or penalty <= 0:
        raise ValueError('Expect 20 signed flow rates and a positive penalty')
    y = targets.reshape(len(x), -1)
    mu, mean = x.mean(axis=0), y.mean(axis=0)
    a = x - mu
    scale = np.ones(20)
    for block in [slice(0, 2), slice(2, 20)]:
        factor = np.sqrt((a[:, block] ** 2).sum(axis=1).mean())
        scale[block] = factor if factor > 1e-9 else 1.
    a = a / scale
    gram = a.T @ a + penalty * len(x) * np.eye(x.shape[1])
    weights = np.linalg.solve(gram, a.T @ (y - mean))
    weights /= scale[:, None]
    return np.vstack((weights, mean - mu @ weights))


def predict_rates(weights, velocity):
    return (velocity @ weights[:-1] + weights[-1]).reshape(-1, 6)


def at_time(horizons, rates, dt):
    """Interpolate *predictions from one origin*, never successive measured poses."""
    if not (0 < dt <= horizons[-1] + 1e-9):
        raise ValueError('Gap outside the trained range')
    j = int(np.searchsorted(horizons, dt))
    if j == 0:
        return rates[0]
    if j == len(horizons):
        return rates[-1]
    start, end = horizons[j - 1:j + 1]
    fraction = (dt - start) / (end - start)
    return (1 - fraction) * rates[j - 1] + fraction * rates[j]


class PoseStream:
    """Use only the latest CUT3R pose as the origin, never a reconstructed pose."""

    def __init__(self, mode, model):
        if mode not in ("velocity", "ar2", "forecast", "current"):
            raise ValueError(mode)
        self.mode = mode
        self.model = model
        self.ar = AR2() if mode == "ar2" else None
        self.previous_time = self.last_time = self.last = self.rates = None
        self.total = np.zeros(20)

    def step(self, t, pose, flow):
        dt = None if self.previous_time is None else t - self.previous_time
        if not np.isfinite(t) or (dt is not None and dt <= 0):
            raise ValueError("Invalid timestamp")
        self.previous_time = t
        if pose is not None:
            if self.mode == "forecast" and dt is not None:
                self.rates = predict_rates(self.model["forecast"], np.asarray(flow, float) / dt)
            elif self.mode in ("velocity", "ar2") and self.last is not None:
                velocity = increments(self.last, pose) / (t - self.last_time)
                self.rates = self.ar.observe(velocity) if self.ar else velocity
            self.last, self.last_time = pose, t
            self.total.fill(0.)
            return pose
        if self.last is None:
            raise ValueError("Missing initial measurement")

        elapsed = t - self.last_time
        if self.mode == "current":
            self.total += flow
            rate = predict_rates(self.model["current"], self.total / elapsed)[0]
        elif self.rates is None:
            return self.last.copy()  # No past motion at frame zero.
        elif self.mode == "forecast":
            rate = at_time(self.model["seconds"], self.rates, elapsed)
        else:
            return advance(self.last, self.rates[:3], self.rates[3:], elapsed)

        # Ridge predicts translation in the local camera frame.
        return advance(self.last, self.last[:3, :3] @ rate[:3], rate[3:], elapsed)


def fill(poses, ids, times, flow, model, mode):
    stream = PoseStream(mode, model)
    observed = dict(zip(ids, poses))
    return np.stack([stream.step(t, observed.get(i), flow[i]) for i, t in enumerate(times)])


def interpolate(poses, ids, times):
    """Delayed baseline. Use the two surrounding measurements on each interval."""
    result = np.empty((len(times), 4, 4))
    result[ids] = poses
    for i, (left, right) in enumerate(zip(ids, ids[1:])):
        delta = increments(poses[i], poses[i + 1])
        for j in range(left + 1, right):
            fraction = (times[j] - times[left]) / (times[right] - times[left])
            result[j] = advance(poses[i], delta[:3], delta[3:], fraction)
    return result
