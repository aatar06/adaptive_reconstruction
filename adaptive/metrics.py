"""All inputs are OpenCV camera-to-world matrices. Distances in metres, angles in degrees."""
import numpy as np
from scipy.spatial.transform import Rotation


def check_poses(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3 or x.shape[1:] != (4, 4) or not np.isfinite(x).all():
        raise ValueError("Expected finite Nx4x4 camera poses")
    r = x[:, :3, :3]
    if (not np.allclose(x[:, 3], [0, 0, 0, 1], atol=1e-5)
            or not np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=1e-3)
            or not np.allclose(np.linalg.det(r), 1, atol=1e-3)):
        raise ValueError("Invalid SE(3) matrix")
    return x


def sim3(pred, gt, fit_ids=None):
    """Fit Umeyama on specified camera centres and apply it to the whole trajectory."""
    x, y = pred[:, :3, 3], gt[:, :3, 3]
    if fit_ids is not None:
        x, y = x[fit_ids], y[fit_ids]
        if len(x) < 3 or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Need at least three valid reference centres")
    a, b = x - x.mean(0), y - y.mean(0)
    if min(np.sum(a*a), np.sum(b*b)) < 1e-12:
        raise ValueError("Cannot estimate trajectory scale on a stationary camera")
    u, s, vt = np.linalg.svd(b.T @ a)
    signs = np.array([1., 1., np.sign(np.linalg.det(u @ vt))])
    rot = (u * signs) @ vt
    scale = float(s @ signs / np.sum(a*a))
    if scale <= 1e-12:
        raise ValueError("Degenerate trajectory alignment")
    out = pred.copy()
    out[:, :3, :3] = rot @ pred[:, :3, :3]
    out[:, :3, 3] = scale * (pred[:, :3, 3] - x.mean(0)) @ rot.T + y.mean(0)
    return out, scale


def relative(poses, lag=1):
    """All overlapping increments in the start camera's coordinates."""
    if not isinstance(lag, (int, np.integer)) or not 0 < lag < len(poses):
        raise ValueError("Frame lag must be between one and N-1")
    rt = poses[:-lag, :3, :3].transpose(0, 2, 1)
    delta = poses[lag:, :3, 3] - poses[:-lag, :3, 3]
    return rt @ poses[lag:, :3, :3], np.einsum("nij,nj->ni", rt, delta)


def angular_error(a, b):
    return np.rad2deg(Rotation.from_matrix(a.transpose(0, 2, 1) @ b).magnitude())


def rmse(values):
    return float(np.sqrt(np.mean(np.square(values))))


def scores(pred, truth, times, controls, lags):
    """One fit on controls per clip. Reuse its scale for every local increment."""
    pred, truth = check_poses(pred), check_poses(truth)
    if len(pred) != len(truth) or len(truth) != len(times) or not np.all(np.diff(times) > 0):
        raise ValueError("Camera streams must match and have increasing timestamps")
    aligned, scale = sim3(pred, truth, fit_ids=controls)
    errors = np.linalg.norm(aligned[:, :3, 3] - truth[:, :3, 3], axis=1)
    out = dict(ate_m=rmse(errors), control_ate_m=rmse(errors[controls]))

    # The 19 control pairs are a subset of the 190 rolling ten-frame pairs.
    def add(key, a, b, clock, lag):
        rp, tp = relative(a, lag)
        rg, tg = relative(b, lag)
        out[key + '_pairs'] = len(tp)
        out[key + '_dt_ms'] = 1000 * np.mean(clock[lag:] - clock[:-lag])
        out[key + '_rpe_m'] = rmse(np.linalg.norm(scale * tp - tg, axis=1))
        out[key + '_rpe_deg'] = rmse(angular_error(rp, rg))

    add('control', pred[controls], truth[controls], times[controls], 1)
    for lag in lags:
        add('lag' + str(lag), pred, truth, times, lag)
    return out


def gap_angles(pred, gt, left, right):
    """Angular error from the most recent measurement to each skipped frame."""
    def turns(poses):
        return poses[left, :3, :3].transpose(0, 2, 1) @ poses[right, :3, :3]

    return angular_error(turns(pred), turns(gt))
