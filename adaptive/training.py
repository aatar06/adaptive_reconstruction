"""Train the two Ridge models on entire drives, keeping the test drive separate."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .metrics import sim3
from .models import fit_ridge
from .sampling import anchors


def gaps(ids, frames):
    """For each skipped frame, find the previous CUT3R measurement."""
    skipped = np.setdiff1d(np.arange(frames), ids)
    return ids[np.searchsorted(ids, skipped) - 1], skipped


def examples(clip, horizons):
    """Construct local six-axis velocity labels from a training drive."""
    t, gt, ids, flow = clip["times"], clip["gt"], clip["ids"], clip["flow"]
    controls = anchors(len(t))[1:]
    # Monocular translation labels use the scale of this training drive only.
    _, scale = sim3(clip["poses"][np.searchsorted(ids, controls)], gt[controls])

    def labels(left, end_rotation, end_position, duration):
        local = gt[left, None, :3, :3].swapaxes(-1, -2)
        delta = end_position - gt[left, None, :3, 3]
        dp = (local @ delta[..., None])[..., 0] / scale
        relative = local @ end_rotation
        dr = Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec().reshape(dp.shape)
        return np.concatenate([dp, dr], axis=-1) / duration[..., None]

    # Current frame: integrate all observed flow vectors since the latest pose.
    left, right = gaps(ids, len(t))
    duration = (t[right] - t[left])[:, None]
    sums = np.cumsum(flow, axis=0, dtype=float)
    x = (sums[right] - sums[left]) / duration
    y = labels(left, gt[right, None, :3, :3], gt[right, None, :3, 3], duration)
    current = x, y[:, 0]

    # Forecast: issue all horizons from the last available image pair.
    starts = controls[:-1]
    query = t[starts, None] + horizons
    if query.max() > t[-1]:
        raise ValueError("Forecast horizon extends beyond the last KITTI frame")
    slerp = Slerp(t, Rotation.from_matrix(gt[:, :3, :3]))
    rotation = slerp(query.ravel()).as_matrix().reshape(*query.shape, 3, 3)
    position = np.stack([np.interp(query, t, p) for p in gt[:, :3, 3].T], axis=-1)
    x = flow[starts] / (t[starts] - t[starts - 1])[:, None]
    y = labels(starts, rotation, position, horizons)
    return {"current": current, "forecast": (x, y)}


def train_folds(clips, horizons, penalty):
    """One set of weights per held-out drive. No shared normalization across folds."""
    if len(clips) < 2:
        raise ValueError("Need at least two distinct drives")
    data = {name: examples(clip, horizons) for name, clip in clips.items()}
    for test in clips:
        train = [name for name in clips if name != test]
        model = dict(held_out=test, train=train, seconds=horizons)
        for mode in ("current", "forecast"):
            x, y = zip(*(data[name][mode] for name in train))
            model[mode] = fit_ridge(np.vstack(x), np.vstack(y), penalty)
        yield test, model
