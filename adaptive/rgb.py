"""KITTI RGB input and end-to-end timing. Imported only for --rgb."""
import os
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .cut3r import Cut3r
from .memory import SceneBound
from .models import PoseStream
from .sampling import decisions, select


def read_drive(root, frames):
    """KITTI odometry poses refer to cam0, images to rectified cam2."""
    paths = [root / "image_2" / f"{i:06d}.png" for i in range(frames)]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing frame {path}. Run python -m adaptive.download kitti.")
    times = np.loadtxt(root / "times.txt", max_rows=frames)
    rows = np.loadtxt(root / "poses.txt", max_rows=frames).reshape(-1, 3, 4)
    if len(times) != frames or len(rows) != frames:
        raise ValueError(f"Incomplete KITTI sequence in {root}")
    centers = {}
    for line in (root / "calib.txt").read_text().splitlines():
        if line.startswith(("P0:", "P2:")):
            key, values = line.split(":")
            p = np.fromstring(values, sep=" ").reshape(3, 4)
            centers[key] = -np.linalg.solve(p[:, :3], p[:, 3])
    gt = np.tile(np.eye(4), (frames, 1, 1))
    gt[:, :3, 3] = rows[:, :, 3] + rows[:, :, :3] @ (centers["P2"] - centers["P0"])
    gt[:, :3, :3] = Rotation.from_matrix(rows[:, :, :3]).as_matrix()
    return paths, times, gt


def gray(path, color=False):
    # Match the decoders used for the recorded LK and DIS signals.
    image = cv2.imread(str(path), cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    shape = (256, round(256 * image.shape[0] / image.shape[1]))
    resized = cv2.resize(image, shape, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY) if color else resized


def motion_steps(paths):
    """One scalar per pair for Holt. Ignore unreliable Lucas-Kanade tracks."""
    previous = None
    for path in paths:
        image = gray(path)
        value = 0.
        if previous is not None:
            points = cv2.goodFeaturesToTrack(previous, 240, .01, 5)
            if points is not None and len(points) >= 8:
                moved, ok, error = cv2.calcOpticalFlowPyrLK(
                    previous, image, points, None, winSize=(15, 15), maxLevel=3)
                valid = (ok.ravel() == 1) & (error.ravel() < 25)
                if valid.sum() >= 8:
                    value = np.median(np.linalg.norm(moved[valid] - points[valid], axis=2))
        previous = image
        yield float(value)


def pool(flow):
    """Median x,y over the whole image and nine cells, in row-major order."""
    height, width = flow.shape[:2]
    xs, ys = [np.ceil(np.arange(4) * d / 3).astype(int) for d in (width, height)]
    regions = [flow] + [flow[ys[i]:ys[i+1], xs[j]:xs[j+1]] for i in range(3) for j in range(3)]
    return np.concatenate([np.median(region.reshape(-1, 2), axis=0) for region in regions])


def dis_steps(paths):
    engine = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    previous = None
    for path in paths:
        image = gray(path, color=True)
        if previous is None:
            yield np.zeros(20, np.float32)
        else:
            yield pool(engine.calc(previous, image, None))
        previous = image


def paced(times, predictions, synchronize):
    """Measure active time and delay, including backlog but excluding idle intervals."""
    poses, active, delays = [], 0., []
    synchronize()
    origin = time.perf_counter()
    for arrival in times - times[0]:
        wait = origin + arrival - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        start = time.perf_counter()
        poses.append(next(predictions))
        synchronize()
        end = time.perf_counter()
        active += end - start
        delays.append(end - origin - arrival)
    return np.stack(poses), dict(active_s=active, delay_ms=1000 * np.mean(delays))


class RGBExperiment:
    def __init__(self, cfg):
        self.cfg = cfg
        opt = cfg["rgb"]
        self.root = Path(os.getenv("KITTI_ROOT", opt["root"])).expanduser()
        self.radius = opt["radius"]
        cv2.setNumThreads(1)
        cv2.setRNGSeed(opt["seed"])
        torch.manual_seed(opt["seed"])
        source = os.getenv("CUT3R_ROOT", opt["cut3r"])
        weights = os.getenv("CUT3R_WEIGHTS", opt["checkpoint"])
        self.net = Cut3r(Path(source).expanduser(), Path(weights).expanduser(), opt["device"])
        self.paths = {}

    def predict(self, paths):
        return self.net.predict_iter(paths, SceneBound(self.radius))

    def synchronize(self):
        if self.net.device.type == "cuda":
            torch.cuda.synchronize(self.net.device)

    def prepare(self, name):
        """Fresh CUT3R state for warmup, full baseline, grid and sparse training inputs."""
        paths, times, gt = read_drive(self.root / name, self.cfg["frames"])
        self.paths[name] = paths
        list(self.predict(paths[:2]))
        full, timing = paced(times, self.predict(paths), self.synchronize)
        motion = np.array(list(motion_steps(paths)))
        flow = np.stack(list(dis_steps(paths)))
        ids = select(motion, self.cfg["budget"], **self.cfg["holt"])
        grid_ids = select(motion, self.cfg["budget"], "grid")

        def sparse(indices):
            return np.stack(list(self.predict(paths[i] for i in indices)))

        clip = dict(times=times, gt=gt, full=full, motion=motion, flow=flow,
                    ids=ids, poses=sparse(ids), grid_ids=grid_ids, grid_poses=sparse(grid_ids))
        return clip, timing

    def current(self, name, times, model):
        """Measure the actual online method with fresh RGB, without cached poses or flow."""
        paths = self.paths[name]
        state = PoseStream("current", model)
        mask = decisions(motion_steps(paths), len(paths), self.cfg["budget"], **self.cfg["holt"])
        selected = (path if take else None for path, take in zip(paths, mask))
        observations = self.predict(selected)
        stream = (state.step(t, pose, flow)
                  for t, pose, flow in zip(times, observations, dis_steps(paths)))
        return paced(times, stream, self.synchronize)
