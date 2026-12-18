"""Evaluate KITTI trajectories from the bundled signals or from raw RGB."""
import argparse
import csv
from pathlib import Path

import numpy as np
import yaml

from .metrics import gap_angles, scores
from .models import fill, interpolate
from .sampling import anchors, select
from .training import gaps, train_folds


def write(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validate(clip, cfg):
    n, budget = cfg["frames"], cfg["budget"]
    if clip["times"].shape != (n,) or not np.all(np.diff(clip["times"]) > 0):
        raise ValueError("Invalid frame count or timestamps")
    if clip["motion"].shape != (n,):
        raise ValueError("Expected one LK observation per frame")
    if clip["flow"].shape != (n, 20) or not np.isfinite(clip["flow"]).all():
        raise ValueError("Expected 20 flow features per frame")
    for method, prefix in [("holt", ""), ("grid", "grid_")]:
        chosen = select(clip["motion"], budget, method, **cfg["holt"])
        if not np.array_equal(chosen, clip[prefix + "ids"]):
            raise ValueError("Selection differs from recorded CUT3R inputs. Recompute with --rgb.")
        if clip[prefix + "poses"].shape != (budget, 4, 4):
            raise ValueError("Incomplete CUT3R measurements")


def reconstruct(clip, model):
    poses, ids, times = clip["poses"], clip["ids"], clip["times"]
    yield "full", clip["full"]
    yield "grid", fill(clip["grid_poses"], clip["grid_ids"], times, clip["flow"], model, "velocity")
    for method in ("velocity", "ar2", "forecast", "current"):
        yield method, fill(poses, ids, times, clip["flow"], model, method)
    yield "interpolate", interpolate(poses, ids, times)


def run(cfg, rgb=False):
    names = cfg["scenes"]
    if any(not isinstance(s, str) or not s.isdigit() for s in names):
        raise ValueError("Use quoted KITTI sequence IDs such as '00' and '07'")
    if len(set(names)) != len(names) or len(names) < 2:
        raise ValueError("Each validation fold needs a unique drive")
    n, budget = cfg["frames"], cfg["budget"]
    if not len(anchors(n)) <= budget < n:
        raise ValueError("Need enough inputs for all anchors and at least one skipped frame")
    horizons = np.array(cfg["horizons_ms"], float) / 1000
    if not len(horizons) or not np.all(np.diff(np.r_[0., horizons]) > 0):
        raise ValueError("Expected increasing positive forecast horizons")
    out = Path(cfg["output"]) / ("rgb" if rgb else "replay")
    out.mkdir(exist_ok=True, parents=True)
    if rgb:
        from .rgb import RGBExperiment

        experiment = RGBExperiment(cfg)

    clips, timings = {}, []
    for name in names:
        if rgb:
            print("Preparing KITTI", name, flush=True)
            clip, cost = experiment.prepare(name)
            timings.append(dict(clip=name, method="full", **cost))
            np.savez_compressed(out / f"{name}.npz", **clip)
        else:
            with np.load(Path(cfg["replay"]) / f"{name}.npz") as data:
                clip = dict(data)
        validate(clip, cfg)
        clips[name] = clip

    rows, errors = [], []
    controls = anchors(n)[1:]
    for name, model in train_folds(clips, horizons, cfg["ridge_penalty"]):
        clip = clips[name]
        gt, times = clip["gt"], clip["times"]
        left, right = gaps(clip["ids"], n)
        predictions = {}
        for method, poses in reconstruct(clip, model):
            if rgb and method == "current":
                live, cost = experiment.current(name, times, model)
                np.testing.assert_allclose(live, poses, rtol=1e-4, atol=1e-4)
                poses = live
                timings.append(dict(clip=name, method=method, **cost))
            predictions[method] = poses
            metrics = scores(poses, gt, times, controls, [1, 10])
            rows.append(dict(clip=name, method=method, **metrics))
            if method not in ("full", "grid"):
                angles = gap_angles(poses, gt, left, right)
                errors.extend(dict(clip=name, method=method, frame=j, left=i,
                                   step=j - i, rel_deg=angle)
                              for i, j, angle in zip(left, right, angles))
        np.savez_compressed(out / f"poses_{name}.npz", times=times, ids=clip["ids"],
                            grid_ids=clip["grid_ids"], **predictions)
        np.savez_compressed(out / f"ridge_{name}.npz", **model)

    return report(out, rows, errors, timings)


def report(out, rows, errors, timings):
    summary = []
    print("method          ATE (m)    RPE (m)    RPE (deg)")
    for method in dict.fromkeys(row["method"] for row in rows):
        group = [r for r in rows if r["method"] == method]
        avg = {k: np.mean([r[k] for r in group]) for k in group[0] if k not in ("clip", "method")}
        summary.append(dict(method=method, **avg))
        print(f"{method:12}  {avg['ate_m']:8.3f}  {avg['lag1_rpe_m']:9.3f}  {avg['lag1_rpe_deg']:10.3f}")
    write(out / "trajectory.csv", summary)
    write(out / "trajectory_by_clip.csv", rows)
    write(out / "gap_errors.csv", errors)
    if timings:
        write(out / "timing.csv", timings)
        for method in ("full", "current"):
            costs = [r for r in timings if r["method"] == method]
            active = np.mean([r["active_s"] for r in costs])
            delay = np.mean([r["delay_ms"] for r in costs])
            print(f"{method:12}  {active:.2f} s active per clip, {delay:.0f} ms mean latency")
    print("Output:", out)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/kitti.yaml"))
    parser.add_argument("--rgb", action="store_true", help="Run CUT3R on KITTI and time both methods")
    args = parser.parse_args()
    run(yaml.safe_load(args.config.read_text()), args.rgb)
