"""Causal frame selection on a fixed grid of mandatory observations."""
import numpy as np


def anchors(n):
    """Frame zero initializes CUT3R. The other anchors align all trajectories."""
    if n < 30 or n % 10:
        raise ValueError("Use a multiple of 10 with at least 30 frames")
    return np.r_[0, 9:n:10]


def interval_slots(boundaries, budget):
    """Allocate extra frames proportionally to the lengths of the intervals."""
    extra = budget - len(boundaries)
    lengths = np.diff(boundaries)
    if not 0 <= extra <= (lengths - 1).sum():
        raise ValueError("Budget must cover all anchors and fit in the clip")
    slots = np.zeros_like(lengths)
    for _ in range(extra):
        priority = np.where(slots < lengths - 1, lengths / (slots + 1), -np.inf)
        slots[np.argmax(priority)] += 1
    return slots


def decisions(motion, frames, budget, method="holt", alpha=.5, beta=.2, phi=.85):
    """Yield the decision at t before consuming t+1. Each value is LK motion in pixels."""
    fixed = anchors(frames)
    quotas = interval_slots(fixed, budget)
    if method not in ("holt", "grid") or not all(0 <= x <= 1 for x in (alpha, beta, phi)):
        raise ValueError("Invalid selector or Holt coefficients")
    level, trend = None, 0.
    window, used, seen = 0, 0, 0.
    for t, value in enumerate(motion):
        if t >= frames or not np.isfinite(value) or value < 0:
            raise ValueError("Invalid motion series")
        if t == 0:
            yield True
            continue
        start, end = fixed[window:window + 2]
        quota = quotas[window]
        if method == "holt":
            previous = value if level is None else level
            level = alpha * value + (1 - alpha) * (previous + phi * trend)
            trend = beta * (level - previous) + (1 - beta) * phi * trend
        if t == end:
            # Only the interval counters reset. Holt keeps its history.
            window += 1
            used, seen = 0, 0.
            yield True
            continue
        seen += value
        remaining = end - t
        if used == quota:
            yield False
            continue
        # Choose the nearest time quantile on the grid or during a stationary shot.
        take = (2 * (t - start) + 1) * (quota + 1) >= 2 * (used + 1) * (end - start)
        if method == "holt":
            damping = np.cumsum(phi ** np.arange(1, remaining + 1))
            forecast = np.maximum(level + trend * damping, 0.)
            total = seen + forecast.sum()
            if total > 0:
                take = (seen + .5 * forecast[0]) / total >= (used + 1) / (quota + 1)
        if take or remaining == quota - used:
            used += 1
            yield True
        else:
            yield False
    if window != len(quotas):
        raise ValueError("Incomplete motion series")


def select(motion, budget, method="holt", **holt):
    mask = list(decisions(motion, len(motion), budget, method, **holt))
    return np.flatnonzero(mask)
