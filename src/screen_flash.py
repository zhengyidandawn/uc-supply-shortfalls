"""Resource-specific droughts from Lin et al. (2026). Report actual detections at native thresholds."""
import numpy as np


def spells(factors):
    daily = factors.mean(axis=1)
    threshold = np.quantile(daily, .10)
    boundaries = np.flatnonzero(np.diff(np.r_[False, daily < threshold, False])).reshape(-1, 2)
    events = [(start, stop) for start, stop in boundaries if stop - start >= 3 and start > 0]
    speeds = [daily[start-1] - daily[start] for start, stop in events]
    drought, flash = np.zeros((2, len(daily)), dtype=int)
    for (start, stop), speed in zip(events, speeds):
        drought[start:stop] = 1
        flash[start:stop] = int(speed > np.quantile(speeds, .90))
    return drought, flash
