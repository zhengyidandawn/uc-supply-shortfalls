"""Variable-duration mean below threshold and drought mass. Kittel & Schill (2026)."""
import numpy as np


def longest_first(values, threshold):
    """For each unclaimed interval find its longest sub-threshold mean, earliest first on ties."""
    prefix = np.r_[0., (values - threshold).cumsum()]
    mask = np.zeros(len(values), dtype=bool)
    remaining = [(0, len(values))]
    while remaining:
        start, stop = remaining.pop()
        if start == stop:
            continue
        before = np.maximum.accumulate(prefix[start:stop])
        left = np.searchsorted(before, prefix[start + 1:stop + 1], side='right')
        spans = np.arange(1, len(left) + 1) - left
        index = spans.argmax()
        if spans[index] <= 0:
            continue
        first, last = start + left[index], start + index + 1
        assert not mask[first:last].any() and prefix[last] < prefix[first]
        mask[first:last] = True
        remaining.extend([(start, first), (last, stop)])
    return mask


def drought_mass(portfolio):
    values = portfolio.ravel()
    masks = np.array([longest_first(values, fraction * values.mean() / 100) for fraction in range(10, 76, 5)])
    mass = masks.sum(axis=0)
    events = np.zeros_like(mass)
    boundaries = np.flatnonzero(np.diff(np.r_[False, masks[-1], False])).reshape(-1, 2)
    for start, stop in boundaries:
        events[start:stop] = mass[start:stop].sum()
    daily = (mass * masks[-1]).reshape(-1, 24).sum(axis=1)
    largest = events.reshape(-1, 24).max(axis=1)
    priority = np.lexsort((portfolio.mean(axis=1), -daily, -largest))
    return dict(drought_mass=largest, drought_hours=daily, drought_order=-np.argsort(priority))
