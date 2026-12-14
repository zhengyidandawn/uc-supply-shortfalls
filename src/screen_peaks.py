"""Cheyette et al. (2026), Sec. 2.3.2. Map high net-load hours to calendar days."""
import numpy as np


def peak_hours(net_demand):
    hourly = net_demand.ravel()
    order = np.argsort(-hourly, kind='stable')
    greatest = net_demand.max(axis=1)
    result = dict(peak_mw=greatest)
    for count in (50, 100, 200):
        frequency = np.bincount(order[:count] // 24, minlength=len(net_demand))
        assert frequency.sum() == count
        priority = np.lexsort((-greatest, -frequency))
        result[f'peak_{count}'] = -np.argsort(priority)
        result[f'hours_{count}'] = frequency
    return result
