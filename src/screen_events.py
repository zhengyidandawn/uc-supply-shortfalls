"""Residual-load severity in Biewald et al. (2025), Sec. 3.2, Eq. 1 (modified Otero)."""
import numpy as np


def severity(residual, quantile=.90):
    energy = residual.sum(axis=1)
    excess = (energy - np.quantile(energy, quantile)) / energy.std(ddof=1)
    exceedances = np.flatnonzero(excess > 0)
    score = np.zeros_like(excess)
    for event in np.split(exceedances, np.flatnonzero(np.diff(exceedances) > 2) + 1):
        if event.size:
            span = slice(event[0], event[-1] + 1)
            score[span] = excess[span].sum()
    priority = np.lexsort((-energy, -score))
    return dict(event_severity=score, event_order=-np.argsort(priority), residual_energy=energy)
