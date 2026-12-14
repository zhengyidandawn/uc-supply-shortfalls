"""Upward adequacy deficit, Jiang et al. (2025), Eqs. 1-8. Use forecasts as the reference scenario."""
import numpy as np


def mean_positive(values):
    return values.clip(min=0).sum(axis=1) / np.maximum(1, (values > 0).sum(axis=1))


def deficit(actual, reference, initial):
    def upward(curves):
        return mean_positive(np.diff(curves, axis=1, prepend=initial[:, None]))

    ramp = upward(actual) - upward(reference)
    peak = actual.max(axis=1) - reference.max(axis=1)
    gap = actual - reference
    energy = gap.clip(min=0).sum(axis=1)
    severity = mean_positive(gap)
    return dict(adequacy=np.maximum.reduce([ramp, peak, severity]), ramp_delta=ramp,
                peak_delta=peak, mean_error=severity, positive_energy=energy)
