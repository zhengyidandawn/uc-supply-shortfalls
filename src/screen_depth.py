"""Grid-level load-shedding screen, Terren-Serrano & Ludkovski (2025), arXiv:2309.11067, Eqs. 1-10."""
import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.stats import rankdata


def curve_scores(curves, seed=20261214):
    size, hours = curves.shape
    ranks = rankdata(curves, axis=0)
    depths = 1 - abs(2 * ranks - size - 1) / size
    low, high = np.quantile(curves, [.025, .975], axis=0)
    offset = curves - curves.mean(axis=0)
    scale = np.where(offset >= 0, abs(high - curves.mean(axis=0)), abs(low - curves.mean(axis=0)))
    distance = cdist(curves, curves, 'euclidean')
    bandwidth = np.quantile(pdist(curves), .15)
    kernel = np.exp(-.5 * (distance / bandwidth)**2) / (np.sqrt(2 * np.pi) * bandwidth)
    directions = np.random.default_rng(seed).standard_normal((hours, 50))
    projection = rankdata(curves @ directions, axis=0)
    sorted_depth = np.sort(depths, axis=1)
    _, extremal = np.unique(sorted_depth, axis=0, return_inverse=True)
    return dict(ID=abs(.5 - ranks / size).mean(axis=1),
                MBD=-((ranks - 1) * (size - ranks)).mean(axis=1),
                EXD=-extremal, ERLD=-extremal,
                LID=-1 / (1 + cdist(curves, curves, 'chebyshev').mean(axis=1)),
                HMD=-kernel.mean(axis=1), DQ=(offset / scale).max(axis=1),
                RTD=abs(2 * projection - size - 1).max(axis=1) / size)


def screen(curves):
    """Keep the upper 55% by net energy, then rank the retained curves by least depth."""
    energy = curves.sum(axis=1)
    order = np.argsort(-energy, kind='stable')
    retained = np.sort(order[:int(np.ceil(.55 * len(order)))])
    results = {}
    for name, outlying in curve_scores(curves[retained]).items():
        ranking = -rankdata(-energy, method='ordinal')
        ranking[retained] = -rankdata(-outlying, method='ordinal')
        assert np.unique(ranking).size == len(order)
        results['depth_' + name] = ranking
    return results
