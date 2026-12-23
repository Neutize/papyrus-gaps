"""Tangent extrapolation, local competition and one-to-one matching with abstention."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp


def norm(a):
    return np.linalg.norm(a, axis=-1)


def unit(a):
    return a / np.maximum(1e-7, norm(a))[..., None]


def tips(group, sigma):
    """Fit weighted lines in arclength measured away from each exposed tip."""
    m = []
    b = []
    for p in group:
        s = np.r_[0, np.cumsum(norm(np.diff(p, axis=0)))]
        w = np.exp(-0.5 * (s / sigma) ** 2)
        w /= w.sum()
        center = w @ s
        v = (w * (s - center)) @ (p - p[0]) / max(1.0e-12, float(w @ (s - center) ** 2))
        m.append(p[0] + (w @ (p - p[0]) - center * v))
        b.append(-v)
    return np.array(m), unit(np.array(b))


def global_pairs(d, reject):
    # Matching against an outside option at a constant per-pair penalty.
    a, b = linear_sum_assignment(np.minimum(d, reject))
    return [
        (int(i), int(j), -d[i, j])
        for i, j in zip(a, b, strict=True)
        if d[i, j] < reject
    ]


def marginals(cost, penalty=4, beta=1.4, iterations=30):
    """Sinkhorn scaling. One extra row and column take unmatched mass."""
    p, q = cost.shape
    z = np.full((p + 1, q + 1), -penalty * beta / 2, dtype=float)
    z[:p, :q] = -cost * beta
    z[-1, -1] = 0.0
    u = np.r_[np.zeros(p), np.log(q)]
    v = np.r_[np.zeros(q), np.log(p)]
    a = b = 0
    for _ in range(iterations):
        a = (u - logsumexp(z + b, axis=1))[:, None]
        b = v - logsumexp(z + a, axis=0)
    return np.exp(z + a + b)[:-1, :-1]


def link_cost(left, right, sigma=18):
    """Estimate two tangents and a dimensionless cost for each putative continuation."""
    a, u = tips(left, sigma)
    b, v = tips(right, sigma)
    v = -v
    z = b[None, :, :] - a[:, None, :]
    length = np.maximum(norm(z), 1e-8)
    t = unit(z)
    # Squared second-derivative energy of a unit-chord Hermite interpolant
    # splits into 12 times the squared tangent residual plus the squared change.
    change = norm(v[None, :, :] - u[:, None, :])
    residual = norm(t - (u[:, None, :] + v[None, :, :]) / 2.0)
    bend = np.sqrt(12 * residual**2 + change**2)
    err = np.sqrt((residual / (0.083 + 2.0 / length)) ** 2 + (change / 0.34) ** 2)
    return a, b, u, v, bend, err, length
