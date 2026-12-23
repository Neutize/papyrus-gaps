"""Construct geometry and intensity features from the visible pieces only."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

from .consensus import consensus
from .ct import profiles
from .geometry import link_cost, marginals, norm, tips, unit


def runner_up(d):
    if d.shape[1] == 1:
        return np.full(d.shape, 20.0)
    a, b = np.partition(d, 1, axis=1)[:, :2].T
    return np.where(d == a[:, None], b[:, None], a[:, None])


def agreement(edges, s=15.0):
    _, u = tips(edges, sigma=s)
    _, v = tips(edges, sigma=35.0)
    return norm(u - v), np.array([norm(np.diff(p, axis=0)).sum() for p in edges])


GEOMETRY_COLUMNS = 51
ALL_COLUMNS = 83


def features(slab, ends, image, origin):
    """Shortlist the best six at either end and reject impossible continuations."""
    left, right = ends.left, ends.right
    if not left or not right:
        return np.empty((0, 2), dtype=int), np.empty((0, ALL_COLUMNS))
    if len(left) * len(right) > 1_000_000:
        raise ValueError("More than one million tip combinations. Use a smaller ROI.")
    # Shortlist either endpoint’s six best scaled extrapolations.
    a, b, u, v, bend, dist, ell = link_cost(left, right, sigma=17.0)
    raw = cdist([p[0] for p in left], [p[0] for p in right])
    tangent = cdist(u, v)
    ta = b[None, :, :] - a[:, None, :]
    chord = unit(ta)
    ca = norm(chord - u[:, None, :])
    cb = norm(chord - v[None, :, :])
    mid_a = (
        a
        + u
        * ((slab.center - a[:, slab.axis]) / np.maximum(u[:, slab.axis], 0.15))[:, None]
    )
    mid_b = (
        b
        + v
        * ((slab.center - b[:, slab.axis]) / np.maximum(v[:, slab.axis], 0.15))[:, None]
    )
    offsets = cdist(mid_a, mid_b)
    base = dist + 0.45 * np.maximum(0, ell / slab.width - 1.9)
    rank = base.argsort(1).argsort(1)
    ic, jc = np.where(((rank < 6) | (base.argsort(0).argsort(0) < 6)) & (dist < 13))
    if not len(ic):
        return np.empty((0, 2), dtype=int), np.empty((0, ALL_COLUMNS))
    values = {}

    def raw_feature(k, f):
        values[k] = f[ic, jc]

    def symmetrical(k, p, q):
        raw_feature(k + ".low", np.minimum(p, q))
        raw_feature(k + ".high", np.maximum(p, q))

    raw_feature("cosdiff", tangent)
    raw_feature("bend", bend)
    raw_feature("mid", offsets)
    raw_feature("distance", raw)
    raw_feature("slant", ell / slab.width)
    raw_feature("heur", dist)
    symmetrical("angle", ca, cb)
    symmetrical("tilt", u[:, slab.axis, None], v[None, :, slab.axis])
    cross = np.abs((np.cross(u[:, None, :], v[None, :, :]) * chord).sum(2))
    raw_feature("skew", cross)
    for key, cost in [
        ("raw", base),
        ("tan", offsets / (ell * 0.1)),
        ("long", link_cost(left, right, 32)[5]),
        ("close", link_cost(left, right, 8)[5]),
    ]:
        raw_feature(key, cost)
        l = runner_up(cost)
        r = runner_up(cost.T).T
        symmetrical(key + ".alt", l, r)
        symmetrical(key + ".margin", l - cost, r - cost)
        raw_feature(key + ".both", l + r - 2 * cost)
    d1, g1 = agreement(left)
    d2, g2 = agreement(right)
    symmetrical("bend_in", d1[:, None], d2[None, :])
    symmetrical("support", g1[:, None], g2[None, :])
    # Projection through one endpoint, or through both via midpoint.
    residual = norm(chord - 0.5 * (u[:, None, :] + v[None, :, :]))
    raw_feature("sym", residual)
    weights = [marginals(base, 4.3, beta=k, iterations=15) for k in (0.7, 1.4, 3.0)]
    for i, p in enumerate(weights):
        raw_feature("p" + str(i), p)
    values.update(consensus(slab, ic, jc, a, b, u, v, weights[1], mid_a, mid_b))
    if len(values) != GEOMETRY_COLUMNS:
        raise RuntimeError("Geometry feature count changed")
    values.update(profiles(image, origin)(a[ic], b[jc], u[ic], v[jc]))
    data = np.column_stack(list(values.values()))
    if data.shape[1] != ALL_COLUMNS or not np.isfinite(data).all():
        raise ValueError("Invalid feature data")
    return np.column_stack((ic, jc)), data
