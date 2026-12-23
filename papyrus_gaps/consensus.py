"""Relate changes of direction to motion in connected bundles, with no labels."""

import numpy as np
from scipy.spatial.distance import cdist

from .geometry import norm


def consensus(slab, ic, jc, a, b, u, v, p, mid_a, mid_b):
    # A fiber on the same layer should undergo related changes in slope.
    # Use soft geometric matches only, before any supervised scoring.
    confidence = np.max(p, axis=1)
    first = np.argmax(p, axis=1)
    ok = confidence > 0.06
    ii = np.where(ok)[0]
    jj = first[ok]
    vals = np.zeros((len(ic), 8))
    if len(ii):
        confidence = confidence[ok]
        extend_a = (
            a
            + u
            * ((slab.low - a[:, slab.axis]) / np.maximum(u[:, slab.axis], 0.2))[:, None]
        )
        extend_b = (
            b
            + v
            * ((slab.high - b[:, slab.axis]) / np.maximum(v[:, slab.axis], 0.2))[
                :, None
            ]
        )
        # Compare the change in tangent as well as the shift across the missing interval.
        na = extend_a[ii]
        nb = extend_b[jj]
        du = v[jj] - u[ii]
        mc = mid_b[jj] - mid_a[ii]
        d = nb - na
        for start in range(0, len(ic), 96):
            chunk = slice(start, start + 96)
            i = ic[chunk]
            j = jc[chunk]
            l = cdist(extend_a[i], na)
            r = cdist(extend_b[j], nb)
            dv1 = cdist(u[i], u[ii])
            dv2 = cdist(v[j], v[jj])
            w = confidence[None, :] * (
                (ii[None, :] != i[:, None]) & (jj[None, :] != j[:, None])
            )
            k1 = w * np.exp(-0.5 * ((l / 30) ** 2 + (dv1 / 0.35) ** 2))
            k2 = w * np.exp(-0.5 * ((r / 30) ** 2 + (dv2 / 0.35) ** 2))
            joint = np.sqrt(k1 * k2)
            den = joint.sum(1) + 1e-9
            local = joint / den[:, None]
            dc = cdist((extend_b[j] - extend_a[i]), d)
            dt = cdist(v[j] - u[i], du)
            dm = cdist(mid_b[j] - mid_a[i], mc)
            discrepancy = np.exp(
                -0.5
                * (
                    (dc / (4 + 0.22 * (l + r))) ** 2
                    + (dm / (4 + 0.17 * (l + r))) ** 2
                    + (dt / 0.32) ** 2
                )
            )
            proximity = np.minimum(l, r)
            vals[chunk, 0] = (local * discrepancy).sum(1)
            vals[chunk, 1] = np.max(joint * discrepancy, axis=1)
            vals[chunk, 2] = (joint * discrepancy).sum(1) / (
                np.sqrt(k1.sum(1) * k2.sum(1)) + 1e-9
            )
            vals[chunk, 3] = (local * dm).sum(1)
            vals[chunk, 4] = norm((mid_b[j] - mid_a[i]) - local @ mc)
            vals[chunk, 5] = norm(v[j] - u[i] - local @ du)
            vals[chunk, 6] = np.sum(local * dc / (1 + proximity), axis=1)
            vals[chunk, 7] = (local * np.log((l + 2) / (r + 2)) ** 2).sum(1)
    names = (
        "bundle_similarity",
        "bundle_best",
        "bundle_support",
        "mean_residual",
        "local_residual",
        "local_turn",
        "local_displacement",
        "local_stretch",
    )
    return dict(zip(names, vals.T, strict=True))
