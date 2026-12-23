"""CT evidence along Hermite arcs and endpoint-constrained review trajectories."""

import numpy as np
from scipy.ndimage import map_coordinates

from .geometry import norm, tips, unit


def curves(a, b, u, v, t):
    L = norm(b - a)[:, None]
    d = b - a
    p = a[:, None, :]
    m = L * u
    n = L * v
    c = 3 * d - 2 * m - n
    g = -2 * d + m + n
    t = t[None, :, None]
    x = p + t * (m[:, None, :] + t * (c[:, None, :] + t * g[:, None, :]))
    direction = unit(m[:, None, :] + t * (2 * c[:, None, :] + 3 * t * g[:, None, :]))
    return x, direction


def profiles(image, origin):
    def calc(a, b, u, v):
        if len(a) > 128:
            blocks = [
                calc(*(r[i : i + 128] for r in (a, b, u, v)))
                for i in range(0, len(a), 128)
            ]
            return {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
        t = np.linspace(0.08, 0.92, 19)
        line, vector = curves(a - origin, b - origin, u, v, t)
        # Use one frame per candidate with a first-order adjustment for bending.
        direction = unit(b - a)
        pick = np.eye(3)[np.argmin(np.abs(direction), axis=1)]
        y = unit(np.cross(vector, pick[:, None, :]))
        z = unit(np.cross(vector, y))
        theta = np.arange(8) * np.pi / 4
        ring = (
            np.cos(theta)[None, None, :, None] * y[:, :, None, :]
            + np.sin(theta)[None, None, :, None] * z[:, :, None, :]
        )

        def sample(pos):
            return evaluate(image, pos)

        center = sample(line)
        belt = sample(line[:, :, None, :] + 2 * ring)
        outside = sample(line[:, :, None, :] + 5 * ring)
        c1 = belt.mean(2)
        c2 = outside.mean(2)
        z1 = center - c2
        marg = (c1 + center) * 0.5 - c2
        profile = np.concatenate((center[..., None], belt, outside), axis=2)
        result = {}
        for key, score in [
            ("core", center),
            ("near", c1),
            ("far", c2),
            ("rel", z1),
            ("taper", marg),
            ("range", outside.std(2)),
        ]:
            result[key + "_mean"] = score.mean(1)
            result[key + "_sd"] = score.std(1)
            result[key + "_weak"] = np.partition(score, 3, axis=1)[:, 3]
        result["ring_asymmetry"] = np.abs(belt[:, :, :4] - belt[:, :, 4:]).mean((1, 2))
        result["outer_asymmetry"] = np.abs(outside[:, :, :4] - outside[:, :, 4:]).mean(
            (1, 2)
        )
        for key, x in [("all", profile), ("ring", belt), ("outer", outside)]:
            result[key + "drift"] = x.std(1).mean(1)
            result[key + "gradient"] = np.abs(np.diff(x, axis=1)).mean((1, 2))
            result[key + "contrast"] = (
                (x - x.mean(axis=2, keepdims=True)).std(1).mean(1)
            )
            corr = x - x.mean(2, keepdims=True)
            corr /= np.maximum(1.0, norm(corr)[:, :, None])
            result[key + "agree"] = norm(corr.mean(axis=1))
        return result

    return calc


def path_geometry(left, right, sigma=7.0, strength=0.6, n=29):
    _a, u = tips(left, sigma)
    _b, v = tips(right, sigma)
    pa = np.array([p[0] for p in left])
    pb = np.array([p[0] for p in right])
    t = np.linspace(0, 1, n)
    # Endpoint constrained Hermite. Blend the endpoint tangents with the chord.
    h = unit(pb - pa)
    x0, f = curves(pa, pb, h + (u - h) * strength, h + (-v - h) * strength, t)
    return x0, f


def frame(tangents):
    # Approximate parallel transport from the chord, avoiding changes of axes.
    main = unit(tangents.mean(1))
    base = np.eye(3)[np.argmin(np.abs(main), axis=1)]
    y = unit(np.cross(tangents, base[:, None, :]))
    z = unit(np.cross(tangents, y))
    return np.stack([y, z], axis=-1)


def evaluate(image, pos):
    return map_coordinates(
        image,
        np.moveaxis(pos[..., ::-1], -1, 0),
        order=1,
        output=np.float32,
        mode="nearest",
        prefilter=False,
    )


def circle(n):
    th = np.arange(n) * np.pi * 2 / n
    return np.stack([np.cos(th), np.sin(th)], axis=1)


def smooth(length, n, window=12.0, anchor=0.25):
    # Penalize second derivatives of the offsets in voxel coordinates.
    I = np.eye(n - 2)
    D = np.diff(np.eye(n), n=2, axis=0)[:, 1:-1]
    d = np.diff(np.eye(n), axis=0)[:, 1:-1]
    w = (window * (n - 1) / length)[:, None, None]
    m = (1 + anchor) * I + 0.28 * w**2 * (d.T @ d) + 0.045 * w**4 * (D.T @ D)
    return np.linalg.inv(m)


def refine(
    image,
    x,
    tangents,
    window=12.0,
    anchor=0.25,
    radius=(3.0, 2.5, 2.0, 1.5, 1.5),
    strength=0.8,
    scale=18.0,
):
    n = x.shape[1]
    basis = frame(tangents)[:, 1:-1, :, :]
    length = norm(x[:, 0] - x[:, -1])
    inverse = smooth(length, n, window, anchor)
    offsets = np.zeros((len(x), n - 2, 2))
    out = x.copy()
    u = circle(8)
    rad = np.einsum("ijkl,al->ijak", basis, u)
    for r in radius:
        # Circular mean shift, followed by a regularized 1D solve for both components.
        line = out[:, 1:-1]
        a = evaluate(image, line[:, :, None] + r * rad)
        weights = a / scale
        att = np.exp(weights - weights.max(-1, keepdims=True))
        move = (att @ u) / (1.0e-6 + att.sum(-1, keepdims=True))
        offsets = inverse @ (offsets + strength * r * move)
        out[:, 1:-1] = x[:, 1:-1] + np.einsum("ijkl,ijl->ijk", basis, offsets)
    return out


def proposals(left, right, image, origin):
    """Generate review paths for already selected pairs. Never refit endpoint coordinates."""
    if not left:
        return np.empty((0, 29, 3))
    local_l = [p - origin for p in left]
    local_r = [p - origin for p in right]
    x, directions = path_geometry(local_l, local_r)
    output = []
    for k in range(0, len(left), 96):
        sl = slice(k, k + 96)
        line = refine(image, x[sl], directions[sl])
        output.append(np.clip(line, 0.0, np.array(image.shape[::-1]) - 1) + origin)
    return np.concatenate(output)
