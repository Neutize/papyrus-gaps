"""Fit on Scroll 1 only and rank mutually compatible continuations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from .ct import proposals
from .data import WIDTHS, check_shape, cubes, normalize
from .features import ALL_COLUMNS, GEOMETRY_COLUMNS, features, runner_up
from .gaps import Ends, Slab, split
from .geometry import global_pairs
from .nml import Scene

DEFAULT_THRESHOLD = 3.5
REVIEW_THRESHOLD = 2.5


@dataclass(frozen=True)
class Example:
    cube: str
    x: np.ndarray
    y: np.ndarray


@dataclass(frozen=True)
class Link:
    left: int
    right: int
    score: float
    raw: float
    alternative: float | None


@dataclass(frozen=True)
class Result:
    slab: Slab
    ends: Ends
    candidates: int
    links: list[Link]
    lines: np.ndarray


def slabs(scene: Scene):
    for axis, middle in enumerate(scene.origin + scene.size / 2):
        for width in WIDTHS:
            yield Slab(axis, float(middle), width)


def training_cases(archive: Path) -> list[Example]:
    """Return the design matrix on all five s1a cubes. Coordinates and labels stay separate."""
    result = []
    for cube in cubes(archive, "s1a"):
        image = normalize(cube.image)
        for slab in slabs(cube.scene):
            tips, truth = split(cube.scene, slab)
            pairs, x = features(slab, tips, image, cube.scene.origin)
            y = np.array(
                [int(truth.matches.get(i) == j) for i, j in pairs], dtype=np.uint8
            )
            result.append(Example(cube.name, x, y))
    return result


def fit(cases: list[Example], *, exclude: str | None = None, geometry_only=False):
    selected = [case for case in cases if case.cube != exclude]
    if not selected or not all(c.cube.startswith("s1a_") for c in selected):
        raise ValueError("Fit only on the s1a development cubes")
    f = GEOMETRY_COLUMNS if geometry_only else ALL_COLUMNS
    x = np.vstack([c.x[:, :f] for c in selected])
    y = np.concatenate([c.y for c in selected])
    if len(set(y)) != 2:
        raise ValueError("Training requires both classes")
    model = HistGradientBoostingClassifier(
        max_iter=85,
        max_leaf_nodes=10,
        l2_regularization=2.0,
        learning_rate=0.08,
        random_state=42,
        early_stopping=False,
    )
    with threadpool_limits(limits=1):
        model.fit(x, y)
    return model


def logits(model, shape, pairs, x):
    """Predict scores for the shortlist only. Negative infinity means unavailable."""
    z = np.full(shape, -np.inf)
    if len(pairs):
        with threadpool_limits(limits=1):
            z[tuple(pairs.T)] = model.decision_function(x[:, : model.n_features_in_])
    return z


def adjusted(z):
    if z.ndim != 2 or not min(z.shape):
        return z.copy(), z.copy()
    # Either end may have a better partner. Suppress both types of ambiguity.
    alt_l = -runner_up(-z) if z.shape[1] > 1 else np.full_like(z, -np.inf)
    alt_r = -runner_up(-z.T).T if z.shape[0] > 1 else np.full_like(z, -np.inf)
    rival = np.maximum(alt_l, alt_r)
    return z - 0.75 * np.logaddexp(0.0, rival), rival


def choose(z, threshold=DEFAULT_THRESHOLD):
    """Maximize total positive logit, then abstain on ambiguous links. No rematching."""
    if z.ndim != 2:
        raise ValueError("Expected a matrix of candidate scores")
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Invalid threshold")
    if not z.size:
        return []
    if np.isnan(z).any() or np.isposinf(z).any():
        raise ValueError("Non-finite prediction")
    score, rival = adjusted(z)
    selected = []
    for i, j, raw in global_pairs(-z, 0.0):
        if score[i, j] >= threshold:
            other = float(rival[i, j]) if np.isfinite(rival[i, j]) else None
            selected.append(Link(i, j, float(score[i, j]), float(raw), other))
    return sorted(selected, key=lambda r: (-r.score, r.left, r.right))


def trace(ends, links, image, origin):
    a = [ends.left[c.left] for c in links]
    b = [ends.right[c.right] for c in links]
    return proposals(a, b, image, origin)


def suggest(
    model, scene: Scene, image: np.ndarray, slab: Slab, threshold=DEFAULT_THRESHOLD
) -> Result:
    """Input image is the raw CT inside scene's bounding box. Return a review overlay only."""
    check_shape(image.shape, scene)
    raw = normalize(image)
    ends, _ = split(scene, slab)
    pairs, x = features(slab, ends, raw, scene.origin)
    z = logits(model, (len(ends.left), len(ends.right)), pairs, x)
    links = choose(z, threshold)
    lines = trace(ends, links, raw, scene.origin)
    return Result(slab, ends, len(pairs), links, lines)
