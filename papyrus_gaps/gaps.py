"""Construct a blind view of a slice missing from a set of polyline annotations."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby

import numpy as np

from .nml import Scene


@dataclass(frozen=True)
class Slab:
    axis: int
    center: float
    width: float
    margin: float = 14.0

    def __post_init__(self):
        if (
            self.axis not in (0, 1, 2)
            or not np.isfinite((self.center, self.width, self.margin)).all()
            or self.width <= 0
            or self.margin < 0
        ):
            raise ValueError("Invalid slab")

    @property
    def low(self) -> float:
        return self.center - self.width / 2

    @property
    def high(self) -> float:
        return self.center + self.width / 2


@dataclass(frozen=True)
class Ends:
    # Every trace starts at the endpoint facing the gap. Observations contain
    # no tree identifiers, labels, radii, timestamps or points from the slab.
    left: list[np.ndarray]
    right: list[np.ndarray]


@dataclass(frozen=True)
class Reference:
    matches: dict[int, int]
    crossings: int
    paths: dict[tuple[int, int], np.ndarray]


def supported(part: np.ndarray) -> bool:
    return (
        len(part) >= 3 and np.linalg.norm(np.diff(part, axis=0), axis=1).sum() >= 16.0
    )


def split(scene: Scene, slab: Slab) -> tuple[Ends, Reference]:
    """Hide an entire slab simultaneously, including edges which cross it without a vertex.

    Include naturally terminating and unmatched ends near the two faces. Ground truth
    connects adjacent surviving fragments in traversal order only if they lie on
    different sides and the intervening path never leaves the bounding box.
    """
    if (
        slab.low <= scene.origin[slab.axis]
        or slab.high >= scene.origin[slab.axis] + scene.size[slab.axis] - 1
    ):
        raise ValueError("Slab must leave some voxels on each side")
    sides = {-1: [], 1: []}
    truth = []
    crossings = 0
    for path in scene.paths:
        in_box = ((path >= scene.origin) & (path < scene.origin + scene.size)).all(
            axis=1
        )
        loc = path[:, slab.axis]
        side = np.where(
            in_box, np.where(loc <= slab.low, -1, np.where(loc >= slab.high, 1, 0)), 2
        )
        last_side = last_end = None
        prev_end = None
        for k, rows in groupby(range(len(side)), key=side.__getitem__):
            if k == 2:
                last_side = last_end = None
                continue
            if k == 0:
                continue
            vertices = list(rows)
            part = path[vertices]
            front = back = None
            if supported(part):
                face = slab.low if k == -1 else slab.high
                if abs(part[0, slab.axis] - face) <= slab.margin:
                    front = len(sides[k])
                    sides[k].append(part.copy())
                if abs(part[-1, slab.axis] - face) <= slab.margin:
                    back = len(sides[k])
                    sides[k].append(part[::-1].copy())
            if last_side is not None and k != last_side:
                crossings += 1
                if last_end is not None and front is not None:
                    pts = path[prev_end : vertices[0] + 1].copy()
                    truth.append(
                        (last_end, front, pts)
                        if last_side == -1
                        else (front, last_end, pts[::-1])
                    )
            last_side = k
            last_end = back
            prev_end = vertices[-1]

    # Canonicalize by visible geometry alone so NML order cannot solve the task.
    remaps = []
    for key in (-1, 1):
        order = sorted(
            range(len(sides[key])), key=lambda i: tuple(sides[key][i].ravel())
        )
        remaps.append({old: new for new, old in enumerate(order)})
        sides[key] = [sides[key][i] for i in order]
    labels = {remaps[0][a]: remaps[1][b] for a, b, _ in truth}
    paths = {(remaps[0][a], remaps[1][b]): pts for a, b, pts in truth}
    assert len(truth) == len(labels) == len(set(labels.values()))
    return Ends(sides[-1], sides[1]), Reference(labels, crossings, paths)
