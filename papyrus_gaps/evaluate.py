"""Replay missing annotations. Never use this module in the scoring path."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .ct import path_geometry
from .data import DATA_SHA256, cubes, normalize
from .features import features
from .gaps import split
from .geometry import link_cost, marginals, norm
from .match import (
    DEFAULT_THRESHOLD,
    REVIEW_THRESHOLD,
    adjusted,
    choose,
    fit,
    logits,
    slabs,
    trace,
    training_cases,
)

CUTS = (0.0, 1.0, 1.5, 2.0, REVIEW_THRESHOLD, 3.0, DEFAULT_THRESHOLD, 4.0)
METHODS = ("nearest", "tangent", "smooth", "transport", "learned_geometry", "ct")
PATHS = ("straight", "hermite", "refined", "rounded")


def fingerprint():
    root = Path(__file__).parent
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.glob("*.py"))
    }


def k_pairs(cost, k):
    """Exact k-cardinality matching. Fill the other rows with strictly cheaper dummies."""
    a, b = cost.shape
    if not 0 <= k <= min(a, b):
        raise ValueError("Invalid quota")
    if not k:
        return []
    finite = np.isfinite(cost)
    if not finite.any():
        raise ValueError("Impossible quota")
    dummy = cost[finite].min() - 1.0
    grid = np.column_stack((cost, np.full((a, a - k), dummy)))
    row, col = linear_sum_assignment(grid)
    pairs = [(int(i), int(j)) for i, j in zip(row, col, strict=True) if j < b]
    if len(pairs) != k:
        raise RuntimeError("Wrong review quota")
    return pairs


def alternatives(slab, ends, g):
    """Costs use only visible fragments. All controls get the same review quota per case."""
    left, right = ends.left, ends.right
    a, b, u, v, _, err, _ = link_cost(left, right, 17.0)

    def project(p, t):
        dt = (slab.center - p[:, slab.axis]) / np.maximum(0.15, t[:, slab.axis])
        return p + dt[:, None] * t

    geometry, _ = adjusted(g)
    return {
        "nearest": cdist([p[0] for p in left], [p[0] for p in right]),
        "tangent": cdist(project(a, u), project(b, v)),
        "smooth": err,
        "transport": -marginals(err, penalty=4.3, beta=1.4, iterations=15),
        "learned_geometry": -geometry,
    }


def at_arclength(points, t):
    s = np.r_[0.0, np.cumsum(norm(np.diff(points, axis=0)))]
    if not s[-1] > 0:
        raise ValueError("Zero-length curve")
    return np.column_stack([np.interp(s[-1] * t, s, c) for c in points.T])


def profile(line, target):
    t = np.linspace(0, 1, 25)[1:-1]
    return norm(at_arclength(line, t) - at_arclength(target, t))


def save_csv(path, rows, columns=None):
    with path.open("x", newline="", encoding="utf-8") as stream:
        out = csv.DictWriter(stream, fieldnames=columns or list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def assess(cube, slab, image, models):
    """Run both scorers before using any hidden identity or trajectory."""
    ends, truth = split(cube.scene, slab)
    shape = (len(ends.left), len(ends.right))
    ij, x = features(slab, ends, image, cube.scene.origin)
    z, g = [logits(m, shape, ij, x) for m in models]
    options = choose(z, 0.0)
    broader = [p for p in options if p.score >= REVIEW_THRESHOLD]
    lines = trace(ends, broader, image, cube.scene.origin)
    baselines = alternatives(slab, ends, g) if broader else {}
    quota = {}
    for t in (DEFAULT_THRESHOLD, REVIEW_THRESHOLD):
        items = [(r.left, r.right) for r in broader if r.score >= t]
        matched = {name: k_pairs(C, len(items)) for name, C in baselines.items()}
        matched["ct"] = items
        quota[t] = matched
    # Only after matching and curve reconstruction may the evaluator look at identity.
    check = lambda pair: truth.matches.get(pair[0]) == pair[1]
    record = {
        "cube": cube.name,
        "axis": "xyz"[slab.axis],
        "width": int(slab.width),
        "left": shape[0],
        "right": shape[1],
        "crossings": truth.crossings,
        "eligible": len(truth.matches),
        "candidates": len(ij),
        "retained": sum(int(check(p)) for p in ij),
    }
    curve = []
    for method, pred in (("ct", options), ("learned_geometry", choose(g, 0.0))):
        for t in CUTS:
            selected = [r for r in pred if r.score >= t]
            curve.append(
                {
                    "cube": cube.name,
                    "axis": record["axis"],
                    "width": record["width"],
                    "method": method,
                    "cut": t,
                    "eligible": len(truth.matches),
                    "suggestions": len(selected),
                    "correct": sum(check((p.left, p.right)) for p in selected),
                }
            )
    summary = []
    local = []
    dist = []
    for t in (DEFAULT_THRESHOLD, REVIEW_THRESHOLD):
        links = quota[t]
        for name in METHODS:
            pairs = links.get(name, [])
            hits = sum(check(p) for p in pairs)
            unmatched = sum(
                i not in truth.matches or j not in truth.matches.values()
                for i, j in pairs
            )
            summary.append(
                dict(
                    **record,
                    cut=t,
                    method=name,
                    suggestions=len(pairs),
                    correct=hits,
                    invalid_endpoint=unmatched,
                    wrong_partner=len(pairs) - hits - unmatched,
                )
            )
        for idx, (i, j) in enumerate(links["ct"]):
            # Metrics are conditional on correct identity and at least one interior vertex.
            target = truth.paths.get((i, j))
            known = target is not None and np.any(
                (target[1:-1, slab.axis] > slab.low)
                & (target[1:-1, slab.axis] < slab.high)
            )
            line = lines[idx]
            a, b = ends.left[i], ends.right[j]
            reference = [a[0].tolist(), b[0].tolist()]
            if known:
                hermite = path_geometry([a], [b])[0][0]
                versions = (np.array(reference), hermite, line, np.rint(line))
                for name, path in zip(PATHS, versions, strict=True):
                    err = profile(path, target)
                    dist.append(
                        {
                            "cube": cube.name,
                            "axis": record["axis"],
                            "width": record["width"],
                            "cut": t,
                            "index": idx + 1,
                            "method": name,
                            "mean_error": float(np.mean(err)),
                            "within_two": int((err <= 2.0).sum()),
                            "samples": len(err),
                        }
                    )
            if t == REVIEW_THRESHOLD:
                local.append(
                    {
                        "cube": cube.name,
                        "axis": record["axis"],
                        "width": record["width"],
                        "rank": idx + 1,
                        "score": broader[idx].score,
                        "left": i,
                        "right": j,
                        "correct": bool(target is not None),
                        "has_hidden_vertex": bool(known),
                        "left_xyz": a[:8].tolist(),
                        "right_xyz": b[:8].tolist(),
                        "review_xyz": line.tolist(),
                        "target_xyz": None if target is None else target.tolist(),
                    }
                )
    by_method = {
        name: [[i, j] for i, j in pairs]
        for name, pairs in quota[DEFAULT_THRESHOLD].items()
    }
    evidence = {
        "cube": cube.name,
        "axis": record["axis"],
        "width": record["width"],
        "links": local,
        "choices": by_method,
        "matches": [[i, j] for i, j in truth.matches.items()],
        "left": [path[:6].tolist() for path in ends.left],
        "right": [path[:6].tolist() for path in ends.right],
    }
    return summary, curve, dist, evidence


def aggregate(rows, dist):
    table = []
    for cut in (DEFAULT_THRESHOLD, REVIEW_THRESHOLD):
        for method in METHODS:
            sample = [r for r in rows if r["method"] == method and r["cut"] == cut]
            totals = {
                key: sum(r[key] for r in sample)
                for key in (
                    "crossings",
                    "eligible",
                    "retained",
                    "suggestions",
                    "correct",
                    "invalid_endpoint",
                    "wrong_partner",
                )
            }

            def ratio(k, totals=totals):
                return totals["correct"] / totals[k] if totals[k] else None

            table.append(
                dict(
                    cut=cut,
                    method=method,
                    **totals,
                    precision=ratio("suggestions"),
                    recall=ratio("eligible"),
                    all_crossings=ratio("crossings"),
                )
            )
    curves = []
    for cut in (DEFAULT_THRESHOLD, REVIEW_THRESHOLD):
        for method in PATHS:
            seq = [r for r in dist if r["method"] == method and r["cut"] == cut]
            if not seq:
                continue
            curves.append(
                {
                    "cut": cut,
                    "method": method,
                    "traces": len(seq),
                    "mean": float(np.mean([i["mean_error"] for i in seq])),
                    "within_two": sum(r["within_two"] for r in seq)
                    / sum(r["samples"] for r in seq),
                }
            )
    return table, curves


def benchmark(archive: Path, mode: str, out: Path):
    """Cross-validate by cube or train on all s1a and measure transfer to s5 once."""
    if mode not in ("development", "transfer"):
        raise ValueError("Select development or transfer")
    start = monotonic()
    out.mkdir(parents=True, exist_ok=False)
    training = training_cases(archive)
    stats = {
        "mode": mode,
        "archive": DATA_SHA256,
        "implementation": fingerprint(),
        "fit_scroll": "s1a",
        "cases": len(training),
        "pairs": sum(len(e.y) for e in training),
        "positives": sum(int(e.y.sum()) for e in training),
        "thresholds": [DEFAULT_THRESHOLD, REVIEW_THRESHOLD],
        "training_seconds": monotonic() - start,
    }
    (out / "config.json").write_text(json.dumps(stats, indent=2) + "\n")

    def train(exclude=None):
        return [
            fit(training, exclude=exclude, geometry_only=choice)
            for choice in (False, True)
        ]

    transfer = mode == "transfer"
    models = train() if transfer else None
    rows = []
    curve = []
    dist = []
    with (out / "review-local.jsonl").open("x", encoding="utf-8") as stream:
        for cube in cubes(archive, "s5" if transfer else "s1a"):
            if not transfer:
                models = train(cube.name)
            before = len(rows)
            image = normalize(cube.image)
            for slab in slabs(cube.scene):
                summary, thresholds, errors, traces = assess(cube, slab, image, models)
                rows.extend(summary)
                curve.extend(thresholds)
                dist.extend(errors)
                stream.write(
                    json.dumps(traces, separators=(",", ":"), allow_nan=False) + "\n"
                )
            stream.flush()
            a = aggregate(rows[before:], [])[0][len(METHODS) - 1]
            print(cube.name, a["correct"], a["suggestions"], a["eligible"], flush=True)
            del image
    save_csv(out / "cases.csv", rows)
    save_csv(out / "thresholds.csv", curve)
    save_csv(
        out / "distances.csv",
        dist,
        columns=[
            "cube",
            "axis",
            "width",
            "cut",
            "index",
            "method",
            "mean_error",
            "within_two",
            "samples",
        ],
    )
    table, paths = aggregate(rows, dist)
    data = dict(
        **stats,
        wall_seconds=monotonic() - start,
        pairs_summary=table,
        paths_summary=paths,
    )
    (out / "summary.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    for r in table:
        if r["method"] == "ct":
            print(r)
    return data
