"""Recount matches and recompute geometric errors from a local review log, without the model."""

from __future__ import annotations

import argparse
import csv
import json
import math
from bisect import bisect_right
from itertools import accumulate, pairwise
from pathlib import Path


def sample(points):
    lengths = list(
        accumulate((math.dist(a, b) for a, b in pairwise(points)), initial=0.0)
    )
    for j in range(1, 24):
        s = lengths[-1] * j / 24
        k = bisect_right(lengths, s)
        p = (s - lengths[k - 1]) / (lengths[k] - lengths[k - 1])
        yield tuple(
            x + (y - x) * p for x, y in zip(points[k - 1], points[k], strict=True)
        )


def distances(a, b):
    return [math.dist(l, r) for l, r in zip(sample(a), sample(b), strict=True)]


def csvrows(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def key(d):
    return (d["cube"], d["axis"], int(d["width"]))


def main(root):
    items = [
        json.loads(s) for s in (root / "review-local.jsonl").read_text().splitlines()
    ]
    rows = csvrows(root / "cases.csv")
    trace_rows = {
        (key(r), float(r["cut"]), int(r["index"]), r["method"]): r
        for r in csvrows(root / "distances.csv")
    }
    assert len(items) == len({key(r) for r in items}) == len({key(r) for r in rows})
    total = verified = 0
    for record in items:
        slab = key(record)
        truth = {tuple(pair) for pair in record["matches"]}
        links = record["links"]
        assert all(a["score"] >= b["score"] for a, b in pairwise(links))
        assert (
            len(links)
            == len({a["left"] for a in links})
            == len({a["right"] for a in links})
        )
        total += len(links)
        for r in rows:
            if key(r) != slab:
                continue
            assert int(r["eligible"]) == len(truth)
            cut = float(r["cut"])
            chosen = {(a["left"], a["right"]) for a in links if a["score"] >= cut}
            if cut == 3.5:
                control = {
                    tuple(pair) for pair in record["choices"].get(r["method"], [])
                }
                assert len(control) == len(chosen)
                if r["method"] == "ct":
                    assert chosen == control
                assert len(control & truth) == int(r["correct"])
            if r["method"] != "ct":
                continue
            assert len(chosen) == int(r["suggestions"]) and len(truth & chosen) == int(
                r["correct"]
            )
            for q, p in enumerate(links, 1):
                if p["score"] < cut:
                    continue
                pair = p["left"], p["right"]
                assert p["rank"] == q and p["correct"] == (pair in truth)
                pts = p["review_xyz"]
                ref = p["target_xyz"]
                assert all(math.isfinite(v) for pt in pts for v in pt)
                a, b = record["left"][pair[0]][0], record["right"][pair[1]][0]
                assert math.dist(pts[0], a) < 1.0e-6 and math.dist(pts[-1], b) < 1.0e-6
                if ref is None or not p["has_hidden_vertex"]:
                    continue
                assert ref[0] == a and ref[-1] == b and len(ref) > 2
                rounded = [[round(v) for v in pt] for pt in pts]
                for name, line in [
                    ("straight", [a, b]),
                    ("refined", pts),
                    ("rounded", rounded),
                ]:
                    errors = distances(line, ref)
                    t = trace_rows[slab, cut, q, name]
                    assert abs(sum(errors) / 23 - float(t["mean_error"])) < 1.0e-7
                    # Points exactly on the boundary can differ by a floating-point ulp.
                    assert (
                        sum(v < 2 - 1.0e-8 for v in errors)
                        <= int(t["within_two"])
                        <= sum(v <= 2 + 1.0e-8 for v in errors)
                    )
                    verified += 1
    assert verified == sum(k[3] != "hermite" for k in trace_rows)
    print(
        f"{len(items)} cases, {total} candidate tickets, {verified} distance rows recomputed from XYZ coordinates."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("result", type=Path)
    main(p.parse_args().result)
