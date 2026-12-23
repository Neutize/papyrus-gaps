"""Check public tables with the standard library. Optionally verify a local replay."""

import argparse
import csv
import hashlib
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = (3.5, 2.5)
METHODS = ("nearest", "tangent", "smooth", "transport", "learned_geometry", "ct")
EXPECTED = {
    "development": (
        45,
        1329,
        1113,
        1109,
        [(251, 122, 226, 226, 234, 245, 250), (458, 205, 403, 407, 422, 445, 451)],
    ),
    "transfer": (
        54,
        4824,
        3748,
        3697,
        [(291, 168, 250, 246, 268, 290, 290), (763, 397, 633, 626, 673, 744, 754)],
    ),
}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_freeze():
    meta = json.loads((ROOT / "bench/freeze.json").read_text())
    assert meta["thresholds"] == list(WEIGHTS)
    assert meta["protocol_hash"] == digest(ROOT / "bench/protocol.md")
    for f, v in meta["files"].items():
        assert digest(ROOT / f) == v, f
    return meta


def read_csv(path):
    with path.open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def key(r):
    return r["cube"], r["axis"], int(r["width"])


def tot(rows, name):
    return sum(int(r[name]) for r in rows)


def check(path, meta=None, *, recorded=False):
    meta = meta or verify_freeze()
    summary = json.loads((path / "summary.json").read_text())
    assert summary["archive"] == meta["archive_sha256"]
    assert summary["fit_scroll"] == "s1a" and summary["cases"] == 45
    assert summary["pairs"] == 16065 and summary["positives"] == 1109
    assert summary["implementation"] == {
        Path(p).name: v
        for p, v in meta["files"].items()
        if p.startswith("papyrus_gaps/")
    }
    task = summary["mode"]
    n, all_crossings, eligible, retained, expected = EXPECTED[task]
    rows = read_csv(path / "cases.csv")
    budget = defaultdict(set)
    assert len(rows) == n * len(METHODS) * 2
    assert len({r["cube"] for r in rows}) == n // 9
    assert all(
        r["cube"].startswith("s1a_" if task == "development" else "s5_") for r in rows
    )
    assert all(
        {(r["axis"], int(r["width"])) for r in rows if r["cube"] == cube}
        == {(a, w) for a in "xyz" for w in (24, 48, 80)}
        for cube in {r["cube"] for r in rows}
    )
    for row in rows:
        budget[key(row), row["cut"]].add(int(row["suggestions"]))
        assert int(row["suggestions"]) == sum(
            int(row[f]) for f in ("correct", "wrong_partner", "invalid_endpoint")
        )
        assert 0 <= int(row["correct"]) <= int(row["eligible"]) <= int(row["crossings"])
    assert len(budget) == 2 * n and all(len(v) == 1 for v in budget.values())
    for cut, reference in zip(WEIGHTS, expected, strict=True):
        for j, method in enumerate(METHODS, 1):
            part = [r for r in rows if float(r["cut"]) == cut and r["method"] == method]
            assert len(part) == len({key(r) for r in part}) == n
            assert (
                tot(part, "crossings"),
                tot(part, "eligible"),
                tot(part, "retained"),
            ) == (all_crossings, eligible, retained)
            (a,) = [
                t
                for t in summary["pairs_summary"]
                if t["method"] == method and t["cut"] == cut
            ]
            for k in [
                "correct",
                "suggestions",
                "eligible",
                "retained",
                "crossings",
                "invalid_endpoint",
                "wrong_partner",
            ]:
                assert a[k] == tot(part, k)
            assert math.isclose(a["precision"], a["correct"] / a["suggestions"])
            assert math.isclose(a["recall"], a["correct"] / eligible)
            assert math.isclose(a["all_crossings"], a["correct"] / all_crossings)
            if recorded:
                assert (a["suggestions"], a["correct"]) == (reference[0], reference[j])
            if method == "ct":
                print(
                    task,
                    cut,
                    f"{a['correct']}/{a['suggestions']} correct, {a['precision']:.2%} precision, {a['recall']:.2%} eligible recall",
                )
    curves = read_csv(path / "thresholds.csv")
    for method in ("ct", "learned_geometry"):
        for k in {key(r) for r in rows}:
            settings = [r for r in curves if key(r) == k and r["method"] == method]
            assert [float(r["cut"]) for r in settings] == [0, 1, 1.5, 2, 2.5, 3, 3.5, 4]
            for r, s in itertools.pairwise(settings):
                assert int(r["suggestions"]) >= int(s["suggestions"]) and int(
                    r["correct"]
                ) >= int(s["correct"])
            if method == "ct":
                for s in settings:
                    if float(s["cut"]) in WEIGHTS:
                        assert budget[k, s["cut"]] == {int(s["suggestions"])}
    if (path / "distances.csv").exists():
        dist = read_csv(path / "distances.csv")
        for s in summary["paths_summary"]:
            group = [
                r
                for r in dist
                if float(r["cut"]) == s["cut"] and r["method"] == s["method"]
            ]
            assert len(group) == s["traces"] and all(
                r["samples"] == "23" for r in group
            )
            assert math.isclose(
                s["mean"], sum(float(r["mean_error"]) for r in group) / len(group)
            )
            assert math.isclose(
                s["within_two"], tot(group, "within_two") / (23 * len(group))
            )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("local_run", type=Path, nargs="?")
    args = parser.parse_args()
    if args.local_run:
        check(args.local_run)
    else:
        for mode in EXPECTED:
            check(ROOT / "bench" / mode, recorded=True)
