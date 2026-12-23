"""Optional local review bundle. No automatic joining or source overwrites."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path

from .match import Result
from .nml import Scene, overlay


def save(
    scene: Scene, result: Result, destination: Path, threshold: float, *, demo=False
):
    """Persist ticket IDs, endpoint coordinates and unrounded paths; source IDs stay private."""
    rows = []
    trees = []
    for n, (link, line) in enumerate(zip(result.links, result.lines, strict=True), 1):
        key = f"gap-{n:04d}"
        trees.append((f"{key} score {link.score:.3f}", line))
        rows.append(
            dict(
                id=key,
                **asdict(link),
                start_xyz=line[0].tolist(),
                end_xyz=line[-1].tolist(),
                path_xyz=line.tolist(),
            )
        )
    info = {
        "scope": "Advisory. Review in the CT before joining any trees.",
        "axis": "xyz"[result.slab.axis],
        "center_xyz_axis": result.slab.center,
        "width_voxels": result.slab.width,
        "origin_xyz": scene.origin.tolist(),
        "shape_xyz": scene.size.tolist(),
        "pitch": scene.pitch,
        "unit": scene.unit,
        "excluded_trees": scene.excluded,
        "left_ends": len(result.ends.left),
        "right_ends": len(result.ends.right),
        "candidates": result.candidates,
        "threshold": threshold,
        "score_unit": "uncalibrated ranking statistic",
        "proposals": rows,
    }
    payload = json.dumps(info, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    review = overlay(scene, trees)
    if demo:
        # Canonicalize again before emitting the blind, unjoined source fragments.
        fragments = {}
        for path in result.ends.left + result.ends.right:
            key = min(tuple(path.ravel()), tuple(path[::-1].ravel()))
            fragments.setdefault(key, path)
        visible = overlay(
            scene,
            [(f"fragment-{i:04d}", p) for i, p in enumerate(fragments.values(), 1)],
        )
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "review.nml").write_bytes(review)
    (destination / "review.json").write_text(payload, encoding="utf-8")
    if demo:
        (destination / "visible.nml").write_bytes(visible)
    with (destination / "pairs.csv").open("x", encoding="utf-8", newline="") as stream:
        dump = csv.writer(stream)
        dump.writerow(
            [
                "id",
                "score",
                "left_index",
                "right_index",
                "start_x",
                "start_y",
                "start_z",
                "end_x",
                "end_y",
                "end_z",
            ]
        )
        for r in rows:
            dump.writerow(
                [
                    r["id"],
                    r["score"],
                    r["left"],
                    r["right"],
                    *r["start_xyz"],
                    *r["end_xyz"],
                ]
            )
    return info
