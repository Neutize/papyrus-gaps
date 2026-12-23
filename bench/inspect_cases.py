"""Generate a local CT comparison of two informative Scroll 5 replay cases.

The extra data are used only after scoring. Nothing in this script feeds the model.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import map_coordinates

from papyrus_gaps.data import cubes
from papyrus_gaps.gaps import Slab, split


def cases(path):
    """Show every default-cutoff miss and every default hit where tangent picked a different partner for that same left tip."""
    hits = []
    misses = []
    with (path / "review-local.jsonl").open() as stream:
        for line in stream:
            r = json.loads(line)
            if not r["cube"].startswith("s5_"):
                raise ValueError("Use the transfer run")
            tangent = dict(r["choices"].get("tangent", []))
            for q in r["links"]:
                if q["score"] < 3.5:
                    continue
                i, j = q["left"], q["right"]
                if not q["correct"]:
                    misses.append((r, q))
                elif tangent.get(i) not in (None, j):
                    hits.append((r, q))
    if len(hits) != 1 or len(misses) != 1:
        raise ValueError(
            f"Expected the recorded transfer result, got {len(hits)} contrasts and {len(misses)} misses"
        )
    return hits + misses


def frame(left, right, other, axis):
    # Gap axis is horizontal. The vertical axis separates the reference and rival tips.
    e = np.eye(3)[axis]
    v = other - right
    v = v - e * (v @ e)
    if np.linalg.norm(v) < 1.0e-6:
        v = np.eye(3)[(axis + 1) % 3]
    v /= np.linalg.norm(v)
    w = np.cross(e, v)
    basis = np.stack((e, v, w), axis=1)
    center = (left + right) * 0.5
    return center, basis


def strip(raw, origin, center, basis, extent):
    # For display, sample a fixed oblique slice with three through-plane samples.
    xmin, xmax, ymin, ymax = extent
    x, y = np.meshgrid(np.linspace(xmin, xmax, 480), np.linspace(ymin, ymax, 270))
    coords = np.array([x, y, np.zeros_like(y)]).transpose(1, 2, 0) @ basis.T + (
        center - origin
    )

    def plane(k):
        pts = coords + k * basis[:, 2]
        return map_coordinates(
            raw,
            np.moveaxis(pts[..., ::-1], -1, 0),
            order=1,
            output=np.float32,
            mode="constant",
            cval=np.nan,
            prefilter=False,
        )

    return np.mean([plane(k) for k in (-0.75, 0.0, 0.75)], axis=0)


def plot(folder, archive, dest):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.4), facecolor="#FCFBF6", dpi=135)
    fig.subplots_adjust(
        left=0.033, right=0.967, bottom=0.184, top=0.786, wspace=0.055, hspace=0.42
    )
    dark = "#172925"
    fig.text(
        0.033,
        0.938,
        "PAPYRUS GAPS    /    SCROLL 5    /    LOCAL REVIEW",
        color="#A54120",
        fontsize=10.3,
        fontweight="bold",
    )
    fig.text(
        0.033,
        0.884,
        "One corrected join and one confident mistake",
        color=dark,
        fontsize=23,
        fontweight="bold",
    )
    fig.text(
        0.033,
        0.849,
        "Each row uses the same two tips as a reference frame. Lines are projected into an oblique CT section.",
        color=dark,
        fontsize=11.5,
    )
    for n, (r, q) in enumerate(cases(folder)):
        cube = next(cubes(archive, "s5", only=r["cube"]))
        box = cube.scene
        dim = "xyz".index(r["axis"])
        slab = Slab(dim, float(box.origin[dim] + box.size[dim] / 2), r["width"])
        _, truth = split(box, slab)
        i, j = q["left"], q["right"]
        t = truth.matches[i]
        tangent = dict(r["choices"]["tangent"])[i]
        assert t == dict(r["matches"])[i]
        assert q["correct"] == (j == t)
        other = j if j != t else tangent

        def left(k, record=r):
            return np.array(record["left"][k])

        def right(k, record=r):
            return np.array(record["right"][k])

        a = left(i)[0]
        b = right(t)[0]
        c = right(other)[0]
        center, basis = frame(a, b, c, dim)

        def project(p, center=center, basis=basis):
            return ((p - center) @ basis)[:, :2]

        pts = project(np.vstack((a, b, c)))
        radius = max(abs(pts[:, 0]).max() + 12, 1.78 * (abs(pts[:, 1]).max() + 9), 36)
        extent = (-radius, radius, -radius * 0.58, radius * 0.58)
        bg = strip(cube.image, box.origin, center, basis, extent)
        lo, hi = np.nanpercentile(bg, [4, 99])
        labels = ("Tangent choice", "Proposed path", "Manual trace")
        for k, ax in enumerate(axes[n]):
            ax.imshow(
                bg,
                cmap="gray",
                vmin=lo - 25,
                vmax=hi + 37,
                origin="lower",
                extent=extent,
                aspect="equal",
            )
            ax.set(xlim=extent[:2], ylim=extent[2:])
            ax.set_axis_off()
            ax.set_title(
                labels[k] if not n else "",
                fontsize=12.6,
                fontweight="bold",
                color=dark,
                loc="left",
                pad=9,
            )

            def line(p, color, width, style="-", project=project, ax=ax):
                u, v = project(p).T
                ax.plot(u, v, style, color="#142223", lw=width + 1.7, alpha=0.8)
                ax.plot(u, v, style, color=color, lw=width, solid_capstyle="round")

            for coord in (slab.low, slab.high):
                ax.axvline(
                    coord - center[dim],
                    color="white",
                    linestyle=":",
                    linewidth=0.85,
                    alpha=0.8,
                )
            for p in [left(i), right(t), right(other)]:
                line(p, "#ffffff", 1.5)
            path = [
                np.vstack((a, right(tangent)[0])),
                np.array(q["review_xyz"]),
                truth.paths[i, t],
            ][k]
            color = ["#FFAB62", "#56EDDE", "#FCF477"][k]
            line(path, color, 2.5, "--" if k == 0 else "-")
            for val, tag in [(b, "A"), (c, "B")]:
                xp, yp = project(val[None, :])[0]
                ax.scatter(
                    [xp],
                    [yp],
                    s=24,
                    marker="o",
                    facecolor="#13221f",
                    edgecolor="white",
                    linewidth=1.0,
                    zorder=4,
                )
                ax.annotate(
                    tag,
                    (xp, yp),
                    xytext=(4, 4 if tag == "B" else -13),
                    textcoords="offset points",
                    color="#ffffff",
                    fontsize=10.5,
                    fontweight="bold",
                    bbox={
                        "boxstyle": "round,pad=0.14",
                        "facecolor": "#122624",
                        "edgecolor": "none",
                        "alpha": 0.93,
                    },
                )
            tag = ["B", "A" if q["correct"] else "B", "A"][k]
            ax.text(
                0.035,
                0.064,
                tag
                + (
                    "  ·  reference"
                    if k == 2
                    else "  ·  match"
                    if tag == "A"
                    else "  ·  wrong partner"
                ),
                transform=ax.transAxes,
                color=color,
                fontsize=10.5,
                fontweight="bold",
                bbox={
                    "facecolor": "#142321",
                    "alpha": 0.93,
                    "edgecolor": "none",
                    "pad": 4,
                },
            )
        y = axes[n, 0].get_position().y0 - 0.031
        detail = f"{r['cube']}    /    {r['axis'].upper()}    /    {r['width']} voxels    /    proposal {q['rank']}    /    score {q['score']:.3f}"
        fig.text(0.033, y, detail, color=dark, fontsize=9.3)
        del cube
    fig.text(
        0.033,
        0.089,
        "A is the manual partner. B is the rival. Dotted lines bound the masked slab. The dashed line identifies the tangent pairing only.",
        color=dark,
        fontsize=10.5,
    )
    fig.text(
        0.033,
        0.056,
        "Top row shows the only strict hit where the tangent control chose a different partner for the same left tip. Bottom row shows the only strict miss.",
        color=dark,
        fontsize=10,
    )
    fig.text(
        0.033,
        0.026,
        "Derived locally from Vesuvius Challenge, CT Scans of Herculaneum Papyri, fiber-skeletons 2025-07. CT sections and annotations subject to CC BY-NC 4.0.",
        color="#4D625E",
        fontsize=9,
    )
    fig.savefig(
        dest, facecolor=fig.get_facecolor(), metadata={"Creator": "Papyrus Gaps"}
    )
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a new output path")
    plot(args.run, args.archive, args.out)
