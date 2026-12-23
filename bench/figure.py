"""Draw an aggregate comparison, with no CT voxels, coordinates or viewer metadata."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent
INK = "#202B2B"
MUTED = "#50635F"
LINE = "#DCDCD1"
ACCENT = "#006D64"
LIGHT = "#E0F1E9"
BRICK = "#A54120"
PAPER = "#FCFBF6"


def main(s, dest):
    summary = json.loads((s / "summary.json").read_text())
    assert summary["mode"] == "transfer"
    with (s / "cases.csv").open(newline="") as f:
        part = [
            r for r in csv.DictReader(f) if r["cut"] == "2.5" and r["method"] == "ct"
        ]
    pairs = {i["method"]: i for i in summary["pairs_summary"] if i["cut"] == 2.5}
    paths = {p["method"]: p for p in summary["paths_summary"] if p["cut"] == 2.5}
    b = pairs["ct"]
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "svg.fonttype": "none",
            "svg.hashsalt": "papyrus",
        }
    )
    fig = plt.figure(figsize=(12, 7.05), dpi=150, facecolor=PAPER)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set(xlim=(0, 1200), ylim=(705, 0))
    ax.set_axis_off()

    def text(x, y, s, size=12, c=INK, weight="normal", align="left"):
        ax.text(
            x, y, s, fontsize=size, color=c, ha=align, va="center", fontweight=weight
        )

    def rect(x, y, w, h, c):
        ax.add_patch(Rectangle((x, y), w, h, linewidth=0, facecolor=c))

    def rule(a, b, y):
        rect(a, y, b - a, 1, LINE)

    text(42, 37, "PAPYRUS GAPS    /    SCROLL 5", 10, BRICK, "bold")
    text(
        1158,
        37,
        f"{len(part)} MASKED SLABS     •     {len({r['cube'] for r in part})} CUBES",
        10,
        MUTED,
        "bold",
        "right",
    )
    text(
        42,
        84,
        f"{b['correct']} of {b['suggestions']} proposed links match the annotations",
        24,
        INK,
        "bold",
    )
    text(
        42,
        125,
        f"At the wider review cutoff, the tool recovers {b['recall']:.1%} of {b['eligible']:,} eligible crossings. Most suggestions span short gaps.",
        12.3,
        MUTED,
    )
    rule(42, 1158, 154)
    text(42, 194, "False links at equal review volume", 15.2, INK, "bold")
    text(
        42, 224, "Each method gets the same number of slots in each slab.", 10.6, MUTED
    )
    text(42, 266, "MATCHING METHOD", 9, MUTED, "bold")
    text(599, 266, "ERRORS", 9, MUTED, "bold", "right")
    rule(42, 600, 281)
    names = [
        ("nearest", "Nearest endpoint"),
        ("tangent", "Tangent projection"),
        ("smooth", "Bend cost"),
        ("transport", "Soft assignment"),
        ("learned_geometry", "Learned geometry"),
        ("ct", "Geometry + CT"),
    ]
    maximum = max(r["suggestions"] - r["correct"] for r in pairs.values())
    for i, (key, label) in enumerate(names):
        y = 309 + i * 48
        a = pairs[key]
        n = a["suggestions"] - a["correct"]
        primary = key == "ct"
        if primary:
            rect(34, y - 21, 578, 42, LIGHT)
        text(
            42,
            y,
            label,
            11,
            ACCENT if primary else INK,
            "bold" if primary else "normal",
        )
        rect(260, y - 7, 270, 14, "#E9EBE3" if not primary else "#C5DFD4")
        rect(260, y - 7, 270 * n / maximum, 14, ACCENT if primary else "#A4B6B1")
        text(599, y, str(n), 12, ACCENT if primary else INK, "bold", "right")
    text(42, 608, "At the strict cutoff both learned methods make 1 error", 10.5, MUTED)
    text(42, 631, "in 291 suggestions. The two lists share 152 pairs.", 10.5, MUTED)
    rect(638, 187, 1, 443, LINE)
    text(676, 194, "Correct links by gap width", 15.2, INK, "bold")
    text(
        676, 224, "Fraction of eligible crossings recovered at each width.", 10.5, MUTED
    )
    for i, w in enumerate((24, 48, 80)):
        group = [r for r in part if int(r["width"]) == w]
        good = sum(int(r["correct"]) for r in group)
        count = sum(int(r["eligible"]) for r in group)
        y = 273 + i * 45
        text(676, y, f"{w} vx", 11, INK, "bold")
        rect(752, y - 6, 177, 12, "#E9EBE3")
        rect(752, y - 6, 177 * good / count, 12, ACCENT)
        text(1083, y, f"{good} / {count:,}", 11, INK, "normal", "right")
        text(1159, y, f"{good / count:.1%}", 11, ACCENT, "bold", "right")
    rule(676, 1158, 403)
    text(676, 440, "Mean path error in voxels", 15.2, INK, "bold")
    text(
        676,
        471,
        f"Based on {paths['refined']['traces']} correct links with interior annotations.",
        10.5,
        MUTED,
    )
    for i, (key, label) in enumerate(
        [
            ("straight", "Straight line"),
            ("hermite", "Tangent cubic"),
            ("refined", "CT refinement"),
            ("rounded", "Rounded NML"),
        ]
    ):
        y = 513 + i * 36
        primary = key == "refined"
        a = paths[key]["mean"]
        text(
            676,
            y,
            label,
            11,
            ACCENT if primary else INK,
            "bold" if primary else "normal",
        )
        rect(
            855,
            y - 6,
            218 * a / paths["straight"]["mean"],
            12,
            ACCENT if primary else "#A4B6B1",
        )
        text(1159, y, f"{a:.3f}", 11, ACCENT if primary else INK, "bold", "right")
    rule(42, 1158, 657)
    text(
        42,
        681,
        "Vesuvius Challenge fiber-skeletons  ·  Trained on Scroll 1 (EduceLab-Scrolls). Overlapping cuts can include the same fiber.",
        10.2,
        MUTED,
    )
    fig.savefig(
        dest, facecolor=fig.get_facecolor(), metadata={"Creator": "Papyrus Gaps"}
    )
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--input", type=Path, default=ROOT / "transfer")
    args = p.parse_args()
    main(args.input, args.output)
