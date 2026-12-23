"""Use only local inputs. All paths passed as outputs must be new directories."""

from __future__ import annotations

import argparse
from pathlib import Path

from .data import cubes, load_image
from .gaps import Slab
from .match import DEFAULT_THRESHOLD, fit, suggest, training_cases
from .nml import load_scene
from .review import save


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="papyrus-gaps",
        description="Propose reviewable fiber links across a missing slab of annotations.",
    )
    sub = p.add_subparsers(dest="command", required=True)
    for cmd, help_text in [
        ("review", "Analyze a local NML and ZYX volume."),
        ("demo", "Replay a gap in one s1a cube, fitted on the other four."),
        ("benchmark", "Report case-by-case matching and distance errors."),
    ]:
        job = sub.add_parser(cmd, help=help_text)
        job.add_argument(
            "--archive",
            required=True,
            type=Path,
            help="Local fiber-skeletons.zip from the challenge.",
        )
        job.add_argument(
            "--out", type=Path, required=True, help="New output directory."
        )
        if cmd == "benchmark":
            job.add_argument(
                "--mode", choices=["development", "transfer"], required=True
            )
            continue
        job.add_argument(
            "--axis",
            choices=list("xyz"),
            default="x" if cmd == "demo" else None,
            required=cmd == "review",
        )
        job.add_argument(
            "--width",
            type=float,
            default=24 if cmd == "demo" else None,
            required=cmd == "review",
            help="Slab width in voxels.",
        )
        job.add_argument(
            "--threshold",
            type=float,
            default=DEFAULT_THRESHOLD,
            help="Ranking cutoff, default 3.5. Use 2.5 for more suggestions.",
        )
        if cmd == "demo":
            job.add_argument("--cube", default="s1a_00497z_01497y_03997x_256_v00")
        else:
            job.add_argument(
                "--nml",
                type=Path,
                required=True,
                help="Simple NML chains, isotropic and zero offset.",
            )
            job.add_argument(
                "--image",
                type=Path,
                required=True,
                help="Cropped 3D TIFF or local Zarr array at native resolution in ZYX order.",
            )
            job.add_argument(
                "--global-zarr",
                action="store_true",
                help="Read the box from an uncropped origin-zero local Zarr volume.",
            )
            job.add_argument(
                "--box",
                type=int,
                default=0,
                help="Zero-based NML userBoundingBox index.",
            )
            job.add_argument(
                "--center",
                type=float,
                required=True,
                help="Global center coordinate along the selected axis.",
            )
    args = p.parse_args(argv)
    if args.out.exists():
        p.error("Output already exists. Choose a new directory.")
    if args.command == "benchmark":
        from .evaluate import benchmark

        benchmark(args.archive, args.mode, args.out)
        return
    exclude = None
    axis = "xyz".index(args.axis)
    demo = args.command == "demo"
    if demo:
        cube = next(cubes(args.archive, "s1a", only=args.cube), None)
        if cube is None:
            p.error("Unknown s1a cube")
        scene, image, exclude = cube.scene, cube.image, cube.name
        center = float(scene.origin[axis] + scene.size[axis] / 2)
    else:
        scene = load_scene(args.nml, args.box)
        image = load_image(args.image, scene, global_zarr=args.global_zarr)
        center = args.center
    if not 24 <= args.width <= 80:
        p.error("Choose a width from 24 through 80 voxels")
    if not 0 <= args.threshold <= 100:
        p.error("Use a finite nonnegative threshold at most 100")
    if scene.unit != "micrometer" or abs(scene.pitch - 7.91) > 0.01:
        print(
            "Caution: the benchmark uses 7.91 micrometer voxels. Other scales are unvalidated."
        )
    model = fit(training_cases(args.archive), exclude=exclude)
    result = suggest(
        model, scene, image, Slab(axis, center, args.width), args.threshold
    )
    info = save(scene, result, args.out, args.threshold, demo=demo)
    print(
        f"{info['candidates']} candidates, {len(result.links)} suggestions, {scene.excluded} excluded trees. Inspect before joining."
    )
    print(args.out / "review.nml")


if __name__ == "__main__":
    main()
