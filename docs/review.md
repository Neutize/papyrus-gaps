# Working with an annotation gap

## Input checklist

- Use the native CT at the same resolution and orientation as the skeleton. The test used isotropic 7.91 µm voxels. Costs and distances are in voxels. A different physical scale or resampling can change the model's behavior.
- Supply one uncompressed NML file under 64 MiB. Each tree should be a single open polyline. Isolated nodes, cycles, branches and disconnected trees are excluded. Invalid edges, nonzero offsets, duplicate node IDs within a tree and anisotropic scale raise an error. The loader accepts global XYZ node coordinates.
- Choose a `userBoundingBox` with `--box`. It is a zero-based index in XML order. The first box in each research cube matches the filename. The tool checks that match before benchmark scoring. A custom box must have positive dimensions, no side over 1,024 and at most 512³ voxels.
- Supply a local single-channel ZYX TIFF or Zarr array in matching orientation. Use a crop matching the selected box exactly. Alternatively pass `--global-zarr` for an unshifted array covering the box. For a multiscale Zarr group, point directly at the level-zero array. There is no automatic rotation, transform discovery, channel selection, data download or conversion of pyramid levels.
- Select an annotation gap perpendicular to the X, Y or Z axis, with a width between 24 and 80 voxels. The evaluation used the three widths 24, 48 and 80. Selection is global. The slab can mask traces other than the one you are inspecting.
- Use trusted local inputs. This tool checks size and axes, but cannot tell whether the wrong scan was supplied. Check at least two known trace locations in the CT before using a new volume.

## Example with a global volume

```bash
python -m papyrus_gaps review \
  --archive /data/fiber-skeletons.zip \
  --nml /data/pieces.nml --box 0 \
  --image /data/volume.zarr/0 --global-zarr \
  --axis x --center 4125 --width 48 --threshold 2.5 \
  --out review-02
```

The CT is sampled between the endpoints. If the acquisition itself has a hole, a sheet is broken, the two traces come from different reference frames, or there are several unrelated missing bands in the box, this experiment cannot establish reliability.

## Reading the output

`review.nml` contains only the proposed joins. Each is a separate orange tree named by rank and score. Its endpoints share coordinates with the source tips, but have new node IDs. The overlay keeps the selected box, dataset name and scale. It omits source descriptions, groups, usernames, timestamps and source labels. NML coordinates are rounded to integers. The generated node timestamps are placeholders.

`review.json` retains floating-point XYZ positions, raw model values, the strongest alternative when present, and zero-based indices into canonical tip lists. IDs refer to this run alone. `pairs.csv` lists the same proposals and the two endpoint coordinates. A blank NML overlay and just a CSV header indicate that no proposals met the cutoff.

For a visual check, use the dataset attached to the original tracing. Open a copy of the source annotation in WEBKNOSSOS and import the review overlay as additional trees. If the same dataset name exists in more than one organization, select it manually. Test import in a disposable annotation first. Inspect the full three-dimensional neighborhood. A projected path through bright tissue can still switch to a parallel fiber.

The demo also emits `visible.nml` containing the exposed pieces used for scoring. It intentionally excludes unrelated trees far from the gap. Its original source is left unchanged.

## Check one demo without a server

The following check was run in a separate environment with the official WEBKNOSSOS Python package 5.4.0.

```bash
python -m pip install 'webknossos==5.4.0'
python - <<'PY'
from pathlib import Path
from webknossos import Skeleton

for name in ("visible", "review"):
    s = Skeleton.load(Path("first-look") / (name + ".nml"))
    trees = list(s.flattened_trees())
    print(name, s.voxel_size, len(trees), sum(len(t.nodes) for t in trees))
PY
```

The first demo loaded 90 visible trees with 1,475 nodes and 22 proposal trees with 630 nodes. Both had a voxel size of 7,910 nm along each axis. This verifies file parsing and units. A browser import into a hosted dataset was not tested.

## Reusing a fitted model in Python

```python
from pathlib import Path
from papyrus_gaps.data import load_image
from papyrus_gaps.gaps import Slab
from papyrus_gaps.match import fit, suggest, training_cases
from papyrus_gaps.nml import load_scene
from papyrus_gaps.review import save

model = fit(training_cases(Path("/data/fiber-skeletons.zip")))
scene = load_scene(Path("/data/pieces.nml"))
image = load_image(Path("/data/crop.tif"), scene)
for width in (24, 48):
    result = suggest(model, scene, image, Slab(0, 4125, width), threshold=3.5)
    save(scene, result, Path(f"review-{width}"), 3.5)
```

The model lives only in memory. The review command fits on all five s1a cubes. Use the demo or development benchmark when evaluating those same cubes to avoid leakage.
