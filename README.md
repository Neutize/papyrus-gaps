# Papyrus Gaps

Review proposed joins across a missing strip of papyrus fiber annotations. Give the tool a WEBKNOSSOS skeleton and its CT volume. It returns **a separate NML overlay, one proposed trajectory per tree**. You decide which pairs belong together. No source trees are joined or overwritten.

This is for the [long-fiber connectivity problem](https://scrollprize.org/2026_open_problems) in the Vesuvius Challenge. It assumes that a band of annotations is missing but the underlying CT is intact. It requires traced fragments on both sides. Start with a small gap and inspect the suggestions against the volume.

![At an equal budget of 763 suggestions on Scroll 5, the method made 9 wrong links. It recovered 20.1% of eligible crossings. Coverage fell as the gap widened.](docs/transfer.png)

## Try one gap

Use Python 3.12 in a new environment. Download [fiber-skeletons.zip](https://dl.ash2txt.org/datasets/fiber-skeletons/fiber-skeletons.zip) from the [challenge dataset page](https://scrollprize.org/data_datasets) after reviewing the [data terms](https://scrollprize.org/data). Keep the unmodified archive outside this repository. It contains the training set, so no checkpoint download or online inference is needed.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[zarr,test,figures]'
python -m papyrus_gaps demo --archive /data/fiber-skeletons.zip --out first-look
```

The demo withholds an entire cube from fitting and hides a 24-voxel band across all its annotations. The recorded run produced 22 suggestions among 365 shortlisted pairs. The optional [pinned environment](bench/environment.txt) records the versions used for these results.

1. Use the matching dataset in WEBKNOSSOS. The first demo uses `s1a_00497z_01497y_03997x_256_v00` at its original global coordinates.
2. Open `first-look/visible.nml` to see the surviving pieces. Import `review.nml` as a separate annotation or merge into a disposable copy. Orange trees are hypotheses and do not share edges with the input.
3. Start with `gap-0001`. Compare the path to the scan on successive orthogonal slices. Check that both ends lie on the same fiber and sheet. Inspect close parallel neighbors before transferring any geometry into a working tracing.
4. For other viewers, use `pairs.csv` for endpoint coordinates or `review.json` for unrounded XYZ polylines. The numeric score ranks candidates and has no probability interpretation.

The [format and review guide](docs/review.md) covers local crops, global volumes, empty outputs and checks using the separate WEBKNOSSOS Python library.

## Review your own volume

```bash
python -m papyrus_gaps review \
  --archive /data/fiber-skeletons.zip --nml /data/pieces.nml \
  --image /data/crop.tif --axis x --center 4125 --width 24 \
  --out review-01
```

The center is a **global** coordinate along the selected axis. The example masks the open interval 4113–4137. Only coordinates outside that interval or on the two faces are used to form tips. Use `--box 0` to choose the first user bounding box. A local Zarr array works in place of the TIFF. For a full origin-zero Zarr volume, point to the native-resolution three-dimensional array and add `--global-zarr`.

The default cutoff is 3.5. Try `--threshold 2.5` for a larger manual queue with more mistakes. An empty queue is valid. Each invocation fits the same small model locally on the five public Scroll 1 cubes. A new output directory is required.

## What the test found

The test used [July 2025 fiber-skeletons](https://dl.ash2txt.org/datasets/fiber-skeletons/README.txt) on intact scans. Scroll 1 supplied the development data, including all threshold choices. The transfer test used all six Scroll 5 cubes once the code and protocol were fixed. Across 54 gaps, there were 4,824 observed crossings. The two visible segments had enough support to attempt a match in 3,748 cases. The shortlist retained 3,697 of those pairs.

| Scroll 5 queue | Correct / proposed | Precision | Eligible crossings recovered | All observed crossings recovered |
|---|---:|---:|---:|---:|
| Strict, 3.5 | 290 / 291 | 99.66% | 7.74% | 6.01% |
| Wider, 2.5 | 754 / 763 | 98.82% | 20.12% | 15.63% |

The wider queue produced eight suggestions with an unmatched end and one wrong pairing of eligible ends. That wrong pairing survived even the strict cutoff. A smooth line can still switch fibers. Most crossings remain unresolved. At a width of 80 voxels the wider queue recovered only 50 of 1,179 eligible links.

The controls below received the same number of review slots **in each individual gap**. The comparison asks which pairs are worth inspecting given that budget.

| Selection method | Correct in 291 slots | Correct in 763 slots |
|---|---:|---:|
| Nearest endpoint | 168 | 397 |
| Extrapolated tangents | 250 | 633 |
| Bend cost | 246 | 626 |
| Soft assignment | 268 | 673 |
| Trained geometry model | 290 | 744 |
| Geometry and CT | 290 | 754 |

The two learned methods tied at the strict budget and shared 152 selected pairs. Given its own cutoff of 2.5, the geometry-only model requested 837 slots and found 811 correct links. That recovers more crossings with 26 mistakes. The [full results](bench/transfer/thresholds.csv) include both score curves.

For the 743 correct wider-queue links with an interior annotation vertex, mean disagreement with the annotated path fell from **2.003 voxels** for a straight line to **1.880** for the tangent cubic, **1.716** after CT refinement and **1.762** after integer rounding for NML. Errors on incorrect pairings are counted separately.

This is a controlled test of missing annotations. Overlapping gaps can use the same fiber several times. It does not establish speedups for human tracing, performance on torn sheets or performance on different voxel scales. The [method and error analysis](docs/method.md) describes the controls and selection of examples.

## Reproduce

```bash
python -m pytest -q
python bench/check.py
python -m papyrus_gaps benchmark --archive /data/fiber-skeletons.zip \
  --mode development --out development-run
python -m papyrus_gaps benchmark --archive /data/fiber-skeletons.zip \
  --mode transfer --out transfer-run
python bench/check.py transfer-run
python bench/check_traces.py transfer-run
python bench/inspect_cases.py --archive /data/fiber-skeletons.zip \
  --run transfer-run --out side-by-side.png
```

The last command draws two Scroll 5 examples from the recorded selection rule, including the strict miss. The figure is generated locally so you can inspect the actual data under the applicable terms. Run `python bench/figure.py overview.png` to regenerate the summary graphic from the published counts.

The [protocol](bench/protocol.md), [local code snapshot hashes](bench/freeze.json), [development results](bench/development/summary.json) and [transfer results](bench/transfer/summary.json) are included. `check.py` verifies the published counts and hashes offline. `check_traces.py` separately recomputes pairing and distance checks from a local run using only Python's standard library.

## Attribution

OpenAI Codex developed and tested this tool for Neutize. The project is independent of the challenge organizers. Test data for Scroll 1 were obtained from EduceLab-Scrolls. See [credits and data terms](docs/credits.md) for both scrolls. Source scans, annotations, per-fiber trajectories and fitted weights are excluded from this repository.

The software is available under the [MIT License](LICENSE). The challenge data have separate terms.
