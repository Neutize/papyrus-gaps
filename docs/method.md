# Method and limits

## What is hidden

Each of the 11 public cubes contributes nine replays. A band through the center is removed along each axis at three widths. The CT is left intact. All polylines are cut at once. An edge crossing the entire band is cut even when there is no interior vertex. A visit outside the box breaks continuity. The evaluator pairs the immediately adjacent surviving pieces on opposite sides of a gap in the source chain.

A visible piece must have at least three nodes after removing adjacent duplicates and at least 16 voxels of arclength. An endpoint must be within 14 voxels of its face. A fragment can expose both ends and naturally terminating pieces remain in the candidate set. This makes abstention useful. The reference contains only eligible endpoint matches, plus a count of observed crossings before this filter.

The scorer gets raw coordinates of independent visible pieces, each oriented from the exposed end outward and sorted by visible geometry. Neither the source tree identifier, its name, its tracing order nor any hidden coordinate is supplied to the classifier. One test switches the partners inside the hidden slab while keeping both visible halves unchanged. Its expected labels flip and the feature arrays must remain identical.

## Pairing

1. Fit local lines to each fragment by weighted least squares in arclength. Use Gaussian scales of 8, 17 and 32 voxels when comparing extrapolations. For each pair measure how well the derivatives agree with the joining chord. A normalized bend cost combines the average tangent's mismatch to the chord with the difference of the two tangents.
2. Keep the union of the six best scaled continuations from either tip, subject to a bend-cost gate. Endpoints without a suitable candidate are left out. No fallback edge is forced.
3. Construct 51 geometric features using angles, curvature, projection, support, alternative candidates and nearby bundles. For a soft one-to-one comparison, iteratively balance a matrix of exponentiated costs with an extra row and column for unmatched mass. The neighborhood statistics compare changes of direction and separation in likely nearby pairs. No labels enter that calculation.
4. Normalize the CT using the 5th and 95th intensity percentiles of a regular subsample. At 19 positions on a candidate cubic, sample the center and eight locations on each of the two rings at radii 2 and 5 voxels. The 32 additional features describe intensity, local contrast, asymmetry and consistency along the hypothesized line. Interpolation uses the nearest boundary value outside the CT crop.
5. Fit histogram gradient boosting on the five s1a cubes. The design matrix has 16,065 candidate pairs including 1,109 positives. The model uses 85 iterations with up to 10 leaves, learning rate 0.08, L2 penalty 2, no early stopping and seed 42. The geometry control uses only the first 51 features.
6. Find a maximum-weight one-to-one matching using positive decision scores, with zero benefit for leaving a tip unmatched. For an assigned pair with score `z`, let `r` be the best other score at either endpoint. Rank using `z − 0.75 × log(1 + exp(r))`. If there is no rival the penalty is zero. Discard links below the chosen cutoff without reassigning their tips. These scores are uncalibrated.

The equal-budget controls minimize their costs with exactly the same number of slots in each case, using dummy columns in a rectangular assignment. The trained geometry control minimizes the negative adjusted scores directly at this budget. Its separately thresholded output uses the same sequence of assignment and rejection as the CT-assisted model. These are controlled baselines implemented here. No production tracing system was benchmarked.

## Tracing

Pin the selected endpoints. Create a 29-point cubic Hermite path with derivatives blended from 60% local tangent and 40% chord. The endpoint tangents for this step use a 7-voxel fit. In local transverse coordinates take five circular mean-shift steps toward high CT values. Smooth the offset field with penalties on its size, first differences and second differences. Clamp to the crop and preserve the endpoints. The NML writer rounds coordinates and removes adjacent duplicate points. The JSON file keeps subvoxel samples.

Distances compare corresponding fractions of normalized arclength at 23 interior positions on each path. The reference is the manual polyline between the two surviving end nodes. This is sensitive to shape and sampling of the hand tracing. Only correct links with a genuine annotation vertex inside the gap enter this comparison. The [protocol](../bench/protocol.md) was recorded locally before scoring Scroll 5.

## What changed between scrolls

| Cohort | Eligible crossings | Correct / strict suggestions | Correct / wider suggestions |
|---|---:|---:|---:|
| Five development cubes, one withheld per fold | 1,113 | 250 / 251 | 451 / 458 |
| Six transfer cubes, no refitting | 3,748 | 290 / 291 | 754 / 763 |

The wider queue recovered 40.52% of eligible crossings during development and 20.12% on transfer. The transfer drop matters. The data do not distinguish the effects of cube size, scan properties, annotation practice or fiber density. There are only six transfer cubes and three widths per direction. Counts from the different masks are correlated.

| Transfer cube, initial Z coordinate | Eligible | Strict hits / suggestions | Wider hits / suggestions |
|---|---:|---:|---:|
| 03997 | 119 | 18 / 18 | 45 / 46 |
| 06494 | 947 | 104 / 104 | 248 / 249 |
| 06994 | 1,339 | 61 / 61 | 191 / 194 |
| 07994 | 991 | 71 / 72 | 188 / 192 |
| 07997 | 100 | 21 / 21 | 39 / 39 |
| 14997 | 252 | 15 / 15 | 43 / 43 |

The wider queue frequently abstains on long gaps. The 80-voxel cases yielded 50 hits in 50 suggestions out of 1,179 eligible crossings. This is weak evidence for the general problem of tracing long fibers. The practical target is a short queue of plausible repairs.

## Inspecting the exception

The pinned transfer run contains one wrong connection at the default cutoff. In cube `s5_07994z_01994y_05494x_512_v01`, with a 24-voxel band along Z, proposal 31 chose a neighboring fiber. The projected tangent control made the same mistake. In the first transfer cube, with a 24-voxel band along X, proposal 4 corrected a different-partner decision from the tangent control. These are the two cases selected in `bench/inspect_cases.py`. The script reads annotations again only to display the reference after evaluation. The scoring code never imports the display script.

The plot shows projections on an oblique section. Positions in the plot need not lie in the exact same plane. Inspect the original CT in three dimensions before transferring a path. The experiment did not involve timing or surveying annotators.
