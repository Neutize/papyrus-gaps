# Frozen evaluation plan

Run the protocol on the original Vesuvius Challenge [fiber-skeletons release](https://dl.ash2txt.org/datasets/fiber-skeletons/). See the SHA-256 in `freeze.json`. This is a private, local record of the analysis plan. There is no external preregistration.

## Development

Use the five s1a cubes to develop both scoring and tracing. For the descriptive development run, fit four cubes at a time and predict every gap in the fifth. All cuts of any one cube stay together. The choice of features, model and cutoffs used these development results.

## Transfer

Lock code, cutoffs and cohort before comparing predictions to s5. The archive file list and annotation headers, including coordinates, cube sizes and counts, have already been inspected for compatibility. Run one model fitted on all s1a cubes, with no refitting, on all six s5 cubes. Run the geometry control under the same split. Keep raw predictions for later analysis of errors and examples. No changes to fit, ranking, evaluation or case selection on the basis of s5 results.

## Fixed task

Each test removes the annotation inside one open slab centered on the cube, along one of the X, Y and Z axes. Widths are 24, 48 and 80 voxels. The same gap applies to every tree. The CT remains available. No binary label images are used. A tip may occur naturally near a face. A piece must contain at least three distinct consecutive vertices spanning 16 voxels of arclength. The gap-facing end must lie within 14 voxels of the face. Discard branching and disconnected trees. Keep coordinates only, sort visible tips by geometry, and omit IDs and labels before pairing. Compare adjacent surviving pieces across the gap. Do not bridge segments that leave the cube.

The unit of analysis is a crossing in a particular masked case. The same fiber can contribute in several cases. Report hits per suggestion, hits per eligible crossing and hits per observed crossing before the tip requirements. Include all five development and all six transfer cubes, including failures and cases with no suggestions. Show per-cube and per-width numbers. Pool counts rather than averaging percentages. Do not treat overlapping cuts as independent samples.

## Comparisons

The primary operating point is 3.5. A wider manual queue uses 2.5. The score is uncalibrated. Both queues require review. Use fixed thresholds 0, 1, 1.5, 2, 2.5, 3, 3.5 and 4 for descriptive tradeoffs. For each slab and operating point give all comparison methods exactly as many slots as the CT-assisted model requested. Solve each baseline as a minimum-cost matching of that cardinality. Compare endpoint distance, projected tangent mismatch, combined bend cost, a soft assignment score, and the same classifier trained on geometry without CT. Also retain the independently thresholded geometry results. No comparison to production tracers or to annotator speed is implied.

For a correct pair with a manual vertex strictly inside the hidden slab, compare the entire path between the surviving endpoints. Sample 23 equally spaced interior fractions of normalized arclength on both paths. Report mean Euclidean discrepancy in voxels and the fraction within two voxels. Compare the straight segment, a tangent-constrained cubic, CT refinement and the rounded NML overlay. Report false connections separately. Never assign position accuracy to a wrong connection.

A controlled replay of missing annotations tests a necessary part of manual correction. It does not measure fully automatic segmentation, ink detection, recovery from missing CT, physical damage or the time a human saves.
