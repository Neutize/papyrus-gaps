# Data credits and usage

The tool uses the public [July 2025 fiber-skeletons collection](https://scrollprize.org/data_datasets) from the [Vesuvius Challenge](https://scrollprize.org/). The [dataset description](https://dl.ash2txt.org/datasets/fiber-skeletons/README.txt) explains how the paths were traced. Inputs are the NML chains and corresponding raw `imagesTr` volumes. The rasterized labels are unused.

Data used for the Scroll 1 analysis were obtained from the EduceLab-Scrolls dataset, © EduceLab / The University of Kentucky. Credit also goes to the Vesuvius Challenge imaging and annotation teams for Scroll 5 and the published annotations. The July 2025 archive uses the identifiers `s1a` and `s5`.

- S. Parsons, C. S. Parker, C. Chapman, M. Hayashida and W. B. Seales (2023). [EduceLab-Scrolls. Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT](https://doi.org/10.48550/arXiv.2304.02084).
- G. Angelotti, S. Parsons, S. Johnson, E. R. Dal Prà, J. Rudolph, P. Tafforeau, A. Mirone, P. Henderson, H. Schilling, F. McDonald, D. Josey, Y. Nader, C. S. Parker and W. B. Seales. [Vesuvius Challenge – CT Scans of Herculaneum Papyri](https://scrollprize.org/data).
- [WEBKNOSSOS NML file format](https://docs.webknossos.org/webknossos/data/nml.html) and [Python library](https://github.com/scalableminds/webknossos-libs).

The [challenge data page](https://scrollprize.org/data) specifies [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) unless individual assets state otherwise and gives additional credit requirements for legacy scans. Check the terms that apply to your data and intended use. Any license on this project's code covers the code alone. It grants no additional rights to scans or annotations.

The repository contains software, a summary graphic and aggregate measurements. Running the local examples creates derived NML fragments, overlays, coordinates and optional CT sections. These files are kept outside the published results. When sharing any allowed derivatives, credit the source, link to the appropriate terms and describe the changes. The example transformations mask annotation intervals, interpolate proposed links and resample oblique CT sections for comparison.

This is an independent project. OpenAI Codex wrote the implementation, benchmarks and documentation and ran the reported checks at Neutize's direction. No endorsement by the data providers or the challenge organizers is implied.
