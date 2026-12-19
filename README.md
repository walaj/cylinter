
![](docs/assets/images/cylinter-logo.svg)

## An Interactive Image Segmentation Filter for Multiplex Microscopy.

CyLinter is quality control software for identifying and removing cell segmentation instances corrupted by optical and/or image-processing artifacts in multiplex microscopy images. The tool is interactive and comprises a set of modular and extensible QC modules instantiated in a configurable [Python](https://www.python.org) Class object. Module results are cached to allow for progress bookmarking and dynamic restarts.

CyLinter development is led by [Greg Baker](https://github.com/gjbaker) at the [Laboratory of Systems Pharmacology](https://labsyspharm.org/), Harvard Medical School.

**Funding:** This work was supported by the Ludwig Cancer Research and the Ludwig Center at Harvard (P.K.S., S.S.) and by NIH NCI grants U2C-CA233280, and U2C-CA233262 (P.K.S., S.S.). Development of computational methods and image processing software is supported by a Team Science Grant from the Gray Foundation (P.K.S., S.S.), the Gates Foundation grant INV-027106 (P.K.S.), the David Liposarcoma Research Initiative at Dana-Farber Cancer Institute supported by KBF Canada via the Rossy Foundation Fund (P.K.S., S.S.) and the Emerson Collective (P.K.S.). S.S. is supported by the BWH President’s Scholars Award.

**Project Website:** https://labsyspharm.github.io/cylinter/

## Changes in this fork

This fork tracks [labsyspharm/cylinter](https://github.com/labsyspharm/cylinter)
(v0.0.57) and adds:

* **Optional segmentation inputs.** Only `markers.csv`, `csv/` and `tif/` are
  required in the input directory. Samples without a `seg/` outlines file are
  shown without the outlines layer, and samples without a `mask/` file are
  skipped by `curateThumbnails`. `cylinter_config.yml` can live anywhere, and
  input checks only consider the samples listed in `sampleMetadata`. In the
  MCMICRO layout the outlines and mask files are optional too.
* **Lower memory use and faster non-interactive steps**, with identical
  results: artifact masks are applied and displayed at their native low
  resolution, non-pyramidal images are memory-mapped, single-cell tables are
  filtered without per-cell string keys or repeated whole-table copies, and
  `metaQC` no longer loads every prior checkpoint at once, and `selectROIs`
  tests cells against ROIs without building a full-image mask.
* **Saved cutoffs are always applied.** `intensityFilter`, `areaFilter` and
  `cycleCorrelation` apply the cutoffs stored in `cylinter_report.yml` to all
  samples when re-run, not only to samples thresholded in the current session.
* Older configuration files (without `xCoordinateCol`, `yCoordinateCol`,
  `pixelSize`) still load.

## Running on MCMICRO output

CyLinter reads a whole-slide [MCMICRO](https://mcmicro.org) results folder
directly when the `sampleMetadata` keys have the form
`<sample>--<segmentation>_<object>` (for example
`LSP30858_P201--unmicst_cellRing`). Arrange the input directory like this:

```
<inDir>/
  markers.csv
  <sample>/
    markers.csv
    registration/<sample>.ome.tif
    quantification/<sample>--unmicst_cellRing.csv
    segmentation/unmicst-<sample>/cellRing.ome.tif              (optional)
    qc/s3seg/unmicst-<sample>/cellRingOutlines.ome.tif          (optional)
```

`markers.csv` must have the columns `channel_number,cycle_number,marker_name`,
one row per image channel in channel order, and each `marker_name` must equal
the matching column header of the quantification table exactly (MCMICRO adds
`_1`, `_2` to repeated markers, and trailing spaces are significant). The
headerless one-name-per-line `markers.csv` used by some MCMICRO runs has to be
converted. Both copies of `markers.csv` must be identical.

Two worked examples are in [`examples/`](examples):

| Example | Image | Cells | Files |
| --- | --- | --- | --- |
| MCMICRO `exemplar-001` | 12 channels, 3,138 x 2,511 px, 175 MB | 8,665 | `exemplar-001_mcmicro.yml`, `exemplar-001_markers.csv` |
| `LSP30858_P201` whole slide | 64 channels, 56,200 x 62,149 px, 299 GB | 429,046 | `LSP30858_P201_mcmicro.yml`, `LSP30858_P201_markers.csv` |

The `LSP30858_P201` image is public
([OME-TIFF](https://f005.backblazeb2.com/file/prostate-spatial/neoadjuvant_prostate/mcmicro_p201/LSP30858_P201/registration/LSP30858_P201.ome.tif),
[table](https://f005.backblazeb2.com/file/prostate-spatial/neoadjuvant_prostate/mcmicro_p201/LSP30858_P201/quantification/LSP30858_P201--unmicst_cellRing.csv),
[mask](https://f005.backblazeb2.com/file/prostate-spatial/neoadjuvant_prostate/mcmicro_p201/LSP30858_P201/segmentation/unmicst-LSP30858_P201/cellRing.ome.tif));
use a table and mask from the same MCMICRO run together. To run an example,
copy its config, replace `/path/to` in `inDir` and `outDir`, copy its markers
file to `<inDir>/markers.csv` and `<inDir>/<sample>/markers.csv`, then:

```bash
# install once, from the repository root (Python 3.11-3.13)
uv venv --python 3.12 .venv && uv pip install -e .

# run the whole pipeline; interactive modules open a napari window
.venv/bin/cylinter /path/to/exemplar-001_mcmicro.yml

# resume from, or redo, a given module
.venv/bin/cylinter /path/to/exemplar-001_mcmicro.yml --module intensityFilter
```

Modules run in order (`cylinter --help` lists them). Each finished module
writes a checkpoint to `<outDir>/checkpoints/`, and ROIs, cutoffs and gates
are saved in `<outDir>/cylinter_report.yml`, so a run can be stopped and
resumed; delete `outDir` to start over. Before a real analysis, edit
`sampleMetadata` (the examples use placeholder conditions), `markersToExclude`,
and `gating`/`classes`.

Unit tests: `python -m pytest tests`. A headless regression harness for
comparing two versions of the pipeline is in `tests/regression`.
