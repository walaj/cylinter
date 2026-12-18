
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
  input checks only consider the samples listed in `sampleMetadata`.
* **Lower memory use and faster non-interactive steps**, with identical
  results: artifact masks are applied and displayed at their native low
  resolution, non-pyramidal images are memory-mapped, single-cell tables are
  filtered without per-cell string keys or repeated whole-table copies, and
  `metaQC` no longer loads every prior checkpoint at once.
* **Saved cutoffs are always applied.** `intensityFilter`, `areaFilter` and
  `cycleCorrelation` apply the cutoffs stored in `cylinter_report.yml` to all
  samples when re-run, not only to samples thresholded in the current session.
* Older configuration files (without `xCoordinateCol`, `yCoordinateCol`,
  `pixelSize`) still load.

Unit tests: `python -m pytest tests`. A headless regression harness for
comparing two versions of the pipeline is in `tests/regression`.
