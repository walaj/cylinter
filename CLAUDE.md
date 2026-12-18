# CLAUDE.md

Guidance for Claude Code (and humans) working in this repository.

## What this is

A fork (`walaj/cylinter`) of [labsyspharm/cylinter](https://github.com/labsyspharm/cylinter),
an interactive napari/Qt quality-control pipeline for multiplex microscopy.
The goal of the fork: keep up with upstream while making the pipeline use
less memory, run faster, and tolerate missing `seg/` and `mask/` inputs —
**without changing results**.

## Branches

- `sync-upstream` — the working branch. Upstream master (v0.0.57, `cc3fec2`)
  plus this fork's commits. Do new work here.
- `master` — the old fork state (3 commits on a Dec-2024 upstream, left
  mid-debug). Superseded by `sync-upstream`; kept until the owner decides to
  replace it. Its useful changes were re-implemented on `sync-upstream`.
- Add the upstream remote on a fresh clone:
  `git remote add upstream https://github.com/labsyspharm/cylinter.git`

Note: the old `master` contains *no* memory optimizations. If an older
memory-optimized copy turns up on another machine, diff it against
`sync-upstream` and port anything not already covered.

## Environment

CyLinter needs Python >=3.11,<3.14 (3.12 is known good). From the repo root:

```bash
uv venv --python 3.12 .venv        # or: python3.12 -m venv .venv
uv pip install -e . pytest psutil  # or: .venv/bin/pip install -e . pytest psutil
```

Known-good versions: napari 0.10, zarr 3.4, pandas 3.1 (copy-on-write, Arrow
string dtype), numpy 2.5. `cut_cells` (cellcutter) is found next to the
interpreter, so the venv need not be on PATH.

Run the tool: `.venv/bin/cylinter cylinter_config.yml` (optionally
`--module <name>`).

## Testing

- Unit tests: `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest tests`
  (29 tests; new helpers are checked against reference implementations of
  the code they replaced).
- Regression harness: `tests/regression/` (see its README). It runs one
  module at a time with `napari.Viewer` mocked and thresholds pre-seeded in
  `cylinter_report.yml`, prints time and peak RSS, and compares checkpoints
  of two output directories with exact equality.
- **The rule for optimizations:** every checkpoint must stay identical to
  the reference tree. Reference = upstream master with one deliberate fix
  applied (in `intensityFilter.py`, `areaFilter.py`, `cycleCorrelation.py`
  change the final `for sample in samples_to_run:` to `for sample in
  samples:`), because that fix intentionally changes results. A git
  worktree of `upstream/master` is the easy way to get a reference tree.
  Upstream also needs `cylinter_config.yml` to be inside the input folder.
- Gotchas found the hard way:
  - A real napari viewer segfaults under `QT_QPA_PLATFORM=offscreen`; mock
    it (as `run.py` does) or use `napari.Viewer(show=False)` on a real
    display (`tests/regression/gui_smoke.py`).
  - `clustering` headless: set `fracForEmbedding=0.1`, add
    `clustering: {MCS_2d: 20}` to the report, delete a stale `clustering/`
    output dir first. `frequencyStats` needs `controlGroups=["X-FALSE"]`
    with the synthetic data.
  - `metaQC: true` cannot finish headlessly (waits on the GUI). To test it,
    let it write `metaQC/QCData.parquet`, then seed
    `metaQC/reclass_<pct>_<MCS>_<clean>_<noisy>.parquet` and
    `progress.yml` and re-run.
  - With small data, peak RSS is dominated by ~520 MB of imports; use
    millions of cells to measure memory.

## Architecture

- `cylinter/pipeline.py` — module order, checkpoint save/load
  (`outDir/checkpoints/<module>.parquet`, written in batches).
- `cylinter/config.py` — YAML config to `Config` object.
- `cylinter/utils.py` — shared helpers: input checks, TIFF reading,
  artifact masks, outlier pruning, napari helpers.
- `cylinter/modules/<name>.py` — one file per module, each a function
  `(data, self, args) -> DataFrame`. Order: aggregateData, selectROIs,
  intensityFilter, areaFilter, cycleCorrelation, logTransform,
  pruneOutliers, metaQC, PCA, setContrast, gating, clustering, clustermap,
  frequencyStats, curateThumbnails.
- User choices persist in `outDir/cylinter_report.yml`.

Helpers added by this fork (prefer them over re-implementing):
`input_check` (cached), `get_filepath` (returns None for missing SEG/MASK),
`read_segmentation`, `remove_layer`, `single_channel_pyramid` /
`image_shape` / `open_tiff` (cached handles, memory-mapped flat TIFFs),
`upscale_mask` / `sample_mask` (pixel-exact match to `upscale`),
`prune_outliers`.

## What has been done on `sync-upstream`

- Seg/mask optional; config file may live outside the input folder; old
  configs without `xCoordinateCol`/`yCoordinateCol`/`pixelSize` load.
- Memory: column-selective CSV import, single-pass outlier pruning, metaQC
  reads checkpoints lazily, artifact masks applied and displayed at native
  low resolution, index-based row dropping, memory-mapped flat TIFFs.
- Upstream bugs fixed: saved cutoffs skipped on re-run (see above);
  `areaFilter` used the DNA column when sliders were untouched; artifact
  masks scaled to the last-viewed sample's shape; mask/seed layers lacked
  scale; layer-count `pop()`s broke without seg.
- Measured on 4.5 M synthetic cells (peak RSS, upstream -> branch, outputs
  identical): aggregateData 6.1 -> 2.7 GB, pruneOutliers 8.3 -> 3.7,
  metaQC 8.2 -> 2.5, intensityFilter 5.4 -> 4.1, areaFilter 4.9 -> 3.8,
  cycleCorrelation 6.2 -> 4.9, selectROIs 8.3 -> 7.8; PCA, setContrast,
  gating, logTransform unchanged.

## Not yet done / open questions

- **No real data has been run.** Everything above is synthetic. Next step:
  run a real dataset end to end, interactively.
- Interactive paths are untested by a human: sliders, ROI drawing, artifact
  detection tools, gating, the pruneOutliers and metaQC GUIs. Only a
  mocked-viewer run and one hidden-viewer check of the artifact overlay.
- MCMICRO-layout inputs were not exercised (code kept as upstream).
- `gating` with real gates and `curateThumbnails` output were not compared
  against upstream (thumbnails only checked to run).
- Not yet profiled for memory: PCA, gating, clustering, clustermap,
  frequencyStats, and selectROIs' plotting stage (its remaining peak).
- Pre-existing upstream issue left alone: undefined name `trans` in
  `utils.triangulate_ellipse`.
- Owner decisions pending: replace `master` with `sync-upstream`? Offer
  the bug fixes to upstream as a PR?

## Conventions

- Keep upstream's code style in module files (minimal diffs make future
  upstream merges easier); put new shared logic in `utils.py`.
- No stray debug prints; use `logger`.
- Commit or push only when asked.
