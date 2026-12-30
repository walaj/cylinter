# CLAUDE.md

Guidance for Claude Code (and humans) working in this repository.

## What this is

A fork (`walaj/cylinter`) of [labsyspharm/cylinter](https://github.com/labsyspharm/cylinter),
an interactive napari/Qt quality-control pipeline for multiplex microscopy.
The goal of the fork: keep up with upstream while making the pipeline use
less memory, run faster, and tolerate missing `seg/` and `mask/` inputs —
**without changing results**.

## Branches

- `master` — the main branch: upstream master (v0.0.57, `cc3fec2`) plus
  this fork's commits, including the browser interface (`cylinter/web/`).
- `web-ui` — where the browser interface was developed; merged into
  `master` (fast-forward, `f6fb165`) in Dec 2026. Work on `master` now.
- Add the upstream remote on a fresh clone:
  `git remote add upstream https://github.com/labsyspharm/cylinter.git`
- `origin` is an HTTPS URL; if no HTTPS credential is stored, push over SSH:
  `git push git@github.com:walaj/cylinter.git master`.

History note: before Dec 2026 `master` was an older fork state (last commit
`505db38`: 3 commits on a Dec-2024 upstream, no memory optimizations). Its
useful changes were re-implemented here and it was replaced. If an older
memory-optimized copy turns up on another machine, diff it against `master`
and port anything not already covered.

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
  (120 tests; new helpers are checked against reference implementations of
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
  - `metaQC: true` headless: put `metaQC: {MCS: 30, reclassThresholds:
    [0.8, 0.8]}` (int, floats) in the report and `chunk_index: 0` in
    `metaQC/progress.yml`, with no `reclass_*.parquet` there. Without valid
    settings the module waits for its window forever, so set a time limit.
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
- `cylinter/web/` — browser interface for selectROIs, intensityFilter,
  areaFilter, cycleCorrelation, pruneOutliers, metaQC, setContrast, gating and
  clustering, and for the results of the last three modules. Run
  `.venv/bin/python -m cylinter.web config.yml`; it runs aggregateData if
  nothing has been run yet.
  - `session.py`: data, choices, checkpoints. `regions.py`: ROI and artifact
    selections. `server.py`: stdlib HTTP, localhost only. `static/`: plain
    JS and WebGL2, no build step.
  - Filtering is done by `apply_roi_selections`, `apply_intensity_cutoffs`,
    `apply_area_cutoffs`, `apply_cycle_cutoffs` and `apply_pruning`, which
    the napari modules also call. Keep it that way.
  - pruneOutliers is reviewed marker by marker, not sample by sample
    (`items` in the state). A marker shows the cells that survive the saved
    cutoffs of the markers before it; `web_state.json` keeps those cutoffs
    (`pruned_before`) to flag markers to check again. logTransform and PCA
    are not interactive and run after cycleCorrelation and metaQC, or at
    start-up (`AUTOMATIC` in `session.py`).
  - metaQC (`clusters.py`, `static/clusters.js`) is optional: the config
    decides, unless the user switches it on or off in the browser
    (`clustering_on` in `web_state.json`; the config is never changed). The
    first chunk is previewed with functions shared with the module
    (`build_qc_data`, `embed_chunk`, `cluster_chunk`), and applying runs the
    module itself with the saved settings. `QCData.parquet` and the
    embeddings are deleted and rebuilt when checkpoints or settings change,
    which the napari module does not do.
  - setContrast (`contrast.py`): levels are edited in the image's own units
    and saved as whole numbers unless the image is floating point.
  - gating (`gates.py`, `static/celltypes.js`) is optional like metaQC
    (`gating_on` in `web_state.json`). A gate is saved per marker and sample
    in the report, as napari does; positive means above the gate, not at it.
    Cell types come from `classes` in the config until some are saved in the
    browser (`classes` in `web_state.json`); they are used until the config's
    own change. Preview and result share `expand_classes`, `class_members`
    and `apply_gates` with the module. As upstream, the module ignores
    `channelExclusionsGating`, so every marker needs a gate.
  - clustering (`embedding.py`, `static/embedding.js`; `static/cellmap.js` is
    the map it shares with metaQC): preview uses `sample_cells`,
    `embed_cells`, `cluster_cells` and `plot_silhouette` from the module, and
    applying runs the module itself. `embedding.npy` is made again when the
    cells or settings change (`embedding_data` in `web_state.json`), but not
    when only the cell types do; the napari module always reuses it. HDBSCAN
    needs about 50 bytes x cells x smallest cluster size, so `_check_size`
    refuses sizes that do not fit in memory. Silhouettes on screen are
    estimated from 5,000 cells. A 3D map is saved as a picture, not a film.
  - The last step, "Results" (`results.py`, `static/results.js`), runs
    clustermap, frequencyStats and curateThumbnails, unchanged, and shows what
    they saved. Its name in `STEPS` is `curateThumbnails`. Old galleries and
    statistics are deleted when the clusters or settings change
    (`results_data` in `web_state.json`); otherwise a run that was interrupted
    continues, thanks to `completed.txt`. curateThumbnails notes the markers
    and CellIDs of each gallery in the attributes of its zarr file.
    `static/heatmap.js` is shared with clustering.
  - `state()` runs often: use `sample_names()` there, not `_step_cells()`.
  - Hotkeys: put the letter in `aria-keyshortcuts` on a button or checkbox;
    `app.js` clicks it and the CSS shows the letter on buttons.
  - `fromPercentile` in `app.js` repeats numpy's percentile arithmetic so
    that live counts are exact; a test compares the formula with numpy.
  - The live count of cells in regions and the saved result both use
    `shapes_contain`. Do not shift shapes sideways to draw them: Pillow then
    places some edge pixels differently.
  - Region edits are drafts on the server until saved. They are stored where
    napari keeps them: shapes in the report, artifact masks in
    `outDir/ROIs/masks/classical/*.pkl`. Only `classical` detection is
    supported, not `MLP`.
  - Image coordinates have the center of the first pixel at (0, 0).
  - Cells are sent sorted by log value, so kept cells are one contiguous
    run that the browser counts and draws without asking the server.
  - `outDir/web_state.json` records which choices made each checkpoint, to
    flag output that is out of date, and which samples were reviewed.

Helpers added by this fork (prefer them over re-implementing):
`input_check` (cached), `get_filepath` (returns None for missing SEG/MASK),
`read_segmentation`, `remove_layer`, `single_channel_pyramid` /
`image_shape` / `open_tiff` (cached handles, memory-mapped flat TIFFs),
`upscale_mask` / `sample_mask` (pixel-exact match to `upscale`),
`shapes_contain` (ROI test at cell centroids, rasterized in strips;
`shapes_to_mask` is the full-image reference), `prune_outliers`.

## What has been done

- Seg/mask optional (standard and MCMICRO layouts; s3seg writes outlines
  for one object only, so `cellRing` keys have none); config file may live
  outside the input folder; old configs without
  `xCoordinateCol`/`yCoordinateCol`/`pixelSize` load.
- Memory: column-selective CSV import, single-pass outlier pruning, metaQC
  reads checkpoints lazily, artifact masks applied and displayed at native
  low resolution, index-based row dropping, memory-mapped flat TIFFs.
- Upstream bugs fixed: saved cutoffs skipped on re-run (see above);
  `areaFilter` used the DNA column when sliders were untouched; artifact
  masks scaled to the last-viewed sample's shape; mask/seed layers lacked
  scale; layer-count `pop()`s broke without seg; a cell with zero DNA
  intensity or area crashed the final histogram of those two filters;
  curateThumbnails could not be run twice with NumPy 2 (`completed.txt`);
  frequencyStats crashed if `controlGroups` matched no group or if every cell
  was unclassified.
- Measured on 4.5 M synthetic cells (peak RSS, upstream -> branch, outputs
  identical): aggregateData 6.1 -> 2.7 GB, pruneOutliers 8.3 -> 3.7,
  metaQC 8.2 -> 2.5, intensityFilter 5.4 -> 4.1, areaFilter 4.9 -> 3.8,
  cycleCorrelation 6.2 -> 4.9, selectROIs 8.3 -> 7.8; PCA, setContrast,
  gating, logTransform unchanged.
- Real data, headless (Dec 2026), MCMICRO WSI layout, checkpoints identical
  to the reference for aggregateData through gating: exemplar-001 (8,665
  cells) and LSP30858_P201 (64 channels, 56,200 x 62,149 px, 299 GB image,
  429,046 cells, `cellRing` key). P201 peak RSS, upstream -> fork:
  selectROIs 16.8 -> 2.2 GB (ROIs were rasterized into a full-image mask),
  metaQC 2.6 -> 0.8, aggregateData 1.9 -> 1.1, pruneOutliers 2.1 -> 1.2,
  cycleCorrelation 3.0 -> 2.2.

## Real test data

Kept outside the repo in `~/data/cylinter_test/` (not in git):
`smoke_mcmicro/` and `p201_mcmicro/` (MCMICRO WSI layout: `<inDir>/markers.csv`
and `<inDir>/<sample>/{markers.csv,quantification,registration,segmentation,qc}`),
configs `smoke_*.yml` / `p201_cellRing.yml` (headless runs, outputs in
`out_*`; `_ref` = upstream) and `smoke_interactive.yml` /
`p201_interactive.yml` (fresh `outDir`s for a human-driven run), and
`upstream_ref/` (git worktree of upstream with the reference fix). Copies of
the configs with placeholder paths are in `examples/`, described in the
README; `tests/regression/mkcfg_mcmicro.py` and `seed_mcmicro.py` regenerate
the configs, markers files and seeded reports. The data fills the disk
(about 300 GB; under 50 GB was free afterwards). Sources: image and channel names
under `https://f005.backblazeb2.com/file/prostate-spatial/neoadjuvant_prostate/mcmicro_p201/LSP30858_P201/`;
P201 tables, masks, nucleiRing outlines and CyLinter-format `markers.csv`
are public in `gs://wala-lab-public/cylinter/p201_mcmicro/` (already in the
layout above; world-readable, so every download is billed egress). The
exemplar's MCMICRO output is only on the owner's private storage.

- MCMICRO's own `markers.csv` for these runs is headerless; CyLinter needs
  `channel_number,cycle_number,marker_name`, with `marker_name` equal to the
  table's column headers (repeats carry `_1`/`_2`; four P201 names end in a
  space: `LysozymeC `, `DNA10 `, `DNA7 `, `ARG1 `).
- Upstream cannot run a `cellRing` key (no outlines file); to get a
  reference, temporarily symlink the mask as
  `qc/s3seg/unmicst-<sample>/cellRingOutlines.ome.tif`.

## Not yet done / open questions

- **Real data has only been run headlessly** (mocked viewer, cutoffs seeded
  from table percentiles, no artifact masks) and, for exemplar-001, in the
  browser. Next step: run P201 interactively. clustering, clustermap,
  frequencyStats and curateThumbnails have not been run on P201.
- Interactive paths are untested by a human: sliders, ROI drawing, artifact
  detection tools, gating, the pruneOutliers and metaQC GUIs. Only a
  mocked-viewer run and one hidden-viewer check of the artifact overlay.
- `cylinter/web` was checked in headless Chrome on synthetic data and on
  `~/multiplex-data/cylinter_exemplar-001` (MCMICRO exemplar, 8,665 cells;
  the example dataset to use). Output identical to the pipeline. The owner
  has used it up to pruneOutliers; not yet tried on images as large as P201.
- MCMICRO TMA layout (`dearray/`) was not exercised. With the MCMICRO WSI
  layout, `cylinter/web` was only checked to start and import the cells.
- `clustering` was compared with the code before the web split (identical, 2D
  and 3D, UMAP and t-SNE, and through the napari buttons).
- `gating` with gates and classes was compared with the code before the web
  split (identical), but not yet on biologically chosen gates.
  The plots, tables and thumbnails of clustermap, frequencyStats
  and curateThumbnails were byte-identical to the code before the web split.
- Not yet profiled for memory: PCA, gating, clustering, clustermap,
  frequencyStats, and selectROIs' plotting stage (its remaining peak).
- Threads (only `cylinter/web` has them) must hold `utils.TIFF_LOCK` while
  reading from an open TIFF.
- Pre-existing upstream issue left alone: undefined name `trans` in
  `utils.triangulate_ellipse`.
- Owner decision pending: offer the bug fixes to upstream as a PR?

## Conventions

- Keep upstream's code style in module files (minimal diffs make future
  upstream merges easier); put new shared logic in `utils.py`.
- No stray debug prints; use `logger`.
- Commit or push only when asked.
