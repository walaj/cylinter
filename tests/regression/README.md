# Headless regression harness

CyLinter is interactive, so these scripts run one pipeline module at a time
with the Napari viewer mocked out and thresholds pre-seeded in the QC report.
That makes it possible to run two source trees (e.g. upstream and a working
branch) on the same data and check that every checkpoint is identical.

```bash
PY=.venv/bin/python; W=/tmp/cylinter_regression

# 1. synthetic input: <out dir> <cells per sample> <image side> <pyr|flat>
$PY tests/regression/make_data.py $W/data 20000 2048 pyr

# 2. config (extra key=value pairs override settings) and seeded QC report
$PY tests/regression/mkcfg.py cylinter/cylinter_config.yml $W/data $W/out $W/cfg.yml \
    fracForEmbedding=0.1 'controlGroups=["X-FALSE"]'
$PY tests/regression/seed.py . $W/out 2048

# 3. run modules in order: <source tree> <config> <module>
for m in aggregateData selectROIs intensityFilter areaFilter cycleCorrelation \
         logTransform pruneOutliers metaQC PCA setContrast gating; do
    $PY tests/regression/run.py . $W/cfg.yml $m | grep '@@'
done

# 4. compare checkpoints of two output directories
$PY tests/regression/compare.py $W/out_reference $W/out
```

`run.py` prints wall time and peak memory per module (`PROFILE=1` adds a
running memory trace). Upstream requires `cylinter_config.yml` to sit inside
the input directory; copy the generated config there when running an
upstream tree. To run `clustering` non-interactively add
`clustering: {MCS_2d: 20}` to the seeded `cylinter_report.yml`.

## Real MCMICRO data

`mkcfg_mcmicro.py` and `seed_mcmicro.py` do the same for one whole-slide
sample in MCMICRO layout (see "Running on MCMICRO output" in the top-level
README for the layout and where to download LSP30858_P201):

```bash
PY=.venv/bin/python; D=/path/to/data   # holds p201_mcmicro/
S=LSP30858_P201
# markers.orig.csv = MCMICRO's headerless channel list
$PY tests/regression/mkcfg_mcmicro.py cylinter/cylinter_config.yml $D/p201_mcmicro \
    $S unmicst_cellRing $D/out_p201 $D/p201.yml 0
$PY tests/regression/seed_mcmicro.py $D/p201.yml
for m in aggregateData selectROIs intensityFilter areaFilter cycleCorrelation \
         logTransform pruneOutliers metaQC PCA setContrast gating; do
    $PY tests/regression/run.py . $D/p201.yml $m | grep '@@'
done
```

For the upstream reference, copy the config into the input directory as
`cylinter_config.yml` with a different `outDir`. Upstream aborts on a
`cellRing` key because s3seg writes no `cellRingOutlines` file; symlink the
cellRing mask as `qc/s3seg/unmicst-<sample>/cellRingOutlines.ome.tif` for the
reference run and remove it afterwards.
