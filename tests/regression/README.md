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
