"""Seed an output dir with a QC report + artifact masks so modules run non-interactively."""
import sys, os, yaml, pickle
import numpy as np
src, outdir, side = sys.argv[1], sys.argv[2], int(sys.argv[3])
sys.path.insert(0, src)
samples = ['s1', 's2', 's3']
abx = ['CD3', 'CD8', 'CD20', 'CD4', 'CD68', 'KER', 'SMA', 'KI67', 'PD1']
allch = ['DNA1', 'CD3', 'CD8', 'CD20', 'DNA2', 'CD4', 'CD68', 'KER', 'DNA3', 'SMA', 'KI67', 'PD1']
q = side // 8
rep = {
 'selectROIs': {'Manual ROI Selections (neg.)': {
     's1': [['polygon', [[q, q], [q, 3*q], [2*q, 3.4*q], [3*q, q]]],
            ['ellipse', [[5*q, 5*q], [5*q, 7*q], [6*q, 7*q], [6*q, 5*q]]]],
     's3': [['rectangle', [[0, 0], [0, 2*q], [q, 2*q], [q, 0]]]]}},
 'intensityFilter': {'s1': [7.3, 8.8], 's2': [7.5, 8.6], 's3': [0.0, 0.0]},
 'areaFilter': {'s1': [4.3, 5.8], 's2': [4.5, 5.6], 's3': [4.0, 6.0]},
 'cycleCorrelation': {'s1': [-0.2, 0.2], 's2': [-0.15, 0.15], 's3': [-0.3, 0.3]},
 'pruneOutliers': {c: [0.5, 99.5] for c in abx},
 'setContrast': {c: [100.0, 3000.0] for c in allch if c in abx or c == 'DNA1'},
}
os.makedirs(outdir, exist_ok=True)
yaml.dump(rep, open(os.path.join(outdir, 'cylinter_report.yml'), 'w'), sort_keys=False)

# classical artifact masks for two channels (low-res, pyramid level 2 => /4 per axis)
from cylinter.utils import ArtifactInfo
art = os.path.join(outdir, 'ROIs', 'masks', 'classical'); os.makedirs(art, exist_ok=True)
rng = np.random.default_rng(1)
lo = -(-side // 4)
for ch in ['CD3', 'KER']:
    d = {}
    for s in ['s1', 's2']:
        m = np.zeros((lo, lo), dtype=np.int16)
        for _ in range(6):
            y, x = rng.integers(0, lo - 40, 2); m[y:y+rng.integers(5, 40), x:x+rng.integers(5, 40)] += 1
        d[s] = ArtifactInfo(params={'downscale': 2}, mask=m, transformed=m.astype(np.uint8),
                            seeds={}, tols=[])
    pickle.dump(d, open(os.path.join(art, f'{ch}_artifact_mask.pkl'), 'wb'))
