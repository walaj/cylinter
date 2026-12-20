"""Seed a QC report for a one-sample MCMICRO config so modules run non-interactively.
usage: seed_mcmicro.py <config.yml>
Writes <outDir>/cylinter_report.yml: two made-up ROIs, DNA intensity and area cutoffs from
percentiles of the table, fixed cycle-correlation, outlier and contrast settings."""
import sys, os, yaml, glob
import numpy as np, pandas as pd, tifffile
c = yaml.safe_load(open(sys.argv[1]))
key = list(c['sampleMetadata'])[0]; sample = key.split('--')[0]
ind = c['inDir']
m = pd.read_csv(os.path.join(ind, 'markers.csv'))['marker_name'].tolist()
dna = c['counterstainChannel']
import re
mon = re.search(r'[^\W\d]+', dna).group()
abx = [i for i in m if mon not in i and i not in c['markersToExclude']]
t = pd.read_csv(os.path.join(ind, sample, 'quantification', key + '.csv'), usecols=[dna, 'Area'])
tif = glob.glob(os.path.join(ind, sample, 'registration', sample + '.*tif'))[0]
with tifffile.TiffFile(tif) as f:
    h, w = f.series[0].shape[-2:]
q = min(h, w) // 8
pct = lambda s, a, b: [float(round(x, 3)) for x in np.percentile(np.log(s[s > 0]), [a, b])]
rep = {
 'selectROIs': {'Manual ROI Selections (neg.)': {
     sample: [['polygon', [[q, q], [q, 3*q], [2*q, 3.4*q], [3*q, q]]],
              ['ellipse', [[5*q, 5*q], [5*q, 7*q], [6*q, 7*q], [6*q, 5*q]]]]}},
 'intensityFilter': {sample: pct(t[dna], 3, 99)},
 'areaFilter': {sample: pct(t['Area'], 2, 99)},
 'cycleCorrelation': {sample: [-0.4, 0.4]},
 'pruneOutliers': {ch: [0.5, 99.5] for ch in abx},
 'setContrast': {ch: [100.0, 3000.0] for ch in abx + [dna]},
}
os.makedirs(c['outDir'], exist_ok=True)
yaml.dump(rep, open(os.path.join(c['outDir'], 'cylinter_report.yml'), 'w'), sort_keys=False)
print(sample, (h, w), rep['intensityFilter'], rep['areaFilter'], len(abx), 'abx')
