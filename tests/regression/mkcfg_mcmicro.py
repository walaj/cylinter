"""Config and CyLinter-format markers.csv for one MCMICRO whole-slide sample.
usage: mkcfg_mcmicro.py <template cfg> <inDir> <sample> <key suffix, e.g. unmicst_cellRing>
                        <outDir> <cfg dst> <channels per cycle, 0 = new cycle at each DNA channel> [key=value ...]
Reads <inDir>/<sample>/markers.orig.csv (MCMICRO's headerless list, one channel name per
line) and takes marker names from the quantification table header, so they match exactly.
Writes <inDir>/markers.csv and <inDir>/<sample>/markers.csv."""
import sys, os, yaml, csv
tmpl, indir, sample, suffix, outdir, dst, per = sys.argv[1:8]
per = int(per)
table = os.path.join(indir, sample, 'quantification', f'{sample}--{suffix}.csv')
header = next(csv.reader(open(table)))
orig = [l.rstrip('\n') for l in open(os.path.join(indir, sample, 'markers.orig.csv')) if l.strip('\n')]
names = header[1:1 + len(orig)]  # table column names (suffixes/trailing spaces as in table)
print('orig vs table names that differ:', [(o, n) for o, n in zip(orig, names) if o != n])
print('columns after markers:', header[1 + len(orig):])
for p in (os.path.join(indir, 'markers.csv'), os.path.join(indir, sample, 'markers.csv')):
    w = csv.writer(open(p, 'w', newline=''))
    w.writerow(['channel_number', 'cycle_number', 'marker_name'])
    cyc = 0
    for i, n in enumerate(names):
        # per > 0: fixed channels per cycle; per == 0: new cycle at each DNA channel
        cyc = (i // per + 1) if per else cyc + (1 if n.startswith('DNA') or cyc == 0 else 0)
        w.writerow([i + 1, cyc, n])
c = yaml.safe_load(open(tmpl))
c['inDir'] = indir; c['outDir'] = outdir
key = f'{sample}--{suffix}'
c['sampleMetadata'] = {key: [sample, 'cond A', 'A', 'X-TRUE', 1]}
c['markersToExclude'] = []
c['samplesForROISelection'] = [sample]
c['counterstainChannel'] = names[0]
c['classes'] = None
c['controlGroups'] = ['X-TRUE']
for kv in sys.argv[8:]:
    k, v = kv.split('=', 1); c[k] = yaml.safe_load(v)
yaml.safe_dump(c, open(dst, 'w'))
