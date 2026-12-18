import sys, yaml
tmpl, indir, outdir, dst = sys.argv[1:5]
c = yaml.safe_load(open(tmpl))
c['inDir'] = indir; c['outDir'] = outdir
c['sampleMetadata'] = {'s1': ['s1', 'cond A', 'A', 'X-TRUE', 1],
                       's2': ['s2', 'cond A', 'A', 'X-TRUE', 2],
                       's3': ['s3', 'cond B', 'B', 'X-FALSE', 1]}
c['markersToExclude'] = []
c['samplesForROISelection'] = ['s1', 's2', 's3']
c['classes'] = None if 'classes' in c else None
for kv in sys.argv[5:]:
    k, v = kv.split('=', 1); c[k] = yaml.safe_load(v)
yaml.safe_dump(c, open(dst, 'w'))
