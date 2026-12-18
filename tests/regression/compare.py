import sys, os, pandas as pd, numpy as np
a, b = sys.argv[1], sys.argv[2]
mods = sys.argv[3:] or sorted(f[:-8] for f in os.listdir(os.path.join(a, 'checkpoints')) if f.endswith('.parquet'))
ok = True
for m in mods:
    pa, pb = (os.path.join(d, 'checkpoints', m + '.parquet') for d in (a, b))
    if not os.path.exists(pb):
        print(f'{m:18s} MISSING in new'); ok = False; continue
    x, y = pd.read_parquet(pa), pd.read_parquet(pb)
    try:
        pd.testing.assert_frame_equal(x, y, check_exact=True, check_index_type=False)
        print(f'{m:18s} identical  shape={x.shape}')
    except AssertionError as e:
        ok = False
        print(f'{m:18s} DIFFERENT {x.shape} vs {y.shape}: {str(e)[:300]}')
sys.exit(0 if ok else 1)
