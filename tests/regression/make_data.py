"""Generate a synthetic CyLinter input directory (standard layout)."""
import sys, os
import numpy as np, pandas as pd, tifffile, yaml

out, n_cells, side = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
pyramidal = (sys.argv[4] == 'pyr') if len(sys.argv) > 4 else True
rng = np.random.default_rng(0)
samples = ['s1', 's2', 's3']
markers = ['DNA1', 'CD3', 'CD8', 'CD20', 'DNA2', 'CD4', 'CD68', 'KER',
           'DNA3', 'SMA', 'KI67', 'PD1']
for d in ['csv', 'tif', 'seg', 'mask']:
    os.makedirs(os.path.join(out, d), exist_ok=True)
pd.DataFrame({
    'channel_number': np.arange(1, len(markers) + 1),
    'cycle_number': np.repeat([1, 2, 3], 4),
    'marker_name': markers}).to_csv(os.path.join(out, 'markers.csv'), index=False)


def write(path, arr):
    # arr: (C, Y, X)
    with tifffile.TiffWriter(path, bigtiff=True) as tw:
        if pyramidal:
            tw.write(arr, subifds=3, tile=(256, 256), photometric='minisblack',
                     metadata={'axes': 'CYX', 'PhysicalSizeX': 0.65, 'PhysicalSizeY': 0.65,
                               'PhysicalSizeXUnit': 'µm', 'PhysicalSizeYUnit': 'µm'})
            for lvl in range(1, 4):
                tw.write(arr[:, ::2**lvl, ::2**lvl], subfiletype=1, tile=(256, 256),
                         photometric='minisblack')
        else:
            tw.write(arr, photometric='minisblack', metadata={'axes': 'CYX'})


for s in samples:
    n = n_cells
    pop = rng.integers(0, 4, n)
    df = pd.DataFrame({'CellID': np.arange(1, n + 1)})
    dna = rng.lognormal(8, 0.4, n)
    for m in markers:
        if m.startswith('DNA'):
            v = dna * rng.normal(1, 0.05, n)
            v[rng.random(n) < 0.03] *= 0.05       # cell loss across cycles
        else:
            hi = (hash(m) % 4) == pop
            v = rng.lognormal(np.where(hi, 8, 5.5), 0.5, n)
        df[m] = v
    df['X_centroid'] = rng.uniform(5, side - 5, n)
    df['Y_centroid'] = rng.uniform(5, side - 5, n)
    df['Area'] = rng.lognormal(5, 0.4, n)
    df['MajorAxisLength'] = rng.uniform(5, 20, n)
    df['MinorAxisLength'] = rng.uniform(3, 10, n)
    df['Eccentricity'] = rng.uniform(0, 1, n)
    df['Solidity'] = rng.uniform(0.6, 1, n)
    df['Extent'] = rng.uniform(0.3, 1, n)
    df['Orientation'] = rng.uniform(-1.5, 1.5, n)
    for k in range(int(os.environ.get('EXTRA_COLS', 1))):
        df[f'ExtraCol{k}'] = rng.uniform(0, 1, n)   # not used by cylinter
    df.to_csv(os.path.join(out, 'csv', f'{s}.csv'), index=False)

    img = rng.integers(0, 4000, (len(markers), side, side), dtype=np.uint16)
    write(os.path.join(out, 'tif', f'{s}.ome.tif'), img)
    seg = (rng.random((1, side, side)) > 0.97).astype(np.uint16) * 65535
    write(os.path.join(out, 'seg', f'{s}.ome.tif'), seg)
    mask = np.zeros((side, side), dtype=np.int32)
    ys = df['Y_centroid'].astype(int).values; xs = df['X_centroid'].astype(int).values
    mask[ys, xs] = df['CellID'].values
    tifffile.imwrite(os.path.join(out, 'mask', f'{s}.tif'), mask)
print('wrote', out)
