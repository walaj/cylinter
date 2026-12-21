"""Tests for the shared helpers in cylinter.utils and cylinter.pipeline.

The memory-efficient helpers are checked against straightforward reference
implementations of the logic they replace, so results stay identical.
"""

import os
import types
import warnings

import numpy as np
import pandas as pd
import pytest
import tifffile
from natsort import natsorted
from sklearn.preprocessing import MinMaxScaler

from cylinter import pipeline, utils
from cylinter.config import Config


# --------------------------------------------------------------------------
# artifact mask helpers

@pytest.mark.parametrize('seed', range(8))
def test_mask_helpers_match_upscale(seed):
    rng = np.random.default_rng(seed)
    h, w = rng.integers(3, 300, 2)
    shape = (int(h * rng.uniform(1, 6)), int(w * rng.uniform(1, 6)))
    mask = rng.random((h, w)) > 0.5

    reference = utils.upscale(mask, np.empty(shape, dtype=bool))
    assert np.array_equal(utils.upscale_mask(mask, shape), reference)

    ys = rng.integers(0, shape[0], 500)
    xs = rng.integers(0, shape[1], 500)
    assert np.array_equal(
        utils.sample_mask(mask, shape, ys, xs), reference[ys, xs]
    )


def test_upscale_mask_keeps_dtype():
    mask = np.array([[0, 1], [1, 0]], dtype=np.uint8)
    out = utils.upscale_mask(mask, (8, 8))
    assert out.dtype == np.uint8 and out.shape == (8, 8)


def test_sample_mask_rejects_out_of_bounds():
    mask = np.zeros((4, 4), dtype=bool)
    with pytest.raises(IndexError):
        utils.sample_mask(mask, (16, 16), np.array([16]), np.array([0]))


# --------------------------------------------------------------------------
# outlier pruning

def reference_prune(data, cutoffs):
    """The original per-channel/per-sample drop-and-update loop."""

    data = data.copy()
    lows, highs = [], []
    for channel, lower, upper in cutoffs:
        for sample in natsorted(data['Sample'].unique()):
            values = data[data['Sample'] == sample][channel]
            low = values.index[values < np.percentile(values, lower)]
            high = values.index[values > np.percentile(values, upper)]
            data = data.drop(labels=set(low) | set(high), axis=0)
            lows.extend(low)
            highs.extend(high)
            trimmed = data[data['Sample'] == sample][channel]
            rescaled = MinMaxScaler(feature_range=(0, 1), copy=True).fit_transform(
                trimmed.values.reshape(-1, 1))
            data.update(
                pd.DataFrame(data=rescaled, index=trimmed.index).rename(
                    columns={0: channel}))
    return data, lows, highs


def make_cells(seed, n=2000):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        'Sample': rng.choice(['s10', 's2', 's1', 'b'], n),
        'A': rng.lognormal(0, 1, n),
        'B': rng.normal(0, 1, n),
        'C': rng.integers(0, 5, n).astype(float),
    })
    return df.iloc[rng.permutation(n)]  # non-monotonic index


@pytest.mark.parametrize('seed', range(4))
def test_prune_outliers_matches_reference(seed):
    df = make_cells(seed)
    if seed == 1:
        df.loc[df.index[:40], 'B'] = np.nan
    cutoffs = [('A', 1.0, 99.0), ('B', 0.0, 100.0), ('C', 5.0, 90.0)]
    snapshot = df.copy()

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        expected, low, high = reference_prune(df, cutoffs)
    result, low_new, high_new = utils.prune_outliers(
        df, cutoffs, return_dropped=True)

    pd.testing.assert_frame_equal(result, expected, check_exact=True)
    pd.testing.assert_frame_equal(df, snapshot)  # input left untouched
    assert sorted(low) == sorted(low_new)
    assert sorted(high) == sorted(high_new)


def test_prune_outliers_sample_subset():
    df = make_cells(0)
    result = utils.prune_outliers(df, [('A', 0.0, 100.0)], samples=['s1'])
    other = df['Sample'] != 's1'
    assert result.loc[other, 'A'].equals(df.loc[other, 'A'])
    scaled = result.loc[~other, 'A']
    assert scaled.min() == 0.0 and scaled.max() == pytest.approx(1.0)


# --------------------------------------------------------------------------
# input directory handling

def make_qc(in_dir, keys=('s1', 's2')):
    return types.SimpleNamespace(
        inDir=str(in_dir), sampleNames={k: k for k in keys})


def make_input(tmp_path, folders=('csv', 'tif', 'seg', 'mask'), ext='.ome.tif'):
    pd.DataFrame({
        'channel_number': [1, 2], 'cycle_number': [1, 1],
        'marker_name': ['DNA1', 'CD3']}).to_csv(tmp_path / 'markers.csv', index=False)
    for folder in folders:
        (tmp_path / folder).mkdir()
        for key in ('s1', 's2'):
            name = f'{key}.csv' if folder == 'csv' else f'{key}{ext}'
            (tmp_path / folder / name).write_bytes(b'')
    return tmp_path


def test_input_check_standard_layout(tmp_path):
    qc = make_qc(make_input(tmp_path))
    layout, markers_path = utils.input_check(qc)
    assert layout == 'standard'
    assert markers_path == os.path.join(str(tmp_path), 'markers.csv')
    assert utils.get_filepath(qc, layout, 's1', 'SEG').endswith('seg/s1.ome.tif')


def test_seg_and_mask_are_optional(tmp_path):
    qc = make_qc(make_input(tmp_path, folders=('csv', 'tif')))
    layout, _ = utils.input_check(qc)
    assert layout == 'standard'
    assert utils.get_filepath(qc, layout, 's1', 'SEG') is None
    assert utils.get_filepath(qc, layout, 's1', 'MASK') is None
    assert utils.get_filepath(qc, layout, 's1', 'TIF').endswith('tif/s1.ome.tif')


def test_plain_tif_extension_and_extra_files(tmp_path):
    make_input(tmp_path, ext='.tif')
    (tmp_path / 'tif' / 'unrelated_sample.ome.tif').write_bytes(b'')
    qc = make_qc(tmp_path)
    layout, _ = utils.input_check(qc)
    assert utils.get_filepath(qc, layout, 's2', 'TIF').endswith('tif/s2.tif')


def test_missing_required_file_aborts(tmp_path):
    make_input(tmp_path)
    os.remove(tmp_path / 'tif' / 's2.ome.tif')
    with pytest.raises(SystemExit):
        utils.input_check(make_qc(tmp_path))


def test_non_standard_layout_with_plain_keys_aborts(tmp_path):
    (tmp_path / 'markers.csv').write_text('channel_number,cycle_number,marker_name\n')
    with pytest.raises(SystemExit):
        utils.input_check(make_qc(tmp_path))


def make_mcmicro_wsi(tmp_path, outlines=('nucleiRing',), masks=('nucleiRing', 'cellRing')):
    markers = pd.DataFrame({
        'channel_number': [1, 2], 'cycle_number': [1, 1], 'marker_name': ['DNA1', 'CD3']})
    markers.to_csv(tmp_path / 'markers.csv', index=False)
    sample = tmp_path / 'S1'
    for sub in ('quantification', 'registration', 'qc/s3seg/unmicst-S1',
                'segmentation/unmicst-S1'):
        (sample / sub).mkdir(parents=True)
    markers.to_csv(sample / 'markers.csv', index=False)
    (sample / 'registration' / 'S1.ome.tif').write_bytes(b'')
    for obj in ('nucleiRing', 'cellRing'):
        (sample / 'quantification' / f'S1--unmicst_{obj}.csv').write_bytes(b'')
    for obj in outlines:
        (sample / 'qc/s3seg/unmicst-S1' / f'{obj}Outlines.ome.tif').write_bytes(b'')
    for obj in masks:
        (sample / 'segmentation/unmicst-S1' / f'{obj}.ome.tif').write_bytes(b'')
    return tmp_path


def test_mcmicro_wsi_layout(tmp_path):
    make_mcmicro_wsi(tmp_path)
    qc = types.SimpleNamespace(
        inDir=str(tmp_path), sampleNames={'S1--unmicst_nucleiRing': 'S1'})
    layout, markers_path = utils.input_check(qc)
    assert layout == 'mcmicro_WSI'
    assert markers_path == os.path.join(str(tmp_path), 'S1', 'markers.csv')
    assert utils.get_filepath(qc, layout, 'S1', 'CSV').endswith(
        'quantification/S1--unmicst_nucleiRing.csv')
    assert utils.get_filepath(qc, layout, 'S1', 'TIF').endswith('registration/S1.ome.tif')
    assert utils.get_filepath(qc, layout, 'S1', 'SEG').endswith('nucleiRingOutlines.ome.tif')
    assert utils.get_filepath(qc, layout, 'S1', 'MASK').endswith('nucleiRing.ome.tif')


def test_mcmicro_outlines_and_masks_are_optional(tmp_path):
    # s3seg writes outlines for one object only (e.g. nucleiRingOutlines), so
    # a cellRing key has a table and mask but no outlines
    make_mcmicro_wsi(tmp_path, masks=('cellRing',))
    qc = types.SimpleNamespace(
        inDir=str(tmp_path), sampleNames={'S1--unmicst_cellRing': 'S1'})
    layout, _ = utils.input_check(qc)
    assert layout == 'mcmicro_WSI'
    assert utils.get_filepath(qc, layout, 'S1', 'SEG') is None
    assert utils.get_filepath(qc, layout, 'S1', 'MASK').endswith('cellRing.ome.tif')

    qc = types.SimpleNamespace(
        inDir=str(tmp_path), sampleNames={'S1--unmicst_nucleiRing': 'S1'})
    layout, _ = utils.input_check(qc)
    assert utils.get_filepath(qc, layout, 'S1', 'MASK') is None


# --------------------------------------------------------------------------
# image reading

def write_image(path, pyramidal, compressed=False):
    rng = np.random.default_rng(0)
    img = rng.integers(0, 4000, (3, 512, 384), dtype=np.uint16)
    with tifffile.TiffWriter(path) as tw:
        if pyramidal:
            tw.write(img, subifds=2, tile=(128, 128), photometric='minisblack',
                     metadata={'axes': 'CYX', 'PhysicalSizeX': 0.65,
                               'PhysicalSizeY': 0.65})
            for level in (1, 2):
                tw.write(img[:, ::2**level, ::2**level], subfiletype=1,
                         tile=(128, 128), photometric='minisblack')
        else:
            tw.write(img, photometric='minisblack', metadata={'axes': 'CYX'},
                     compression='zlib' if compressed else None,
                     tile=(128, 128) if compressed else None)
    return img


@pytest.mark.parametrize('compressed', [False, True])
def test_flat_image_pyramid(tmp_path, compressed):
    path = str(tmp_path / 'flat.ome.tif')
    img = write_image(path, pyramidal=False, compressed=compressed)

    pyramid, vmin, vmax, scale, units = utils.single_channel_pyramid(path, 1)

    assert len(pyramid) == 4
    for level, array in enumerate(pyramid):
        assert np.array_equal(
            array.compute(), img[1][::4**level, ::4**level])
    lowest = img[1][::64, ::64]
    assert (vmin, vmax) == (lowest.min(), lowest.max())
    assert utils.image_shape(path) == (512, 384)


def test_pyramidal_image(tmp_path):
    path = str(tmp_path / 'pyr.ome.tif')
    img = write_image(path, pyramidal=True)

    pyramid, vmin, vmax, scale, units = utils.single_channel_pyramid(path, 2)

    assert len(pyramid) == 3
    assert np.array_equal(pyramid[0].compute(), img[2])
    assert np.array_equal(pyramid[2].compute(), img[2][::4, ::4])
    assert scale == (0.65, 0.65)
    assert utils.image_shape(path) == (512, 384)


# --------------------------------------------------------------------------
# checkpoints and configuration

@pytest.mark.parametrize('frame', [
    pd.DataFrame({'a': np.arange(20.), 's': ['x'] * 20, 'i': np.arange(20)}),
    pd.DataFrame({'a': np.arange(20.), 's': ['x'] * 20}).iloc[[1, 5, 19, 3]],
    pd.DataFrame({'a': [1., np.nan, 3.], 's': ['u', None, 'w']}),
    pd.DataFrame({'a': np.arange(3.), 's': ['x'] * 3}).iloc[:0],
])
def test_checkpoint_round_trip(tmp_path, monkeypatch, frame):
    monkeypatch.setattr(pipeline, 'CHECKPOINT_BATCH_ROWS', 7)
    config = types.SimpleNamespace(checkpoint_path=tmp_path)

    def some_module():
        pass

    pipeline.save_checkpoint(frame, config, some_module)

    restored = pd.read_parquet(tmp_path / 'some_module.parquet')
    pd.testing.assert_frame_equal(restored, frame, check_index_type=False)
    assert not list(tmp_path.glob('*.tmp'))


def test_config_defaults_for_older_files(tmp_path):
    import yaml
    template = os.path.join(
        os.path.dirname(utils.__file__), 'cylinter_config.yml')
    with open(template) as f:
        settings = yaml.safe_load(f)
    for key in ('xCoordinateCol', 'yCoordinateCol', 'pixelSize'):
        settings.pop(key)
    path = tmp_path / 'old_config.yml'
    path.write_text(yaml.safe_dump(settings))

    config = Config.from_path(path)

    assert config.xCoordinateCol == 'X_centroid'
    assert config.yCoordinateCol == 'Y_centroid'
    assert config.pixelSize is None


def test_config_reports_missing_setting(tmp_path):
    path = tmp_path / 'bad.yml'
    path.write_text('inDir: /tmp\noutDir: /tmp/out\n')
    with pytest.raises(SystemExit, match='sampleMetadata'):
        Config.from_path(path)


# --------------------------------------------------------------------------
# ROI containment

def random_shapes(rng, ih, iw, n):
    shapes = []
    for _ in range(n):
        kind = rng.choice(['polygon', 'rectangle', 'ellipse'])
        cy, cx = rng.uniform(-0.1 * ih, 1.1 * ih), rng.uniform(-0.1 * iw, 1.1 * iw)
        ry, rx = rng.uniform(2, 0.4 * ih), rng.uniform(2, 0.4 * iw)
        if kind == 'polygon':
            angles = np.sort(rng.uniform(0, 2 * np.pi, rng.integers(3, 9)))
            verts = np.c_[cy + ry * np.sin(angles), cx + rx * np.cos(angles)]
        else:
            verts = np.array([[cy - ry, cx - rx], [cy - ry, cx + rx],
                              [cy + ry, cx + rx], [cy + ry, cx - rx]])
            if kind == 'ellipse' and rng.random() < 0.5:
                # rotated bounding box
                t = rng.uniform(0, np.pi)
                rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
                verts = (verts - [cy, cx]) @ rot.T + [cy, cx]
        shapes.append([str(kind), verts.tolist()])
    return shapes


@pytest.mark.parametrize('seed', range(12))
def test_shapes_contain_matches_full_mask(seed):
    rng = np.random.default_rng(seed)
    ih, iw = int(rng.integers(50, 1500)), int(rng.integers(50, 1500))
    shapes = random_shapes(rng, ih, iw, rng.integers(1, 6))
    mask = utils.shapes_to_mask(shapes, (ih, iw))

    # every pixel of the image, so shape boundaries are covered exactly
    ys, xs = (i.ravel() for i in np.mgrid[0:ih, 0:iw])
    for max_pixels in (2**26, 20 * iw, 7 * iw + 3, 1):
        np.testing.assert_array_equal(
            utils.shapes_contain(shapes, (ih, iw), ys, xs, max_pixels=max_pixels),
            mask[ys, xs])


def test_shapes_contain_edge_cases():
    square = [['rectangle', [[10, 10], [10, 30], [30, 30], [30, 10]]]]
    ys, xs = np.array([20, 5, -80]), np.array([20, 5, -80])
    mask = utils.shapes_to_mask(square, (100, 100))
    # negative coordinates index from the end, as they do for an array
    np.testing.assert_array_equal(
        utils.shapes_contain(square, (100, 100), ys, xs), mask[ys, xs])
    assert utils.shapes_contain(square, (100, 100), ys, xs).tolist() == [True, False, True]
    assert not utils.shapes_contain([], (100, 100), ys, xs).any()
    assert utils.shapes_contain(square, (100, 100), [], []).shape == (0,)
    # shapes entirely outside of the image select nothing
    outside = [['rectangle', [[200, 200], [200, 300], [300, 300], [300, 200]]]]
    assert not utils.shapes_contain(outside, (100, 100), ys, xs).any()
    with pytest.raises(IndexError):
        utils.shapes_contain(square, (100, 100), [100], [0])
