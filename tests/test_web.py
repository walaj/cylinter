"""Tests for the browser interface's server side (cylinter.web)."""

import http.client
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import hdbscan
import numpy as np
import pandas as pd
import pytest
import tifffile
import yaml
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

from cylinter.config import Config
from cylinter.modules.areaFilter import apply_area_cutoffs
from cylinter.modules.intensityFilter import apply_intensity_cutoffs
from cylinter.modules.logTransform import logTransform
from cylinter.modules.PCA import PCA
from cylinter.modules.setContrast import select_samples
from cylinter.web.gates import suggest_gate
from cylinter.web.server import make_server
from cylinter.utils import (
    _open_tiff_cached, artifact_detector_v3, shapes_to_mask,
    single_channel_pyramid
)
from cylinter.web import regions
from cylinter.web.regions import UserError
from cylinter.web.session import STEPS, Session, gaussian

SIDE = 700
CUTOFFS = {'intensityFilter': {'s1': [7.6, 8.5], 's2': [0.0, 0.0]},
           'areaFilter': {'s1': [4.5, 5.5], 's2': [4.4, 6.0]}}


@pytest.fixture
def session(tmp_path):
    rng = np.random.default_rng(0)
    for folder in ('csv', 'tif', 'seg', 'mask'):
        (tmp_path / 'in' / folder).mkdir(parents=True)
    pd.DataFrame({'channel_number': [1, 2], 'cycle_number': [1, 1],
                  'marker_name': ['DNA1', 'CD3']}
                 ).to_csv(tmp_path / 'in' / 'markers.csv', index=False)
    frames = []
    for sample in ('s1', 's2'):
        n = 3000
        frame = pd.DataFrame({
            'CellID': np.arange(n), 'DNA1': rng.lognormal(8, 0.4, n),
            'CD3': rng.lognormal(6, 1, n),
            'X_centroid': rng.uniform(0, SIDE, n),
            'Y_centroid': rng.uniform(0, SIDE, n),
            'Area': rng.lognormal(5, 0.4, n), 'Sample': sample,
            'Condition': 'A', 'Replicate': 1})
        frame.loc[:4, 'DNA1'] = 0.0  # log(0)
        frames.append(frame)
        frame.to_csv(tmp_path / 'in' / 'csv' / f'{sample}.csv', index=False)
        tifffile.imwrite(
            tmp_path / 'in' / 'tif' / f'{sample}.tif',
            rng.integers(0, 4000, (2, SIDE, SIDE), dtype='uint16'),
            photometric='minisblack', tile=(256, 256))

    with open('cylinter/cylinter_config.yml') as f:
        settings = yaml.safe_load(f)
    settings.update(
        inDir=str(tmp_path / 'in'), outDir=str(tmp_path / 'out'),
        sampleMetadata={s: [s, 'A', 'A', 'X-TRUE', 1] for s in ('s1', 's2')},
        markersToExclude=[], classes=None,
        samplesForROISelection=['s1', 's2'])
    path = tmp_path / 'config.yml'
    path.write_text(yaml.safe_dump(settings))
    config = Config.from_path(path)
    config.checkpoint_path.mkdir(parents=True)
    pd.concat(frames, ignore_index=True).to_parquet(
        config.checkpoint_path / 'selectROIs.parquet')
    (config.outDir / 'cylinter_report.yml').write_text(
        'selectROIs: {}\nsetContrast:\n  DNA1: [1.0, 2.0]\n')
    return Session(config, path)


def save_all(session, step):
    for sample, (lower, upper) in CUTOFFS[step].items():
        session.set_cutoffs(step, sample, lower, upper)


def statuses(session):
    """Statuses of the intensity and area filters."""
    return [step['status'] for step in session.state()['steps'][1:3]]


def decode(raw):
    n = len(raw) // 16
    return (np.frombuffer(raw, '<f8', n),
            np.frombuffer(raw, '<f4', offset=8 * n).reshape(n, 2))


@pytest.mark.parametrize('sample', ['s1', 's2'])
def test_browser_count_matches_filter(session, sample):
    """The browser's rule on the sent values keeps the same cells."""
    values, xy = decode(session.cells('intensityFilter', sample))
    lower, upper = CUTOFFS['intensityFilter'][sample]
    kept = xy if lower == upper else xy[~((values < lower) | (values > upper))]

    save_all(session, 'intensityFilter')
    session.apply('intensityFilter')
    out = pd.read_parquet(session.checkpoint('intensityFilter'))
    out = out[out['Sample'] == sample]
    expected = out[['X_centroid', 'Y_centroid']].to_numpy('float32')
    assert 0 < len(kept)
    assert np.array_equal(np.sort(kept, axis=0), np.sort(expected, axis=0))


def test_gmm_uses_shared_code(session):
    import matplotlib.pyplot as plt
    from cylinter.utils import compute_gmm
    data = pd.read_parquet(session.checkpoint('selectROIs'))
    values = np.log(data.loc[data['Sample'] == 's1', 'DNA1'] + 0.001)
    fig, ax = plt.subplots()
    edges = ax.hist(values, bins=session.config.numBinsIntensity)[1]
    expected = compute_gmm(values.values.reshape(-1, 1),
                           edges.min(), edges.max(), ax)
    plt.close(fig)
    assert session.gmm('intensityFilter', 's1')['cutoffs'] == list(expected)


def test_gaussian_recovered_from_coarse_samples():
    x = np.linspace(0, 7, 100)
    y = 0.8 * np.exp(-((x - 0.15) / 0.03)**2 / 2)
    curve = gaussian(x, y)
    assert np.allclose([curve['mean'], curve['sd'], curve['peak']],
                       [0.15, 0.03, 0.8])
    assert gaussian(x, np.zeros(100)) is None


def test_channels_of_one_image_open_concurrently(tmp_path):
    image = np.random.default_rng(0).integers(0, 9999, (24, 64, 64), 'uint16')
    path = tmp_path / 'image.ome.tif'
    with tifffile.TiffWriter(path) as writer:
        writer.write(image, subifds=1, photometric='minisblack',
                     tile=(32, 32), metadata={'axes': 'CYX'})
        writer.write(image[:, ::2, ::2], subfiletype=1, tile=(32, 32),
                     photometric='minisblack')

    def lowest(channel):
        return single_channel_pyramid(path, channel)[1]

    with ThreadPoolExecutor(8) as pool:
        for attempt in range(40):
            _open_tiff_cached.cache_clear()
            assert (list(pool.map(lowest, range(8))) ==
                    image[:8, ::2, ::2].min(axis=(1, 2)).tolist())


def test_single_cell_can_still_be_reviewed(session):
    data = pd.read_parquet(session.checkpoint('selectROIs'))
    data = data[(data['Sample'] == 's2') | (data['CellID'] == 9)]
    data.to_parquet(session.checkpoint('selectROIs'))
    lower, upper = session.gmm('intensityFilter', 's1')['cutoffs']
    assert lower == upper


def test_step_status(session):
    assert statuses(session) == ['open', 'locked']
    with pytest.raises(UserError, match='s1, s2'):
        session.start_apply('intensityFilter')
    save_all(session, 'intensityFilter')
    session.apply('intensityFilter')
    assert statuses(session) == ['done', 'open']
    save_all(session, 'areaFilter')
    session.apply('areaFilter')
    assert statuses(session) == ['done', 'done']

    # changing an earlier cutoff invalidates it and everything after it
    session.set_cutoffs('intensityFilter', 's1', 7.7, 8.5)
    assert statuses(session) == ['changed', 'locked']
    session.apply('intensityFilter')
    assert statuses(session) == ['done', 'changed']


def test_checkpoint_from_napari_is_recognized(session):
    save_all(session, 'intensityFilter')
    session.apply('intensityFilter')
    (session.config.outDir / 'web_state.json').unlink()
    assert statuses(session) == ['done', 'open']
    session.set_cutoffs('intensityFilter', 's1', 7.7, 8.5)
    assert statuses(session) == ['changed', 'locked']


def test_napari_checkpoint_without_cutoffs_is_not_applied(session):
    # closing the napari window without setting cutoffs leaves this behind
    for step in ('intensityFilter', 'areaFilter'):
        pd.read_parquet(session.checkpoint('selectROIs')).to_parquet(
            session.checkpoint(step))
    assert statuses(session) == ['open', 'locked']
    save_all(session, 'intensityFilter')
    assert statuses(session) == ['changed', 'locked']
    session.apply('intensityFilter')
    assert statuses(session) == ['done', 'open']


def test_report_keeps_other_sections(session):
    session.set_cutoffs('intensityFilter', 's2', 1, 2)
    session.set_cutoffs('intensityFilter', 's1', 3, 4)
    report = yaml.safe_load(open(session.report_path))
    assert report['setContrast'] == {'DNA1': [1.0, 2.0]}
    assert list(report['intensityFilter'].items()) == [
        ('s1', [3.0, 4.0]), ('s2', [1.0, 2.0])]


@pytest.mark.parametrize('lower, upper', [
    (2, 1), (None, 1), ('x', 1), (float('nan'), 1), (0, float('inf'))])
def test_bad_cutoffs_rejected(session, lower, upper):
    before = open(session.report_path).read()
    with pytest.raises(UserError):
        session.set_cutoffs('intensityFilter', 's1', lower, upper)
    assert open(session.report_path).read() == before


def test_tiles_reassemble_image_concurrently(session):
    expected = tifffile.imread(
        session.config.inDir / 'tif' / 's1.tif', key=0)
    jobs = [(row, col) for row in (0, 1) for col in (0, 1)] * 8
    with ThreadPoolExecutor(8) as pool:
        tiles = list(pool.map(
            lambda rc: session.tile('s1', 'channel:DNA1', 0, *rc), jobs))
    for (row, col), raw in zip(jobs, tiles):
        part = expected[row * 512:(row + 1) * 512, col * 512:(col + 1) * 512]
        assert np.array_equal(np.frombuffer(raw, '<u2').reshape(part.shape), part)
    assert session.image('s1')['hasOutlines'] is False  # no seg file


def test_http(session):
    server = make_server(session, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]

    def call(method, path, body=None, **headers):
        connection = http.client.HTTPConnection('127.0.0.1', port, timeout=30)
        headers = {k.replace('_', '-'): v for k, v in headers.items()}
        connection.request(method, path, body, headers)
        response = connection.getresponse()
        return response.status, response.read()

    try:
        assert call('GET', '/')[0] == 200
        assert call('GET', '/../session.py')[0] == 404
        assert call('GET', '/api/state', Host='evil.example')[0] == 409
        path, body = '/api/cutoffs/intensityFilter/s1', '{"lower": 7.6, "upper": 8.5}'
        assert call('POST', path, body)[0] == 409  # not declared as JSON
        kind = {'Content_Type': 'application/json'}
        assert call('POST', path, body, Origin='http://evil.example', **kind)[0] == 409
        status, reply = call('POST', path, body, **kind)
        assert status == 200
        saved = json.loads(reply)['steps'][1]['items']
        assert [s['cutoffs'] for s in saved] == [[7.6, 8.5], None]
        call('POST', path.replace('s1', 's2'), '{"lower": 0, "upper": 0}', **kind)
        assert call('POST', '/api/apply/intensityFilter', '{}', **kind)[0] == 200
        for _ in range(200):
            job = json.loads(call('GET', '/api/state')[1])['job']
            if job['status'] != 'running':
                break
            time.sleep(0.05)
        assert job['status'] == 'done', job
    finally:
        server.shutdown()
        server.server_close()


def test_plots_do_not_use_a_gui_backend():
    code = ('import cylinter.web.server, matplotlib; '
            'print(matplotlib.get_backend())')
    out = subprocess.run([sys.executable, '-c', code], check=True,
                         capture_output=True, text=True).stdout
    assert out.split()[-1].lower() == 'agg'


# --------------------------------------------------------------------------
# regions

@pytest.fixture
def roi_session(session):
    session.checkpoint('selectROIs').rename(session.checkpoint('aggregateData'))
    return session


def random_shapes(rng, count):
    shapes = []
    for _ in range(count):
        kind = ('polygon', 'rectangle', 'ellipse')[rng.integers(3)]
        if kind == 'polygon':
            verts = rng.integers(-60, SIDE + 60, (rng.integers(3, 9), 2))
        else:  # a rotated box
            center, angle = rng.uniform(0, SIDE, 2), rng.uniform(0, np.pi)
            a = np.array([np.cos(angle), np.sin(angle)]) * rng.uniform(5, 150)
            b = np.array([-np.sin(angle), np.cos(angle)]) * rng.uniform(5, 150)
            verts = center + [-a - b, a - b, a + b, b - a]
        shapes.append([kind, np.round(verts).astype(int).tolist()])
    return shapes


def add_bright_spot(session, sample):
    """Rewrite the sample's CD3 channel with an obvious artifact."""
    path = session.config.inDir / 'tif' / f'{sample}.tif'
    ys, xs = np.mgrid[:3200, :3200]
    image = np.random.default_rng(0).integers(0, 100, (2, 3200, 3200), 'uint16')
    image[1] += (6e4 * np.exp(-((ys - 350)**2 + (xs - 420)**2) / 2 / 100**2)
                 ).astype('uint16')
    tifffile.imwrite(path, image, photometric='minisblack', tile=(256, 256))


def finish_job(session):
    for _ in range(600):
        if session.state()['job']['status'] != 'running':
            break
        time.sleep(0.05)
    assert session.job['status'] == 'done', session.job
    return session.job


def surviving(session, sample):
    out = pd.read_parquet(session.checkpoint('selectROIs'))
    return set(out.loc[out['Sample'] == sample, 'CellID'])


@pytest.mark.parametrize('delint', [True, False])
@pytest.mark.parametrize('seed', range(4))
def test_region_preview_matches_module(roi_session, seed, delint):
    session = roi_session
    session.config.delintMode = delint
    session.roi_key = f"Manual ROI Selections ({'neg' if delint else 'pos'}.)"
    data = pd.read_parquet(session.checkpoint('aggregateData'))
    rng = np.random.default_rng(seed)
    expected = {}
    for sample in ('s1', 's2'):
        session.edit_regions(
            sample, {'action': 'shapes', 'shapes': random_shapes(rng, 4)})
        flags = np.frombuffer(session.removed(sample), 'u1').astype(bool)
        assert 0 < flags.sum() < len(flags)
        ids = data.loc[data['Sample'] == sample, 'CellID'].to_numpy()
        expected[sample] = set(ids[~flags])
        session.edit_regions(sample, {'action': 'save'})
    session.apply('selectROIs')
    for sample, ids in expected.items():
        assert surviving(session, sample) == ids


def test_region_edits_undo_and_status(roi_session):
    session = roi_session

    def step():
        return session.state()['steps'][0]

    assert step()['status'] == 'open'
    square = [['rectangle', [[0, 0], [0, 99], [99, 99], [99, 0]]]]
    session.edit_regions('s1', {'action': 'shapes', 'shapes': square})
    session.edit_regions('s1', {'action': 'shapes', 'shapes': []})
    session.edit_regions('s1', {'action': 'undo'})
    assert len(session.regions('s1')['shapes']) == 1
    assert step()['items'][0]['edited']
    session.edit_regions('s1', {'action': 'save'})
    session.edit_regions('s2', {'action': 'save'})  # reviewed, nothing drawn
    assert [s['saved'] for s in step()['items']] == [True, True]
    report = yaml.safe_load(open(session.report_path))
    assert report['selectROIs'] == {'Manual ROI Selections (neg.)': {'s1': square}}
    assert report['setContrast'] == {'DNA1': [1.0, 2.0]}

    session.apply('selectROIs')
    assert step()['status'] == 'done'
    session.edit_regions('s1', {'action': 'shapes', 'shapes': []})
    with pytest.raises(UserError, match='s1'):
        session.start_apply('selectROIs')
    session.edit_regions('s1', {'action': 'save'})
    assert step()['status'] == 'changed'
    assert yaml.safe_load(open(session.report_path))['selectROIs'] == {}


def test_detection_without_contrast_explains(roi_session):
    path = roi_session.config.inDir / 'tif' / 's1.tif'
    tifffile.imwrite(path, np.zeros((2, 3200, 3200), 'uint16'),
                     photometric='minisblack', tile=(256, 256))
    roi_session.edit_regions('s1', {'action': 'detect', 'channel': 'CD3'})
    with pytest.raises(AssertionError, match='too little contrast'):
        finish_job(roi_session)


def test_artifacts(roi_session):
    session = roi_session
    add_bright_spot(session, 's1')
    session.edit_regions('s1', {'action': 'detect', 'channel': 'CD3'})
    assert finish_job(session)['found'] >= 1

    # same result as the detector that the napari module calls
    levels = session._open_layer('s1', 'channel:CD3')[0]
    mask, transformed, seeds, tols, _ = artifact_detector_v3(levels, downscale=2)
    info = session._artifact('s1', 'CD3')
    assert np.array_equal(info.mask, mask) and (mask > 0).any()

    # edits keep the mask equal to the sum of its seeds' fills
    session.edit_regions('s1', {'action': 'add-seed', 'channel': 'CD3',
                                'y': 40, 'x': 650})
    seed = session.regions('s1')['artifacts']['CD3']['seeds'][-1]
    assert np.abs(np.array(seed['at']) - [40, 650]).max() <= 16  # low-resolution pixels
    session.edit_regions('s1', {'action': 'tolerance', 'channel': 'CD3',
                                'seed': seed['id'], 'tolerance': 3})
    info = session._artifact('s1', 'CD3')
    fills = sum(regions._fill(info, at, tol).astype(int)
                for at, tol in zip(info.seeds.values(), info.tols))
    assert np.array_equal(info.mask, fills)
    session.edit_regions('s1', {'action': 'remove-seed', 'channel': 'CD3',
                                'seed': seed['id']})
    assert np.array_equal(session._artifact('s1', 'CD3').mask, mask)

    flags = np.frombuffer(session.removed('s1'), 'u1').astype(bool)
    assert flags.any()
    for sample in ('s1', 's2'):
        session.edit_regions(sample, {'action': 'save'})
    report = yaml.safe_load(open(session.report_path))['selectROIs']
    assert list(report) == ['Automated ROI Selections (neg.)']

    # a restarted server finds the same selection
    again = Session(session.config, session.config_path)
    assert again.regions('s1')['artifacts'] == session.regions('s1')['artifacts']
    again.apply('selectROIs')
    assert len(surviving(again, 's1')) == (~flags).sum()
    again.edit_regions('s1', {'action': 'clear', 'channel': 'CD3'})
    again.edit_regions('s1', {'action': 'save'})
    assert not again.artifact_files.load('CD3')
    assert yaml.safe_load(open(again.report_path))['selectROIs'] == {}


@pytest.mark.parametrize('shapes', [
    None, 5, [['blob', [[0, 0], [1, 1], [2, 0]]]], [['polygon', [[0, 0]]]],
    [['ellipse', [[0, 0], [1, 1], [2, 0]]]],
    [['polygon', [[0, 0], [1, float('nan')], [2, 0]]]]])
def test_bad_shapes_rejected(roi_session, shapes):
    with pytest.raises(UserError):
        roi_session.edit_regions('s1', {'action': 'shapes', 'shapes': shapes})


def test_import_cells(roi_session):
    session = roi_session
    before = pd.read_parquet(session.checkpoint('aggregateData'))
    session.checkpoint('aggregateData').unlink()
    session.import_cells()
    after = pd.read_parquet(session.checkpoint('aggregateData'))
    assert len(after) == len(before)
    assert session.state()['steps'][0]['status'] == 'open'


# --------------------------------------------------------------------------
# cycle correlation

def test_cycle_correlation_counts(session):
    rng = np.random.default_rng(1)
    data = pd.read_parquet(session.checkpoint('selectROIs'))
    data['DNA1'] += 1
    data['DNA2'] = data['DNA1'] * rng.lognormal(0, 0.3, len(data))
    data.to_parquet(session.checkpoint('areaFilter'))
    cutoffs = {'s1': (-0.1, 0.15), 's2': (0.0, 0.0)}
    expected = {}
    for sample, (lower, upper) in cutoffs.items():
        values, _ = decode(session.cells('cycleCorrelation', sample))
        expected[sample] = (
            len(values) if lower == upper
            else ((values >= lower) & (values <= upper)).sum())
        session.set_cutoffs('cycleCorrelation', sample, lower, upper)
    result = session.apply('cycleCorrelation')
    out = pd.read_parquet(session.checkpoint('cycleCorrelation'))
    assert out['Sample'].value_counts().to_dict() == expected
    assert result == {'before': 6000, 'after': sum(expected.values())}
    assert expected['s1'] < 3000


# --------------------------------------------------------------------------
# outlier pruning

@pytest.fixture
def prune_session(session):
    rng = np.random.default_rng(2)
    data = pd.read_parquet(session.checkpoint('selectROIs'))
    for marker in ('CD8', 'CD20'):
        data[marker] = rng.lognormal(6, 1, len(data)).round(1)  # with ties
    markers = pd.read_csv(session.config.inDir / 'markers.csv')
    markers = pd.concat([markers, pd.DataFrame({
        'channel_number': [3, 4], 'cycle_number': [1, 1],
        'marker_name': ['CD8', 'CD20']})])
    markers.to_csv(session.config.inDir / 'markers.csv', index=False)
    data.to_parquet(session.checkpoint('areaFilter'))
    data.to_parquet(session.checkpoint('cycleCorrelation'))
    session = Session(session.config, session.config_path)
    session.run_automatic(logTransform)
    return session


def flagged(session):
    choices = session._choices('pruneOutliers', session.abx_channels)
    return session._outdated_markers(STEPS['pruneOutliers'], choices)


def browser_percentile(values, p):
    """The arithmetic of fromPercentile() in app.js."""
    at = (len(values) - 1) * (p / 100)
    i = int(at)
    t = at - i
    a, b = values[i], values[min(i + 1, len(values) - 1)]
    return b - (b - a) * (1 - t) if t >= 0.5 else a + (b - a) * t


def test_browser_percentile_matches_numpy():
    rng = np.random.default_rng(0)
    for _ in range(3000):
        values = np.sort(rng.normal(size=rng.integers(1, 60)))
        p = round(rng.uniform(0, 100), 3)
        assert browser_percentile(values, p) == np.percentile(values, p)


def test_pruning_preview_matches_module(prune_session):
    session = prune_session
    cutoffs = {'CD3': (1.5, 99.0), 'CD8': (0.0, 97.123), 'CD20': (3.0, 100.0)}
    left = {}
    for marker, (lower, upper) in cutoffs.items():
        for sample in ('s1', 's2'):
            raw = session.outliers(marker, sample)
            n = len(raw) // 20
            values = np.frombuffer(raw, '<f8', n)
            assert (np.diff(values) >= 0).all()
            if sample in left:  # sees the survivors of the previous marker
                assert n == left[sample]
            left[sample] = int((
                (values >= browser_percentile(values, lower)) &
                (values <= browser_percentile(values, upper))).sum())
        session.set_cutoffs('pruneOutliers', marker, lower, upper)
    result = session.apply('pruneOutliers')
    out = pd.read_parquet(session.checkpoint('pruneOutliers'))
    assert out['Sample'].value_counts().to_dict() == left
    assert result == {'before': 6000, 'after': sum(left.values())}
    assert out['CD3'].min() == 0 and out['CD3'].max() <= 1
    plots = session.config.outDir / 'pruning' / 'plots'
    assert len(list(plots.glob('*_raw.png'))) == 3
    assert len(list(plots.glob('*_trimmed.png'))) == 3


def test_later_markers_flagged_when_earlier_cutoffs_change(prune_session):
    session = prune_session
    for marker in ('CD3', 'CD8', 'CD20'):
        session.set_cutoffs('pruneOutliers', marker, 0, 99)
    assert flagged(session) == set()
    session.set_cutoffs('pruneOutliers', 'CD8', 1, 99)
    assert flagged(session) == {'CD20'}
    session.set_cutoffs('pruneOutliers', 'CD20', 0, 99)  # looked at again
    assert flagged(session) == set()
    report = yaml.safe_load(open(session.report_path))['pruneOutliers']
    assert list(report) == ['CD3', 'CD8', 'CD20']


def test_facets_and_bad_percentiles(prune_session):
    facets = prune_session.facets('CD3')
    assert [plot['name'] for plot in facets['samples']] == ['s1', 's2']
    assert len(facets['samples'][0]['density']) % facets['columns'] == 0
    for lower, upper in ((5, 5), (-1, 50), (0, 101)):
        with pytest.raises(UserError):
            prune_session.set_cutoffs('pruneOutliers', 'CD3', lower, upper)
    with pytest.raises(UserError):
        prune_session.set_cutoffs('pruneOutliers', 'nope', 0, 100)


# --------------------------------------------------------------------------
# cluster check (metaQC)

@pytest.fixture
def cluster_session(session):
    """Three kinds of cells; some of each have been removed."""
    config = session.config
    pd.DataFrame({'channel_number': [1, 2, 3], 'cycle_number': [1, 1, 1],
                  'marker_name': ['DNA1', 'CD3', 'CD8']}
                 ).to_csv(config.inDir / 'markers.csv', index=False)
    rng = np.random.default_rng(4)
    n = 600
    kind = np.arange(n) % 3
    frames = []
    for sample in ('s1', 's2'):
        frames.append(pd.DataFrame({
            'CellID': np.arange(n),
            'DNA1': rng.lognormal(8, 0.1, n),
            'CD3': np.exp(3 + 2 * kind + rng.normal(0, 0.1, n)),
            'CD8': np.exp(3 + (kind == 1) + rng.normal(0, 0.1, n)),
            'X_centroid': rng.uniform(0, SIDE, n),
            'Y_centroid': rng.uniform(0, SIDE, n),
            'Area': rng.lognormal(5, 0.4, n), 'Sample': sample,
            'Condition': 'A', 'Replicate': 1}))
    data = pd.concat(frames, ignore_index=True)
    kind = np.tile(kind, 2)
    # nearly all of kind 0 is kept, nearly all of kind 1 is removed
    chance = np.array([0.03, 0.97, 0.5])[kind]
    keep = data[rng.random(len(data)) > chance]
    for module in ('aggregateData', 'selectROIs', 'intensityFilter'):
        data.to_parquet(session.checkpoint(module))
    for module in ('areaFilter', 'cycleCorrelation', 'logTransform',
                   'pruneOutliers'):
        keep.to_parquet(session.checkpoint(module))
    config.metaQC = True
    config.percentDataPerChunk = 0.5
    # the arrangement itself is not tested here; this one takes no time
    config.embeddingAlgorithmQC = 'TSNE'
    config.randomStateQC = 1
    return Session(config, session.config_path)


def test_cluster_preview_matches_module(cluster_session):
    clusters = cluster_session.clusters
    assert clusters.describe()['chunks'] == 2 and clusters.version() is None
    with pytest.raises(UserError):
        clusters.save(30, 0.9, 0.9)  # nothing to look at yet
    clusters.prepare()
    info = clusters.info()
    n = info['cells']
    labels = np.frombuffer(clusters.labels(30), '<i4')
    raw = clusters.cells()
    assert len(raw) == n * 19 and len(labels) == n
    assert len(clusters.markers()) == n * len(info['channels'])
    assert set(clusters.names(30)) == {str(i) for i in set(labels) - {-1}}
    clean = np.frombuffer(raw, 'u1', offset=n * 18) == 0
    sample = np.frombuffer(raw, '<u2', n, offset=n * 16)
    xy = np.frombuffer(raw, '<f4', n * 2, offset=n * 8).reshape(n, 2)

    # the rule in clusters.js
    kept = clean.copy()
    for cluster in set(labels):
        cells = labels == cluster
        if cluster == -1:
            kept[cells] = False
        elif clean[cells].mean() >= 0.8:
            kept[cells] = True
        elif (~clean[cells]).mean() >= 0.8:
            kept[cells] = False
    assert (kept & ~clean).any() and (~kept & clean).any()

    clusters.save(30, 0.8, 0.8)
    assert clusters.is_saved(clusters.choices(cluster_session._read_report()))
    result = cluster_session.apply('metaQC')
    assert result['restored'] > 0 and result['dropped'] > 0
    assert result['after'] == (
        result['before'] + result['restored'] - result['dropped'])
    # the module agrees about every cell of the first chunk
    out = pd.read_parquet(cluster_session.checkpoint('metaQC'))
    left = set(zip(out['Sample'], out['X_centroid'].astype('f4'),
                   out['Y_centroid'].astype('f4')))
    names = info['samples']
    assert [(names[s], x, y) in left for s, (x, y) in zip(sample, xy)
            ] == kept.tolist()


def test_cluster_data_is_rebuilt_when_cells_change(cluster_session):
    session, clusters = cluster_session, cluster_session.clusters
    clusters.prepare()
    clusters.save(30, 1, 1)
    first = clusters.version()
    assert first
    path = session.checkpoint('pruneOutliers')
    time.sleep(0.01)
    pd.read_parquet(path).iloc[10:].to_parquet(path)
    assert clusters.version() is None
    choices = clusters.choices(session._read_report())
    assert not clusters.is_saved(choices)
    with pytest.raises(UserError):
        session.apply('metaQC')
    clusters.prepare()
    assert clusters.version() not in (None, first)
    assert not clusters.is_saved(choices)  # look at the new clusters first
    kept = np.frombuffer(clusters.cells(), 'u1',
                         offset=clusters.info()['cells'] * 18) == 0
    assert kept.any()


def test_cluster_check_can_be_skipped(cluster_session):
    session, clusters = cluster_session, cluster_session.clusters
    before = pd.read_parquet(session.checkpoint('pruneOutliers'))
    assert not clusters.is_saved(clusters.choices(session._read_report()))
    clusters.switch(False)
    assert clusters.is_saved(clusters.choices(session._read_report()))
    assert session.apply('metaQC') == {
        'before': len(before), 'after': len(before)}
    assert session._output_status('metaQC', {'metaQC': 'off'}) == 'done'
    clusters.switch(True)
    assert session._output_status(
        'metaQC', {'metaQC': [30, 1.0, 1.0]}) == 'changed'


def test_no_clusters_is_explained(cluster_session):
    clusters = cluster_session.clusters
    clusters.prepare()
    clusters.save(clusters.info()['cells'], 1, 1)
    with pytest.raises(UserError, match='ambiguous'):
        cluster_session.apply('metaQC')
    for bad in ((1, 1, 1), (30, 2, 1), (30, 1, None)):
        with pytest.raises(UserError):
            clusters.save(*bad)


# --------------------------------------------------------------------------
# contrast and gating

@pytest.fixture
def gate_session(cluster_session):
    config = cluster_session.config
    config.gating = True
    data = pd.read_parquet(cluster_session.checkpoint('pruneOutliers'))
    data = logTransform(data, config, config)
    for marker in ('CD3', 'CD8'):
        data[marker] = data[marker].round(2)  # some cells lie on the gate
    for module in ('metaQC', 'PCA', 'setContrast'):
        data.to_parquet(cluster_session.checkpoint(module))
    return cluster_session


TYPES = [{'name': 'T', 'definition': ['+CD3'], 'subsets': ['CD8']},
         {'name': 'Rest', 'definition': ['-CD3', '-CD8'], 'subsets': []}]


def set_gates(session):
    session.gates.save('CD3', 's1', 1.8, rest=True)
    session.gates.save('CD8', 's1', 1.6)
    session.gates.save('CD8', 's2', 1.75)


def test_contrast(gate_session):
    session, contrast = gate_session, gate_session.contrast
    # the image has only two channels
    contrast.channels = ['DNA1', 'CD3']
    data = pd.read_parquet(session.checkpoint('PCA'))
    shown = contrast.samples(session._mtime('PCA'))
    for channel, sample in select_samples(data, contrast.channels).items():
        assert shown[channel] == sample
        raw = np.frombuffer(contrast.pixels(channel, sample), '<f8')
        low, high, offset, factor = raw[:4]
        assert low < high and (offset, factor) == (0, 1)
        assert (np.diff(raw[4:]) >= 0).all()
        thumbnail = contrast.thumbnail(channel, sample)
        height, width = np.frombuffer(thumbnail, '<f8', 2)
        assert len(thumbnail) == 32 + 2 * height * width
        assert max(height, width) <= 256
    contrast.save('CD3', 10.4, 200.6)
    contrast.save('DNA1', 5, 5.2)
    report = yaml.safe_load(open(session.report_path))['setContrast']
    assert list(report.items()) == [('DNA1', [5, 6]), ('CD3', [10, 201])]
    assert session.layer('s1', 'channel:CD3')['contrast'] == [10, 201]
    for bad in (('CD3', 5, 5), ('CD3', 'x', 5), ('nope', 1, 2)):
        with pytest.raises(UserError):
            contrast.save(*bad)
    before = session.checkpoint('PCA')
    result = session.apply('setContrast')
    assert result['before'] == result['after']
    pd.testing.assert_frame_equal(
        pd.read_parquet(session.checkpoint('setContrast')),
        pd.read_parquet(before))


def test_gating_preview_matches_module(gate_session):
    session, gates = gate_session, gate_session.gates
    with pytest.raises(UserError, match='CD3, CD8'):
        gates.preview(TYPES)
    set_gates(session)
    report = yaml.safe_load(open(session.report_path))['gating']
    assert list(report.items()) == [
        ('CD3, s1, A, 1', 1.8), ('CD3, s2, A, 1', 1.8),
        ('CD8, s1, A, 1', 1.6), ('CD8, s2, A, 1', 1.75)]
    # cells at the gate are negative, so put one gate right on some
    on = float(pd.read_parquet(session.checkpoint('PCA'))['CD8'].median())
    gates.save('CD8', 's1', on)
    report['CD8, s1, A, 1'] = on
    preview = gates.preview(TYPES)
    gates.save_classes(TYPES)
    result = session.apply('gating')
    out = pd.read_parquet(session.checkpoint('gating'))
    counts = out['class'].value_counts().to_dict()
    assert {t['name']: t['cells'] for t in preview['types']} == {
        name: counts.get(name, 0) for name in ('T', 'CD8_T', 'Rest')}
    assert preview['unclassified'] == counts.get('unclassified', 0)
    assert result['classified'] == (out['class'] != 'unclassified').mean()
    names = [t['name'] for t in preview['types']]
    for sample, group in out.groupby('Sample'):
        n = len(group)
        # the rule in app.js: positive cells are above the gate
        for marker in ('CD3', 'CD8'):
            values = np.frombuffer(gates.cells(marker, sample), '<f8', n, 8)
            assert (values > report[f'{marker}, {sample}, A, 1']).sum() == (
                group[f'{marker}_bool'].sum())
        numbers = np.frombuffer(gates.sample_patterns(sample), '<u4', n)
        types = np.array(preview['patterns'])[numbers]
        assert [names[t] if t >= 0 else 'unclassified' for t in types] == (
            group['class'].tolist())
    pages = session.config.outDir / 'gating' / 'distributions'
    assert {p.name for p in pages.iterdir()} == {
        'CD3.pdf', 'CD8.pdf', 'multipage.pdf'}
    assert (out['vector'] == [
        f'{a:d}{b:d}' for a, b in zip(out['CD3_bool'], out['CD8_bool'])]).all()


def test_only_changed_gating_pages_are_drawn_again(gate_session):
    session = gate_session
    set_gates(session)
    session.gates.save_classes(TYPES)
    session.apply('gating')
    pages = session.config.outDir / 'gating' / 'distributions'
    before = {p.name: p.stat().st_mtime_ns for p in pages.iterdir()}
    session.gates.save('CD8', 's2', 1.7)
    session.apply('gating')
    after = {p.name: p.stat().st_mtime_ns for p in pages.iterdir()}
    assert {name for name in after if after[name] != before[name]} == {
        'CD8.pdf', 'multipage.pdf'}


def test_overlapping_cell_types_are_refused(gate_session):
    session, gates = gate_session, gate_session.gates
    set_gates(session)
    overlap = [TYPES[0], {'name': 'B', 'definition': ['+CD3'], 'subsets': []}]
    assert gates.preview(overlap)['conflicts'][0]['first'] == 'T'
    with pytest.raises(UserError, match='both T and B'):
        gates.save_classes(overlap)
    # no cell fits both until the gates change
    apart = [{'name': 'A', 'definition': ['+CD3'], 'subsets': []},
             {'name': 'B', 'definition': ['+CD8'], 'subsets': []}]
    for sample in ('s1', 's2'):
        gates.save('CD3', sample, 100)
    gates.save_classes(apart)
    for sample in ('s1', 's2'):
        gates.save('CD3', sample, 0)
    with pytest.raises(UserError, match='both A and B'):
        session.apply('gating')
    assert session._mtime('gating') is None


@pytest.mark.parametrize('types', [
    [], 'T', [{'name': 'T'}], [{**TYPES[0], 'name': ' '}],
    [TYPES[0], TYPES[0]], [{**TYPES[0], 'name': 'unclassified'}],
    [{**TYPES[0], 'definition': ['CD3']}],
    [{**TYPES[0], 'definition': ['+nope']}],
    [{**TYPES[0], 'subsets': ['CD3']}],
    [{'name': 'T', 'definition': [], 'subsets': []}],
    # the subtype of T would have the same name as the second type
    [TYPES[0], {'name': 'CD8_T', 'definition': ['-CD3'], 'subsets': []}],
])
def test_bad_cell_types(gate_session, types):
    set_gates(gate_session)
    with pytest.raises(UserError):
        gate_session.gates.save_classes(types)


def test_cell_types_from_config(gate_session):
    session, gates = gate_session, gate_session.gates
    session.config._parse_classes({
        'T': {'definition': ['+CD3', 'CD8'], 'subsets': []}})
    assert gates.classes() == (
        [{'name': 'T', 'definition': ['+CD3'], 'subsets': []}], None)
    set_gates(session)
    gates.save_classes(TYPES)
    assert gates.classes() == (TYPES, None)
    # a change in the config file wins over older types saved here
    session.config._parse_classes({
        'T': {'definition': ['-CD3', '+gone'], 'subsets': []}})
    classes, problem = gates.classes()
    assert classes[0]['definition'] == ['-CD3'] and 'gone' in problem
    choices = gates.choices(session._read_report())
    assert not gates.is_saved(choices)['Cell types']


def test_gating_can_be_skipped(gate_session):
    session = gate_session
    session.gates.switch(False)
    assert session.gates.items() == ['gating']
    assert session.apply('gating')['skipped']
    out = pd.read_parquet(session.checkpoint('gating'))
    assert 'class' not in out
    choices = session.gates.choices(session._read_report())
    assert session._output_status('gating', choices) == 'done'
    session.gates.switch(True)
    choices = session.gates.choices(session._read_report())
    assert session._output_status('gating', choices) == 'changed'


def test_samples_left_out_of_gating(gate_session):
    session = gate_session
    session.config.samplesToRemoveGating = ['s2']
    assert session.gates.describe()['samples'] == ['s1']
    session.gates.save('CD3', 's1', 1.8)
    session.gates.save('CD8', 's1', 1.6)
    session.gates.save_classes(TYPES)
    session.apply('gating')
    out = pd.read_parquet(session.checkpoint('gating'))
    assert set(out['Sample']) == {'s1'}
    with pytest.raises(UserError):
        session.gates.save('CD3', 's2', 1.8)


def test_suggested_gate():
    rng = np.random.default_rng(0)
    values = np.concatenate([rng.normal(0.2, 0.03, 3000),
                             rng.normal(0.7, 0.05, 1000), [np.nan]])
    assert 0.3 < suggest_gate(values) < 0.55
    assert suggest_gate([]) == 0.5 and suggest_gate([0.3, 0.3]) == 0.3


def test_pca_runs_when_out_of_date(gate_session):
    session = gate_session
    session.config.outDir.joinpath('checkpoints', 'PCA.parquet').unlink()
    session.run_automatic(PCA)
    made = session._mtime('PCA')
    assert made and (session.config.outDir / 'PCA').is_dir()
    session.run_automatic(PCA)
    assert session._mtime('PCA') == made


def test_contrast_of_floating_point_images(gate_session):
    session, contrast = gate_session, gate_session.contrast
    contrast.channels = ['DNA1', 'CD3']
    for path in (session.config.inDir / 'tif').iterdir():
        image = tifffile.imread(path).astype('float32') / 65535 - 0.25
        tifffile.imwrite(path, image, photometric='minisblack')
    _open_tiff_cached.cache_clear()
    raw = np.frombuffer(contrast.pixels('CD3', 's1'), '<f8')
    low, high, offset, factor = raw[:4]
    assert raw[4] <= low < high <= raw[-1] and offset < 0 and factor > 1
    contrast.save('CD3', low, high)  # not rounded to whole numbers
    assert session._read_report()['setContrast']['CD3'] == [low, high]
    np.testing.assert_allclose(
        session.layer('s1', 'channel:CD3')['contrast'],
        [(low - offset) * factor, (high - offset) * factor])


# --------------------------------------------------------------------------
# clustering

@pytest.fixture
def embed_session(gate_session):
    config = gate_session.config
    config.normalizeTissueCounts = False
    config.fracForEmbedding = 0.8
    config.embeddingAlgorithm = 'TSNE'
    config.colormapAnnotationClustering = 'Condition'
    set_gates(gate_session)
    gate_session.gates.save_classes(TYPES)
    gate_session.apply('gating')
    return Session(config, gate_session.config_path)


def reference_clustering(session, size):
    """What the clustering module did before it was split into functions."""
    config = session.config
    data = pd.read_parquet(session.checkpoint('gating'))
    data = data.sample(frac=config.fracForEmbedding, replace=False,
                       random_state=5).reset_index(drop=True)
    embedding = TSNE(
        n_components=2, perplexity=config.perplexity,
        early_exaggeration=config.earlyExaggeration,
        learning_rate=config.learningRateTSNE, metric=config.metric,
        random_state=config.randomStateTSNE, init='pca', n_jobs=-1
    ).fit_transform(data[['CD3', 'CD8']])
    data['emb1'], data['emb2'] = embedding[:, 0], embedding[:, 1]
    data['cluster_2d'] = hdbscan.HDBSCAN(
        min_cluster_size=size).fit(data[['emb1', 'emb2']]).labels_
    return data


def test_clustering_preview_matches_module(embed_session):
    session, embedding = embed_session, embed_session.embedding
    assert embedding.version() is None
    with pytest.raises(UserError):
        embedding.save(30)  # nothing to look at yet
    embedding.prepare()
    info = embedding.info()
    n = info['cells']
    assert n == embedding.picked() < sum(embedding.sizes().values())
    expected = reference_clustering(session, 30)

    raw = embedding.cells()
    assert len(raw) == n * 22 and len(embedding.markers()) == n * 2
    places = np.frombuffer(raw, '<f4', n * 2).reshape(n, 2)
    assert (places == expected[['emb1', 'emb2']].to_numpy('f4')).all()
    xy = np.frombuffer(raw, '<f4', n * 2, offset=n * 8).reshape(n, 2)
    assert (xy == expected[['X_centroid', 'Y_centroid']].to_numpy('f4')).all()
    sample, kind, group = (
        np.frombuffer(raw, '<u2', n, offset=n * (16 + 2 * i)) for i in range(3))
    assert [info['samples'][i] for i in sample] == expected['Sample'].tolist()
    assert [info['types'][i] if i < 65535 else 'unclassified'
            for i in kind] == expected['class'].tolist()
    assert info['annotation'] == {'name': 'Condition', 'values': ['A']}
    assert not group.any()

    labels = np.frombuffer(embedding.labels(30), '<i4')
    assert (labels == expected['cluster_2d']).all()
    result = embedding.sweep(30)
    clustered = expected[expected['cluster_2d'] != -1]
    assert result['clusters'] == clustered['cluster_2d'].nunique() >= 2
    assert result['silhouette'] == pytest.approx(silhouette_score(
        clustered[['emb1', 'emb2']], clustered['cluster_2d']), abs=1e-5)
    summary = embedding.summary(30)
    assert sorted(summary['order']) == sorted(set(labels.tolist()) - {-1})
    assert summary['means']['0'][0] == pytest.approx(
        clustered[clustered['cluster_2d'] == 0]['CD3'].mean(), abs=1e-4)

    embedding.save(30)
    assert embedding.is_saved(embedding.choices(session._read_report()))
    outcome = session.apply('clustering')
    assert outcome['clusters'] == result['clusters']
    out = pd.read_parquet(session.checkpoint('clustering'))
    pd.testing.assert_frame_equal(out[expected.columns], expected,
                                  check_dtype=False, check_exact=True)
    assert (session.config.outDir / 'clustering/2d/TSNE_30.png').exists()
    assert (session.config.outDir / 'clustering/2d/TSNE_30_silho.pdf').exists()
    assert session._output_status('clustering', {'clustering': [30]}) == 'done'


def test_arrangement_is_kept_only_while_it_fits(embed_session):
    session, embedding = embed_session, embed_session.embedding
    embedding.prepare()
    embedding.save(30)
    first, shown = embedding.version(), embedding.describe()['version']
    choices = embedding.choices(session._read_report())
    time.sleep(0.01)
    # new cell types leave the cells where they are, but are shown
    session.gates.save_classes(TYPES[:1])
    session.apply('gating')
    assert embedding.version() == first
    assert embedding.describe()['version'] != shown
    assert embedding.info()['types'] and embedding.is_saved(choices)
    # other settings or cells do not
    session.config.perplexity += 1
    assert embedding.version() is None and not embedding.is_saved(choices)
    with pytest.raises(UserError):
        session.apply('clustering')
    session.config.perplexity -= 1
    assert embedding.version() == first
    path = session.checkpoint('gating')
    pd.read_parquet(path).iloc[10:].to_parquet(path)
    assert embedding.version() is None
    embedding.prepare()
    assert embedding.version() not in (None, first)
    assert not embedding.is_saved(choices)  # look at the new clusters first


def test_clustering_problems_are_explained(embed_session):
    session, embedding = embed_session, embed_session.embedding
    embedding.prepare()
    for bad in (1, 'x', None, 10**6):
        with pytest.raises(UserError):
            embedding.save(bad)
    with pytest.raises(UserError, match='smaller'):
        embedding.save(embedding.info()['cells'])
    (session.config.outDir / 'clustering/2d/embedding.npy').write_bytes(b'x')
    assert embedding.version() is None  # writing was interrupted
    session.config.samplesToRemoveClustering = ['s1', 's2']
    with pytest.raises(UserError, match='no cells'):
        Session(session.config, 'x').embedding.prepare()
    session.config.dimensionEmbedding = 4
    assert '2 or 3' in Session(session.config, 'x').embedding.blocker()


def test_sizes_that_do_not_fit_in_memory_are_refused(
        embed_session, monkeypatch):
    embedding = embed_session.embedding
    embedding.prepare()
    monkeypatch.setattr('cylinter.web.clusters.memory', lambda: 1e6)
    with pytest.raises(UserError, match='memory'):
        embedding.labels(200)
    assert embedding.labels(10)


def test_clustering_in_three_dimensions(embed_session):
    session = embed_session
    session.config.dimensionEmbedding = 3
    session.config.embeddingAlgorithm = 'UMAP'
    session = Session(session.config, session.config_path)
    embedding = session.embedding
    embedding.prepare()
    n = embedding.info()['cells']
    assert len(embedding.cells()) == n * 26
    embedding.save(30)
    session.apply('clustering')
    assert session._read_report()['clustering'] == {'MCS_3d': 30}
    out = pd.read_parquet(session.checkpoint('clustering'))
    assert {'emb3', 'cluster_3d'} <= set(out.columns)


# --------------------------------------------------------------------------
# results

@pytest.fixture
def results_session(embed_session):
    """Clustered cells in two groups of samples, with images and masks."""
    session, config = embed_session, embed_session.config
    rng = np.random.default_rng(1)
    for sample in ('s1', 's2'):
        tifffile.imwrite(
            config.inDir / 'tif' / f'{sample}.tif',
            rng.integers(0, 4000, (3, SIDE, SIDE), dtype='uint16'),
            photometric='minisblack', tile=(256, 256))
        mask = np.zeros((SIDE, SIDE), dtype='uint32')
        mask[0, :600] = np.arange(600)  # cut_cells wants every CellID
        tifffile.imwrite(config.inDir / 'mask' / f'{sample}.tif', mask)
    config.sampleStatuses = dict(zip(
        config.sampleStatuses, ('X-TRUE, Y-A', 'X-FALSE, Y-A')))
    config.controlGroups, config.numThumbnails = ['X-FALSE'], 4
    data = pd.read_parquet(session.checkpoint('gating'))
    del data['class']  # cutting out cells is slow; one test adds it back
    data['emb1'] = data['emb2'] = 0.0
    data['cluster_2d'] = np.where(data['CD3'] > 1.9, 1, 0)
    data.loc[data.index[:50], 'cluster_2d'] = -1
    data.to_parquet(session.checkpoint('clustering'))
    return Session(config, session.config_path)


def results_status(session):
    return session._output_status('curateThumbnails', session._choices(
        'curateThumbnails', ['curateThumbnails']))


def unpack(raw):
    length = int(np.frombuffer(raw, '<u4', 1)[0])
    about = json.loads(raw[4:4 + length])
    return about, np.frombuffer(raw, 'u1', offset=4 + length)


def test_results_match_modules(results_session):
    session, results = results_session, results_session.results
    assert session.state()['steps'][-1]['name'] == 'curateThumbnails'
    data = pd.read_parquet(session.checkpoint('clustering'))
    data['class'] = pd.read_parquet(session.checkpoint('gating'))['class']
    data.to_parquet(session.checkpoint('clustering'))
    assert results_status(session) == 'open'
    session.apply('curateThumbnails')
    assert results_status(session) == 'done'
    for module in ('clustermap', 'frequencyStats', 'curateThumbnails'):
        out = pd.read_parquet(session.checkpoint(module))
        pd.testing.assert_frame_equal(out[data.columns], data)

    info = results.info()
    json.dumps(info, allow_nan=False)
    clusters, types = info['kinds']
    assert [p['id'] for p in clusters['populations']] == ['0', '1']
    for kind in (clusters, types):
        # one declaration has two groups, the other only one
        (comparison,), (reason,) = kind['comparisons'], kind['reasons']
        assert 'Y-A' in reason and comparison['test'] == 'X-TRUE'
        for population in kind['populations']:
            of = data[data[kind['key']].astype(str) == population['id']]
            counts = of['Sample'].value_counts()
            assert population['counts'] == counts.to_dict()
            # what the browser draws is what the module compared
            share = {s: counts.get(s, 0) / kind['totals'][s]
                     for s in ('s1', 's2')}
            saved = comparison['stats'][population['id']]
            assert saved['dif'] == pytest.approx(share['s1'] - share['s2'])
            assert kind['means'][population['id']] == pytest.approx(
                of[info['channels']].mean().tolist(), abs=1e-4)

    raw = results.cells('s2')
    mine = data[data['Sample'] == 's2']
    n = len(mine)
    assert len(raw) == n * 16
    codes = np.frombuffer(raw, '<i4', n, offset=8 * n)
    assert np.array_equal(codes, mine['cluster_2d'])


def test_thumbnails_show_the_cells_they_name(results_session):
    session, results = results_session, results_session.results
    outlines = np.zeros((SIDE, SIDE), dtype='uint16')
    outlines[::50] = 9
    tifffile.imwrite(session.config.inDir / 'seg' / 's1.tif', outlines)
    session = Session(session.config, session.config_path)
    results = session.results
    report = session._read_report()
    report['setContrast'] = {'DNA1': [100, 3000], 'CD3': [0, 2000]}
    session._replace_file(session.report_path, yaml.safe_dump(report))
    session.apply('curateThumbnails')
    for sample, outlined in (('s1', True), ('s2', False)):
        about, images = unpack(results.thumbnails('cluster_2d', '1', sample))
        assert about['markers'][0] == 'DNA1' and len(about['cells']) == 4
        assert about['outlines'] == outlined
        side = session.config.windowSize
        images = images.reshape(len(about['markers']) + outlined, 4, side, side)
        image = tifffile.imread(session.config.inDir / 'tif' / f'{sample}.tif')
        channels = {'DNA1': (0, 100, 3000), 'CD3': (1, 0, 2000)}
        inside = 0
        for k, (x, y) in enumerate(about['cells']):
            top, left = int(y) - side // 2, int(x) - side // 2
            if min(top, left) < 0 or max(top, left) + side > SIDE:
                continue
            inside += 1
            for i, marker in enumerate(about['markers']):
                if marker in channels:
                    channel, low, high = channels[marker]
                    part = image[channel, top:top + side, left:left + side]
                    expected = np.clip((part - float(low)) / (high - low), 0, 1)
                    assert np.abs(images[i, k] - expected * 255).max() <= 0.51
        assert inside
    for bad in (('cluster_2d', '9', 's1'), ('class', '../x', 's1'),
                ('cluster_2d', '1', 's3'), ('Sample', '1', 's1')):
        with pytest.raises(UserError):
            results.thumbnails(*bad)


def test_results_of_other_clusters_are_replaced(results_session):
    session, results = results_session, results_session.results
    session.apply('curateThumbnails')
    folder = session.config.outDir / 'clustering/2d/thumbnails/cluster_2d'
    made = (folder / '1.pdf').stat().st_mtime_ns
    (folder / 'notes.txt').write_text('mine')
    # with nothing new, no gallery is made again
    session.apply('curateThumbnails')
    assert (folder / '1.pdf').stat().st_mtime_ns == made
    # a run that was interrupted continues with what is missing
    (folder / 'completed.txt').write_text('[np.int64(1)]')  # as once written
    (folder / '0.pdf').unlink()
    session.apply('curateThumbnails')
    assert (folder / '0.pdf').exists()
    assert (folder / '1.pdf').stat().st_mtime_ns == made

    data = pd.read_parquet(session.checkpoint('clustering'))
    data['cluster_2d'] = 0
    data.to_parquet(session.checkpoint('clustering'))
    assert results_status(session) == 'changed'
    session.apply('curateThumbnails')
    assert (folder / '0.pdf').exists() and not (folder / '1.pdf').exists()
    assert (folder / 'notes.txt').exists()
    session.config.numThumbnails = 2
    assert results_status(session) == 'changed'


def test_results_without_masks_groups_or_types(results_session):
    session, config = results_session, results_session.config
    (config.inDir / 'mask' / 's2.tif').unlink()
    config.controlGroups = ['nope']
    data = pd.read_parquet(session.checkpoint('clustering'))
    data['class'] = 'unclassified'
    data.to_parquet(session.checkpoint('clustering'))
    session = Session(config, session.config_path)
    session.apply('curateThumbnails')
    clusters, types = session.results.info()['kinds']
    assert not types['populations'] and not clusters['comparisons']
    assert any('controlGroups' in reason for reason in clusters['reasons'])
    assert unpack(session.results.thumbnails('cluster_2d', '0', 's1'))[0]['cells']
    about, _ = unpack(session.results.thumbnails('cluster_2d', '0', 's2'))
    assert 'mask' in about['problem']
    config.controlGroups = ['X-FALSE']  # nothing to compare, but no crash
    Session(config, session.config_path).apply('curateThumbnails')


def test_region_preview_matches_result_at_every_pixel():
    # curved and slanted edges far from the left border, where drawing only
    # the area around a region used to misplace single pixels
    rng = np.random.default_rng(0)
    height, width = 180, 900
    ys, xs = (i.ravel() for i in np.mgrid[0:height, 0:width])
    for i in range(150):
        cy, cx = rng.uniform(0, height), rng.uniform(300, width)
        ry, rx = rng.uniform(5, 90), rng.uniform(5, 300)
        if i % 2:
            kind = 'ellipse'
            verts = [[cy - ry, cx - rx], [cy - ry, cx + rx],
                     [cy + ry, cx + rx], [cy + ry, cx - rx]]
        else:
            kind = 'polygon'
            angles = np.sort(rng.uniform(0, 2 * np.pi, 6))
            verts = np.c_[cy + ry * np.sin(angles),
                          cx + rx * np.cos(angles)].tolist()
        shapes = regions.parse_shapes([[kind, verts]])
        np.testing.assert_array_equal(
            regions.removed_cells(
                regions.Selection(shapes), (height, width), ys, xs, True),
            shapes_to_mask(shapes, (height, width)).ravel())
