"""Tests for the browser interface's server side (cylinter.web)."""

import http.client
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest
import tifffile
import yaml

from cylinter.config import Config
from cylinter.modules.areaFilter import apply_area_cutoffs
from cylinter.modules.intensityFilter import apply_intensity_cutoffs
from cylinter.web.server import make_server
from cylinter.web.session import Session, UserError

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
        markersToExclude=[], classes=None)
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
    return [step['status'] for step in session.state()['steps']]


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
            lambda rc: session.tile('s1', 'counterstain', 0, *rc), jobs))
    for (row, col), raw in zip(jobs, tiles):
        part = expected[row * 512:(row + 1) * 512, col * 512:(col + 1) * 512]
        assert np.array_equal(np.frombuffer(raw, '<u2').reshape(part.shape), part)
    assert list(session.image('s1')['layers']) == ['counterstain']  # no seg file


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
        saved = json.loads(reply)['steps'][0]['samples']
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


def test_apply_functions_are_the_modules_own():
    from cylinter.modules import areaFilter, intensityFilter  # noqa: F401
    from cylinter.web.session import STEPS
    assert STEPS['intensityFilter'].apply is apply_intensity_cutoffs
    assert STEPS['areaFilter'].apply is apply_area_cutoffs
