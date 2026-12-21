"""ROI and artifact selections of the selectROIs step, with undo.

Selections are stored exactly where the napari module keeps them: shapes in
the QC report, artifact masks in outDir/ROIs/masks/classical/*.pkl. Until
they are saved, edits live in a Draft in memory.
"""

import hashlib
import math
import os
import pickle
from dataclasses import dataclass, field, replace

import numpy as np
from PIL import Image, ImageDraw
from skimage.morphology import flood

from ..utils import (
    ArtifactInfo, artifact_detector_v3, sample_mask, triangulate_ellipse
)

DOWNSCALE = 2  # pyramid level used for artifact detection, as in napari
MAX_UNDO = 100
MAX_UNDO_BYTES = 500_000_000
SHAPE_TYPES = {'polygon', 'rectangle', 'ellipse', 'path', 'line'}


class UserError(Exception):
    """A problem the user can act on; the message is shown in the browser."""


@dataclass(frozen=True)
class Selection:
    """One sample's selections. Never modified in place, so undo is cheap."""
    shapes: tuple = ()        # ((type, ((y, x), ...)), ...)
    artifacts: dict = field(default_factory=dict)  # channel: ArtifactInfo

    def with_artifact(self, channel, info):
        artifacts = {k: v for k, v in self.artifacts.items() if k != channel}
        if info is not None:
            artifacts[channel] = info
        return replace(self, artifacts=artifacts)

    def fingerprint(self):
        """JSON-ready value that changes whenever the selection does."""
        return {
            'shapes': [[kind, [list(v) for v in verts]]
                       for kind, verts in self.shapes],
            'artifacts': {
                channel: mask_digest(info)
                for channel, info in sorted(self.artifacts.items())
            },
        }


def mask_digest(info):
    digest = getattr(info, '_digest', None)
    if digest is None or digest[0] is not info.mask:
        packed = np.packbits(info.mask > 0)
        digest = info._digest = (info.mask, hashlib.sha1(packed).hexdigest())
    return digest[1]


class Draft:

    def __init__(self, selection):
        self.saved = self.current = selection
        self.history = []

    @property
    def edited(self):
        return (self.current is not self.saved and
                self.current.fingerprint() != self.saved.fingerprint())

    def change(self, selection):
        self.history.append(self.current)
        self.current = selection
        masks, total = set(), 0
        for index in range(len(self.history) - 1, -1, -1):
            for info in self.history[index].artifacts.values():
                if id(info.mask) not in masks:
                    masks.add(id(info.mask))
                    total += info.mask.nbytes
            if len(self.history) - index > MAX_UNDO or total > MAX_UNDO_BYTES:
                del self.history[:index + 1]
                break

    def undo(self):
        if self.history:
            self.current = self.history.pop()


# ------------------------------------------------------------------- shapes

def parse_shapes(value):
    """Validate shapes from the browser or the QC report."""
    try:
        shapes = []
        for kind, verts in value:
            if kind not in SHAPE_TYPES:
                raise ValueError
            verts = np.array(verts, dtype=float)
            if (verts.ndim != 2 or verts.shape[1] != 2 or
                    not 2 <= len(verts) <= 50_000 or
                    not np.isfinite(verts).all() or np.abs(verts).max() > 1e7 or
                    (kind == 'ellipse' and len(verts) != 4)):
                raise ValueError
            verts = np.round(verts).astype(int)
            shapes.append((kind, tuple(map(tuple, verts.tolist()))))
        return tuple(shapes)
    except (TypeError, ValueError):
        raise UserError('The region outline is not valid.') from None


def cells_in_shapes(shapes, image_shape, ys, xs):
    """Whether each cell lies in any shape.

    Draws shapes the way apply_roi_selections() does, but only within their
    bounding boxes, so it is fast enough to follow edits of large images.
    """
    height, width = image_shape
    inside = np.zeros(len(ys), dtype=bool)
    for kind, verts in shapes:
        verts = np.array(verts)
        if kind == 'ellipse':
            verts = triangulate_ellipse(verts)[0]
        top, left = np.maximum(np.floor(verts.min(axis=0)).astype(int), 0)
        bottom, right = np.minimum(
            np.ceil(verts.max(axis=0)).astype(int) + 1, (height, width))
        if bottom <= top or right <= left:
            continue
        near = np.flatnonzero(
            (ys >= top) & (ys < bottom) & (xs >= left) & (xs < right))
        if not len(near):
            continue
        image = Image.new('L', (int(right - left), int(bottom - top)))
        ImageDraw.Draw(image).polygon(
            [(x, y) for y, x in (verts - [top, left]).tolist()],
            outline=1, fill=1
        )
        mask = np.array(image, dtype=bool)
        inside[near] |= mask[ys[near] - top, xs[near] - left]
    return inside


def removed_cells(selection, image_shape, ys, xs, remove_inside):
    """Whether each cell is dropped by apply_roi_selections()."""
    removed = cells_in_shapes(selection.shapes, image_shape, ys, xs)
    if not remove_inside:
        removed = ~removed
    for info in selection.artifacts.values():
        removed |= sample_mask(info.mask > 0, image_shape, ys, xs)
    return removed


# ---------------------------------------------------------------- artifacts

def detect(levels, sensitivity):
    """Run CyLinter's detector; sensitivity None means automatic."""
    if len(levels) <= DOWNSCALE:
        raise UserError('Artifact detection needs an image with at least '
                        f'{DOWNSCALE + 1} pyramid levels.')
    h = None if sensitivity is None else 255 - sensitivity
    try:
        mask, transformed, seeds, tols, h = artifact_detector_v3(
            levels, downscale=DOWNSCALE, h=h
        )
    except ValueError:
        if h is not None:
            raise
        # the automatic threshold needs some contrast to work with
        raise UserError('This image has too little contrast to choose the '
                        'sensitivity automatically. Set it by hand.') from None
    return ArtifactInfo(
        {'downscale': DOWNSCALE, 'sensitivity': 255 - int(h)}, mask,
        transformed, dict(zip(range(len(seeds)), seeds)), tols
    )


def _fill(info, seed, tolerance):
    return flood(info.transformed, seed_point=tuple(int(i) for i in seed),
                 tolerance=tolerance)


def _seed_position(info, seed_id):
    """Position of a seed in the info's seeds, given its id as text."""
    for position, key in enumerate(info.seeds):
        if str(key) == str(seed_id):
            return position, key
    raise UserError('That seed point no longer exists.')


def _copy(info, mask, seeds, tols):
    return ArtifactInfo(info.params, mask, info.transformed, seeds,
                        np.array(tols, dtype=int))


def set_tolerance(info, seed_id, tolerance):
    position, key = _seed_position(info, seed_id)
    tols = list(info.tols)
    mask = (info.mask + _fill(info, info.seeds[key], tolerance)
            - _fill(info, info.seeds[key], tols[position]))
    tols[position] = tolerance
    return _copy(info, mask, info.seeds, tols)


def add_seed(info, y, x, image_shape):
    height, width = info.mask.shape
    seed = np.array([
        math.floor((y + 0.5) * height / image_shape[0]),
        math.floor((x + 0.5) * width / image_shape[1])
    ])
    if not (0 <= seed[0] < height and 0 <= seed[1] < width):
        raise UserError('Place the seed point on the image.')
    numbers = [k for k in info.seeds if isinstance(k, (int, np.integer))]
    seeds = {**info.seeds, max(numbers, default=-1) + 1: seed}
    return _copy(info, info.mask + _fill(info, seed, 0), seeds,
                 [*info.tols, 0])


def remove_seed(info, seed_id):
    position, key = _seed_position(info, seed_id)
    tols = list(info.tols)
    mask = info.mask - _fill(info, info.seeds[key], tols.pop(position))
    seeds = {k: v for k, v in info.seeds.items() if k != key}
    return _copy(info, mask, seeds, tols)


def describe(info, image_shape):
    """What the browser needs to show and edit one channel's artifacts."""
    factor = np.array(image_shape) / info.mask.shape
    return {
        'version': mask_digest(info)[:12],
        'sensitivity': info.params.get('sensitivity'),
        'maxTolerance': int(info.transformed.max()) - int(info.transformed.min()),
        'seeds': [
            {'id': str(key), 'tolerance': int(tol),
             'at': ((np.asarray(seed) + 0.5) * factor - 0.5).tolist()}
            for (key, seed), tol in zip(info.seeds.items(), info.tols)
        ],
    }


# -------------------------------------------------------------------- files

class ArtifactFiles:
    """The napari module's {channel}_artifact_mask.pkl files."""

    def __init__(self, folder):
        self.folder = folder
        self.cache = {}

    def _path(self, channel):
        return os.path.join(self.folder, f'{channel}_artifact_mask.pkl')

    def load(self, channel):
        """{sample: ArtifactInfo}"""
        try:
            stat = os.stat(self._path(channel))
        except FileNotFoundError:
            return {}
        key = (stat.st_mtime_ns, stat.st_size)
        if self.cache.get(channel, (None,))[0] != key:
            with open(self._path(channel), 'rb') as f:
                self.cache[channel] = (key, pickle.load(f))
        return self.cache[channel][1]

    def save(self, channel, sample, info):
        old = self.load(channel)
        if old.get(sample) is info:
            return
        infos = {k: v for k, v in old.items() if k != sample}
        if info is not None:
            infos[sample] = info
        path = self._path(channel)
        if not infos:
            os.remove(path)
            return
        os.makedirs(self.folder, exist_ok=True)
        # plain copies: the cached digests and napari layers stay out of files
        plain = {
            k: ArtifactInfo(v.params, v.mask, v.transformed, v.seeds, v.tols)
            for k, v in infos.items()
        }
        with open(f'{path}.tmp', 'wb') as f:
            pickle.dump(plain, f)
        os.replace(f'{path}.tmp', path)
