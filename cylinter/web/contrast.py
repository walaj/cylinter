"""The setContrast step: black and white levels for each channel."""

import math

import numpy as np
import pandas as pd

from ..modules.setContrast import select_samples, setContrast
from ..utils import TIFF_LOCK
from .cache import once_per_key
from .regions import UserError

NAME = setContrast.__name__
PIXELS = 200_000  # enough for a histogram
THUMBNAIL = 256


class Contrast:

    def __init__(self, session):
        self.session = session
        self.channels = [
            session.config.counterstainChannel, *session.abx_channels]

    def _pyramid(self, channel, sample):
        if channel not in self.channels:
            raise UserError(f'Unknown channel {channel}.')
        return self.session._open_layer(sample, f'channel:{channel}')

    @once_per_key(maxsize=1)
    def samples(self, mtime):
        """{channel: the sample on which napari would show it}. One channel
        is read at a time, because all of them can be a lot of data."""
        path = self.session.checkpoint('PCA')
        names = pd.read_parquet(path, columns=['Sample'])
        chosen = {}
        for channel in self.channels:
            names[channel] = pd.read_parquet(path, columns=[channel])[channel]
            chosen.update(select_samples(names, [channel]))
            del names[channel]
        return {channel: str(sample) for channel, sample in chosen.items()}

    def pixels(self, channel, sample):
        """Bytes: float64 suggested black and white level, offset and factor
        of the pixels sent as tiles, then up to about 200,000 pixel values,
        ascending. All but the offset and factor are in the image's units."""
        levels, offset, factor, auto = self._pyramid(channel, sample)
        level = [x for x in levels if x.size >= 5 * PIXELS] or levels[:1]
        level = level[-1]
        step = max(1, math.ceil(math.sqrt(level.size / PIXELS)))
        with TIFF_LOCK:
            values = np.asarray(level[::step, ::step])
        values = np.nan_to_num(values.astype('float64')).ravel()
        head = [auto[0] / factor + offset, auto[1] / factor + offset,
                offset, factor]
        return np.concatenate([head, np.sort(values)]).astype('<f8').tobytes()

    def thumbnail(self, channel, sample):
        """Bytes: float64 height, width, offset and factor, then uint16
        pixels, scaled like those sent as tiles."""
        levels, offset, factor, _ = self._pyramid(channel, sample)
        level = [x for x in levels if max(x.shape) >= THUMBNAIL] or levels[:1]
        level = level[-1]
        step = math.ceil(max(level.shape) / THUMBNAIL)
        with TIFF_LOCK:
            image = np.asarray(level[::step, ::step])
        head = np.array([*image.shape, offset, factor], dtype='<f8')
        return head.tobytes() + self.session._to_uint16(
            image, offset, factor).tobytes()

    def save(self, channel, low, high):
        session = self.session
        try:
            low, high = float(low), float(high)
        except (TypeError, ValueError):
            raise UserError('Levels must be numbers.') from None
        if not (math.isfinite(low) and math.isfinite(high) and low < high):
            raise UserError('The black level must be below the white level.')
        if channel not in self.channels:
            raise UserError(f'Unknown channel {channel}.')
        with session.lock:
            session._check_idle()
            sample = self.samples(session.input_mtime(NAME))[channel]
            if self._pyramid(channel, sample)[0][0].dtype.kind in 'ui':
                low = round(low)  # whole numbers, as napari saves them
                high = max(round(high), low + 1)
            report = session._read_report()
            session._remember_output(
                NAME, session._choices(NAME, self.channels, report))
            if report.get(NAME) is None:
                report[NAME] = {}
            report[NAME][channel] = [low, high]
            session._write_report(report, NAME)
