import os
import sys
import re
import glob
import yaml
import logging
import functools
import threading
from dataclasses import dataclass
from typing import Dict
from uuid import uuid4
import warnings

import numpy as np
import pandas as pd

import math
from natsort import natsorted

import seaborn as sns
from matplotlib import colors
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.widgets import LassoSelector
from matplotlib.colors import TwoSlopeNorm

import napari
import zarr
import dask.array as da
import tifffile
from PIL import Image, ImageDraw

import skimage
from skimage.filters.rank import minimum as rank_min
from skimage.filters.rank import maximum as rank_max
from skimage.filters.rank import gradient, mean
from skimage.measure import label 

from skimage.morphology import disk, h_maxima, flood, local_maxima
from skimage.exposure import rescale_intensity

from scipy.stats import norm
from scipy.signal import argrelextrema
from sklearn.mixture import GaussianMixture

from napari.utils.notifications import notification_manager, Notification, NotificationSeverity

logger = logging.getLogger(__name__)

# Open TIFFs are shared (see _open_tiff_cached), and parsing one while another
# thread reads from it corrupts both. Only the browser interface uses threads.
TIFF_LOCK = threading.RLock()

SUPPORTED_EXTENSIONS = ['.csv']


def log_banner(log_function, msg):
    """Call log_function with a blank line, msg, and an underline."""
    
    log_function("")
    log_function(msg)
    log_function("-" * len(msg))


def log_multiline(log_function, msg):
    """Call log_function once for each line of msg."""
    
    for line in msg.split("\n"):
        log_function(line)


TIF_EXTENSIONS = ['.ome.tif', '.tif']


def _find_standard_file(folder, key, extensions):
    """Return the path of the file in folder named <key><ext>, or None.

    Exact <key><ext> matches are preferred (in the order of extensions);
    otherwise fall back to the historical "<key>.*<last ext>" glob.
    """

    for ext in extensions:
        path = os.path.join(folder, f'{key}{ext}')
        if os.path.isfile(path):
            return path

    matches = sorted(
        glob.glob(os.path.join(glob.escape(folder), f'{glob.escape(key)}.*{extensions[-1][1:]}'))
    )
    return matches[0] if matches else None


def input_check(self):
    """Validate the input directory and return (layout, markers_filepath).

    The result is cached on the QC object because this function is called
    by every module (and by GUI callbacks) and would otherwise re-scan the
    input directory each time.
    """

    cached = getattr(self, '_input_check_result', None)
    if cached is not None:
        return cached

    result = _input_check(self)
    try:
        self._input_check_result = result
    except AttributeError:
        pass
    return result


def _input_check(self):

    # check for redundant sampleMetadata keys
    if len(set(self.sampleNames.keys())) != len(self.sampleNames.keys()):
        logger.info('Aborting; sampleMetadata contains redundant keys.')
        sys.exit()

    if not os.path.isdir(self.inDir):
        logger.info(f'Aborting; input directory "{self.inDir}" does not exist.')
        sys.exit()
    if not os.access(self.inDir, os.R_OK):
        logger.info(f'Aborting; input directory "{self.inDir}" is not readable.')
        sys.exit()

    contents = os.listdir(self.inDir)

    # The standard layout requires markers.csv plus "csv" and "tif" folders.
    # "seg" (segmentation outlines) and "mask" (segmentation masks) folders
    # are optional: modules that use them degrade gracefully when absent.
    standard_required = ['markers.csv', 'csv', 'tif']
    if any(element not in contents for element in standard_required):

        ##########################################################################################
        # if not, check for mcmicro input directory

        if any('--' not in key for key in self.sampleNames.keys()):
            missing = [e for e in standard_required if e not in contents]
            logger.info(
                f'Aborting; input directory "{self.inDir}" is missing {missing} and '
                'sampleMetadata keys are not in MCMICRO format '
                '(<sample>--<segmentation-method>_<object>). For the standard layout, '
                'provide markers.csv plus "csv" and "tif" folders ("seg" and "mask" '
                'folders are optional).'
            )
            sys.exit()

        # test for TMA data
        if 'dearray' in contents:
            try:
                markers = pd.read_csv(os.path.join(self.inDir, 'markers.csv'))
            except FileNotFoundError:
                logger.info(
                    'Aborting; markers.csv file not found. Include markers.csv '
                    'or ensure input file path ("inDir") is correct in cylinter_config.yml'
                )
                sys.exit()
            
            for key in self.sampleNames.keys():

                sample_name = key.split('--')[0]
                segmentation_method = key.split('--')[1].split('_')[0]
                segmentation_object = key.split('--')[1].split('_')[1]

                try:
                    glob.glob(
                        os.path.join(self.inDir, 'quantification', f'{key}*.csv'))[0]
                except IndexError:
                    logger.info(
                        f'sampleMetadata key {sample_name} in cylinter_config.yml does '
                        'not match a CSV filename.'
                    )
                    sys.exit()

                try:
                    glob.glob(
                        os.path.join(
                            self.inDir, 'dearray', f'{sample_name}*.tif'))[0] 
                except IndexError:
                    logger.info(f'Aborting; OME-TIFF for sample {sample_name} not found.')
                    sys.exit()

                try:
                    glob.glob(
                        os.path.join(self.inDir, 'qc/s3seg',
                                     f"{segmentation_method}-{sample_name}", 
                                     f"{segmentation_object}*.tif"))[0]
                except IndexError:
                    logger.warning(
                        f'Segmentation outlines for sample {sample_name} not found; '
                        'continuing without them.'
                    )
                
                try:
                    glob.glob(
                        os.path.join(self.inDir, 'segmentation',
                                     f"{segmentation_method}-{sample_name}",
                                     f"{segmentation_object}*.tif"))[0]
                except IndexError:
                    logger.warning(
                        f'Segmentation mask for sample {sample_name} not found; '
                        'continuing without it.'
                    )

            markers_filepath = os.path.join(self.inDir, 'markers.csv')
            return 'mcmicro_TMA', markers_filepath

        else:
            # test for WSI data

            try:
                markers = pd.read_csv(os.path.join(self.inDir, 'markers.csv'))
            except FileNotFoundError:
                logger.info(
                    'Aborting; markers.csv file not found. Include markers.csv '
                    'or ensure input file path ("inDir") is correct in cylinter_config.yml')
                sys.exit()
            
            # check that samples specified in cylinter_config.yml each have
            # a csv, tif, seg, and mask file
            markers_list = []
            for key in self.sampleNames.keys():
                
                sample_name = key.split('--')[0]
                segmentation_method = key.split('--')[1].split('_')[0]
                segmentation_object = key.split('--')[1].split('_')[1]

                try:
                    markers = pd.read_csv(os.path.join(self.inDir, sample_name, 'markers.csv'))
                    markers_list.append(markers)
                except FileNotFoundError:
                    logger.info(f'Aborting; markers.csv file for sample {sample_name} not found.')
                    sys.exit()
                
                try:
                    glob.glob(
                        os.path.join(self.inDir, sample_name, 'quantification', f'{key}*.csv'))[0]
                except IndexError:
                    logger.info(
                        f'sampleMetadata key {sample_name} in cylinter_config.yml does '
                        'not match a CSV filename.'
                    )
                    sys.exit()
                
                try:
                    glob.glob(
                        os.path.join(
                            self.inDir, sample_name, 'registration', f'{sample_name}*.tif'))[0] 
                except IndexError:
                    logger.info(f'Aborting; OME-TIFF for sample {sample_name} not found.')
                    sys.exit()

                try:
                    glob.glob(
                        os.path.join(self.inDir, sample_name, 'qc/s3seg',
                                     f"{segmentation_method}-{sample_name}", 
                                     f"{segmentation_object}*.tif"))[0]
                except IndexError:
                    logger.warning(
                        f'Segmentation outlines for sample {sample_name} not found; '
                        'continuing without them.'
                    )
                
                try:
                    glob.glob(
                        os.path.join(self.inDir, sample_name, 'segmentation',
                                     f"{segmentation_method}-{sample_name}",
                                     f"{segmentation_object}*.tif"))[0]
                except IndexError:
                    logger.warning(
                        f'Segmentation mask for sample {sample_name} not found; '
                        'continuing without it.'
                    )

            # check that all markers.csv files are identical (if not, which is one is correct?)
            if not all(markers.equals(markers_list[0]) for markers in markers_list):
                logger.info('Aborting; markers.csv files differ between samples.')
                sys.exit()
            
            markers_filepath = os.path.join(
                self.inDir, list(self.sampleNames.keys())[0].split('--')[0], 'markers.csv'
            )
            return 'mcmicro_WSI', markers_filepath

        ##########################################################################################

    # next, check that each sample in sampleMetadata has its input files
    keys = list(self.sampleNames.keys())
    folders = {
        'csv': (['.csv'], True), 'tif': (TIF_EXTENSIONS, True),
        'seg': (TIF_EXTENSIONS, False), 'mask': (TIF_EXTENSIONS, False),
    }
    abort = False
    for folder_name, (extensions, required) in folders.items():
        folder = os.path.join(self.inDir, folder_name)
        log = logger.info if required else logger.warning

        if not os.path.isdir(folder):
            # only reachable for optional folders
            logger.warning(
                f'Input folder "{folder_name}" not found; continuing without it.'
            )
            continue
        if not os.access(folder, os.R_OK):
            log(f'Input folder "{folder}" is not readable.')
            abort = abort or required
            continue

        missing = [
            key for key in keys if _find_standard_file(folder, key, extensions) is None
        ]
        if missing:
            if required:
                logger.info(
                    f'Aborting; "{folder_name}" folder has no file for sampleMetadata '
                    f'key(s) {missing}. Expected <key>{" or <key>".join(extensions)} '
                    '(TIF/OME-TIFF files should end in ".tif", not ".tiff").'
                )
                abort = True
            else:
                logger.warning(
                    f'"{folder_name}" folder has no file for sample(s) {missing}; '
                    'continuing without them.'
                )
    if abort:
        sys.exit()

    markers_filepath = os.path.join(self.inDir, 'markers.csv')
    return 'standard', markers_filepath


def _first_match(pattern):
    """Return the first path matching a glob pattern, or None."""

    matches = sorted(glob.glob(pattern))
    return matches[0] if matches else None


def get_filepath(self, check, sample, file_type):
    """Return the path to a sample's input file.

    None is returned (rather than raising) when an optional segmentation
    outline ("SEG") or mask ("MASK") file is absent.
    """

    sampleMetadata_key = next(
        (key for key, val in self.sampleNames.items() if val == sample), None
    )

    if check == 'standard':
        folder_name, extensions = {
            'CSV': ('csv', ['.csv']), 'TIF': ('tif', TIF_EXTENSIONS),
            'SEG': ('seg', TIF_EXTENSIONS), 'MASK': ('mask', TIF_EXTENSIONS),
        }[file_type]
        file_path = _find_standard_file(
            os.path.join(self.inDir, folder_name), str(sampleMetadata_key), extensions
        )
        if file_path is None and file_type in ('CSV', 'TIF'):
            logger.info(
                f'Aborting; {file_type} file for sample {sample} not found in '
                f'"{os.path.join(self.inDir, folder_name)}".'
            )
            sys.exit()

    elif check == 'mcmicro_TMA':
        sample_name = sampleMetadata_key.split('--')[0]
        segmentation_method = sampleMetadata_key.split('--')[1].split('_')[0]
        segmentation_object = sampleMetadata_key.split('--')[1].split('_')[1]

        if file_type == 'CSV':
            file_path = os.path.join(
                self.inDir, 'quantification', f'{sampleMetadata_key}.csv'
            )
        if file_type == 'TIF':
            file_path = glob.glob(
                os.path.join(self.inDir, 'dearray', f"{sample_name}.*tif"))[0]
        if file_type == 'SEG':
            file_path = _first_match(
                os.path.join(self.inDir, 'qc/s3seg',
                             f"{segmentation_method}-{sample_name}", 
                             f"{segmentation_object}*.tif"))
        if file_type == 'MASK':
            file_path = _first_match(
                os.path.join(self.inDir, 'segmentation',
                             f"{segmentation_method}-{sample_name}", 
                             f"{segmentation_object}*.tif"))

    elif check == 'mcmicro_WSI':
        sample_name = sampleMetadata_key.split('--')[0]
        segmentation_method = sampleMetadata_key.split('--')[1].split('_')[0]
        segmentation_object = sampleMetadata_key.split('--')[1].split('_')[1]
        
        if file_type == 'CSV':
            file_path = os.path.join(
                self.inDir, sample_name, 'quantification', f'{sampleMetadata_key}.csv'
            )
        if file_type == 'TIF':
            file_path = glob.glob(
                os.path.join(self.inDir, sample_name, 'registration', f"{sample_name}.*tif"))[0]
        if file_type == 'SEG':
            file_path = _first_match(
                os.path.join(self.inDir, sample_name, 'qc/s3seg',
                             f"{segmentation_method}-{sample_name}", 
                             f"{segmentation_object}*.tif"))
        if file_type == 'MASK':
            file_path = _first_match(
                os.path.join(self.inDir, sample_name, 'segmentation',
                             f"{segmentation_method}-{sample_name}", 
                             f"{segmentation_object}*.tif"))

    return file_path


def napari_notification(msg):
    
    notification_ = Notification(msg, severity=NotificationSeverity.INFO)
    notification_manager.dispatch(notification_)


def read_markers(markers_filepath, counterstain_channel, markers_to_exclude, data):

    if not os.path.exists(markers_filepath):
        logger.info(
            f'Aborting; markers.csv file not found at "{markers_filepath}". Include '
            'markers.csv or ensure input file path ("inDir") is correct in cylinter_config.yml'
        )
        sys.exit()

    try:
        markers = pd.read_csv(
            markers_filepath, dtype={0: 'int16', 1: 'int16', 2: 'str'}, comment='#'
        )
    except Exception as e:
        logger.info(f'Aborting; markers.csv file could not be read ({e}).')
        sys.exit()

    if 'marker_name' not in markers.columns:
        logger.info('Aborting; markers.csv has no "marker_name" column.')
        sys.exit()

    if data is None:
        markers_to_include = [i for i in markers['marker_name'] if i not in markers_to_exclude]
    else:
        markers_to_include = [
            i for i in markers['marker_name'] if i not in markers_to_exclude if i in data.columns
        ]

    markers = markers[markers['marker_name'].isin(markers_to_include)]

    # get basename of DNA channels so they will not be read by Napari as immunomarker channels  
    dna_moniker = str(re.search(r'[^\W\d]+', counterstain_channel).group())  
    
    # abx channels
    abx_channels = [i for i in markers['marker_name'] if dna_moniker not in i]

    return markers, abx_channels


def marker_channel_number(self, markers, marker_name):

    try:
        channel_number = markers.index[markers['marker_name'] == marker_name].item()
    
    except ValueError:
        if marker_name == self.counterstainChannel:
            logger.info(
                'Aborting; "counterstainChannel" parameter used in '
                'cylinter_config.yml not found in markers.csv'
            )
            sys.exit()
        else:
            logger.info(
                f'Aborting; {marker_name} not found in markers.csv'
            )
            sys.exit()

    return channel_number


def reorganize_dfcolumns(data, markers, cluster_dim, self):

    first_cols = (
        ['CellID'] +
        [i for i in markers['marker_name'] if
         i in data.columns] +
        [f'{i}_bool' for i in markers['marker_name'] if
         f'{i}_bool' in data.columns] +
        [i for i in [self.xCoordinateCol, self.yCoordinateCol, 'Area', 'MajorAxisLength',
                     'MinorAxisLength', 'Eccentricity', 'Solidity', 'Extent',
                     'Orientation', 'Sample', 'Condition', 'Replicate'] if i in data.columns]
    )

    # (for BAF project)
    # first_cols = (
    #     ['CellID'] + [i for i in markers['marker_name'] if
    #                   i in data.columns] +
    #     ['X_centroid', 'Y_centroid', 'Area', 'CytArea', 'Solidity',
    #      'AreaSubstruct', 'MeanInsideSubstruct', 'Corenum', 'CoreCoord',
    #      'CoreFlag', 'Sample', 'Condition', 'Replicate']
    # )

    last_cols = [col for col in data.columns if col not in first_cols]

    data = data[first_cols + last_cols]

    return data


@functools.lru_cache(maxsize=16)
def _open_tiff_cached(tiff_path, mtime):
    """Open a TIFF once per file and parse its pixel-size metadata once.

    Modules request one channel at a time, so without this cache a 40-channel
    image is opened (and its IFDs/OME-XML re-parsed) 40 times per sample.
    """

    tiff = tifffile.TiffFile(tiff_path)

    # get pixel metadata
    scale = None
    units = None
    if tiff.ome_metadata is not None:
        try:
            ome = tifffile.xml2dict(tiff.ome_metadata)
            images = ome['OME']['Image']

            # OME can store Image as dict or list
            if isinstance(images, list):
                pixels = images[0]['Pixels']
            else:
                pixels = images['Pixels']

            scale = (
                float(pixels['PhysicalSizeY']),
                float(pixels['PhysicalSizeX'])
            )
            units = (
                pixels.get('PhysicalSizeYUnit', 'µm'),
                pixels.get('PhysicalSizeXUnit', 'µm')
            )
        except Exception:
            scale = None
            units = None

    return tiff, scale, units


def open_tiff(tiff_path):
    """Return (TiffFile, scale, units) for tiff_path, aborting cleanly on failure."""

    if not tiff_path:
        logger.info('Aborting; image file path is missing or empty.')
        sys.exit()
    try:
        with TIFF_LOCK:
            return _open_tiff_cached(
                str(tiff_path), os.path.getmtime(tiff_path))
    except Exception as e:
        logger.info(f'Aborting; unable to open TIFF file "{tiff_path}" ({e}).')
        sys.exit()


def image_shape(tiff_path):
    """Return (height, width) of the full-resolution image without reading pixels."""

    tiff, _, _ = open_tiff(tiff_path)
    page = tiff.pages[0]
    return int(page.imagelength), int(page.imagewidth)


def _flat_image_pyramid(tiff, tiff_path, channel):
    """Build a 4-level (4x per level) pyramid for a non-pyramidal image.

    The full-resolution level is kept out of RAM whenever the file allows it
    (memory-mapped if stored uncompressed/contiguous, otherwise read lazily
    chunk-by-chunk); only the small downsampled levels are materialized.
    """

    page = tiff.pages[channel]
    if not isinstance(page, tifffile.TiffPage):
        page = page.aspage()  # lightweight TiffFrame -> full TiffPage

    try:
        level0 = tifffile.memmap(tiff_path, page=channel, mode='r')
        if level0.ndim != 2:
            raise ValueError('not a single-plane page')
        level1 = np.ascontiguousarray(level0[::4, ::4])
        level0 = da.from_array(level0, chunks=(2048, 2048), name=False)
    except Exception:
        if page.is_tiled or len(page.dataoffsets) > 1:
            level0 = da.from_zarr(zarr.open(page.aszarr(), mode='r'))
            level1 = level0[::4, ::4].compute()
        else:
            # a single compressed strip cannot be read piecewise
            img = page.asarray()
            level1 = np.ascontiguousarray(img[::4, ::4])
            level0 = da.from_array(img, name=False)

    pyramid = [level0] + [
        da.from_array(z, name=False)
        for z in (level1, level1[::4, ::4], level1[::16, ::16])
    ]

    return pyramid


def single_channel_pyramid(tiff_path, channel):

    with TIFF_LOCK:
        return _single_channel_pyramid(tiff_path, channel)


def _single_channel_pyramid(tiff_path, channel):

    tiff, scale, units = open_tiff(tiff_path)

    software = tiff.pages[0].software or ''

    if 'Faas' not in software:
        levels = tiff.series[0].levels if len(tiff.series[0].levels) > 1 else None
    else:  # support legacy OME-TIFF format
        levels = tiff.series if len(tiff.series) > 1 else None

    if levels is not None:
        pyramid = [
            da.from_zarr(zarr.open(s[channel].aszarr(), mode='r')) for s in levels
        ]
    else:
        pyramid = _flat_image_pyramid(tiff, tiff_path, channel)

    min_val = pyramid[-1].min()
    max_val = pyramid[-1].max()
    max_val = max(max_val, min_val + 1)
    vmin, vmax = da.compute(min_val, max_val)

    return pyramid, vmin, vmax, scale, units


def read_segmentation(self, check, sample):
    """Read a sample's segmentation outlines as a pyramid.

    Returns (pyramid, min, max, scale, units) like single_channel_pyramid().
    If the sample has no segmentation outlines file, pyramid/min/max are None
    and the pixel scale/units are taken from the sample's image instead, so
    that callers can simply skip adding the outlines layer.
    """

    file_path = get_filepath(self, check, sample, 'SEG')
    if file_path:
        return single_channel_pyramid(file_path, channel=0)

    _, scale, units = open_tiff(get_filepath(self, check, sample, 'TIF'))
    return None, None, None, scale, units


def remove_layer(viewer, name):
    """Remove the named layer from the Napari viewer if it exists."""

    if name in viewer.layers:
        viewer.layers.remove(viewer.layers[name])


def prune_outliers(df, cutoffs, return_dropped=False, samples=None):
    """Trim per-sample percentile outliers and rescale channels to 0-1.

    cutoffs is an ordered list of (channel, lower_percentile,
    upper_percentile). For each channel in turn, and for each sample, cells
    whose signal lies below/above the sample's lower/upper percentile are
    dropped and the signal of the remaining cells is min-max rescaled to
    0-1. Channels are processed sequentially, so the percentiles of a channel
    are computed on the cells that survived the preceding channels. Cutoffs
    of (0, 100) drop nothing and only rescale. If samples is given, only
    those samples are processed; cells of other samples are left untouched.

    The input dataframe is not modified. Dropped cells are tracked with a
    boolean mask and removed once at the end, and each channel is handled as
    a single array; this gives the same result as dropping rows and updating
    the dataframe for every channel/sample combination, which copies the
    whole dataframe several times per combination.

    Returns the pruned dataframe and, if return_dropped is True, the index
    labels of the cells dropped by the lower and by the upper cutoffs.
    """

    from sklearn.preprocessing import MinMaxScaler

    df = df.copy(deep=False)

    # row positions of each sample, in natural sample order
    sample_codes, sample_names = pd.factorize(df['Sample'])
    sample_order = natsorted(range(len(sample_names)), key=lambda i: sample_names[i])
    if samples is not None:
        samples = set(samples)
        sample_order = [i for i in sample_order if sample_names[i] in samples]
    row_order = np.argsort(sample_codes, kind='stable')
    boundaries = np.searchsorted(sample_codes[row_order], np.arange(len(sample_names) + 1))
    sample_rows = [
        row_order[boundaries[i]:boundaries[i + 1]] for i in sample_order
    ]

    alive = np.ones(len(df), dtype=bool)
    low_dropped = []
    high_dropped = []

    for channel, lower, upper in cutoffs:

        values = df[channel].to_numpy(copy=True)
        if values.dtype.kind != 'f':
            values = values.astype('float64')

        for rows in sample_rows:

            rows = rows[alive[rows]]
            if rows.size == 0:
                continue

            sample_values = values[rows]
            low = sample_values < np.percentile(sample_values, lower)
            high = sample_values > np.percentile(sample_values, upper)
            drop = low | high

            alive[rows[drop]] = False
            if return_dropped:
                low_dropped.append(rows[low])
                high_dropped.append(rows[high])

            kept = rows[~drop]
            if kept.size:
                values[kept] = MinMaxScaler(
                    feature_range=(0, 1), copy=True
                ).fit_transform(values[kept].reshape(-1, 1)).ravel()

        df[channel] = values

    original_index = df.index

    if not alive.all():
        df = df[alive]

    if return_dropped:
        empty = np.array([], dtype=np.intp)
        return (
            df,
            original_index[np.concatenate(low_dropped or [empty])],
            original_index[np.concatenate(high_dropped or [empty])],
        )

    return df


def matplotlib_warnings(fig):
    """suppress pyplot warning:
    MatplotlibDeprecationWarning: Toggling axes navigation
    from the keyboard is deprecated since 3.3 and will be
    # removed two minor releases later."""
    
    fig.canvas.mpl_disconnect(
        fig.canvas.manager.key_press_handler_id)


def napari_warnings():
    """suppress warning:
    # vispy_camera.py:109: RuntimeWarning: divide by
    # zero encountered in true_divide
    # zoom = np.min(canvas_size / scale)"""
    
    np.seterr(divide='ignore')


# scatter point selection tool
class SelectFromCollection(object):
    """Select indices from a matplotlib collection using `LassoSelector`.

    Selected indices are saved in the `ind` attribute. This tool fades out the
    points that are not part of the selection (i.e., reduces their alpha
    values). If your collection has alpha < 1, this tool will permanently
    alter the alpha values.

    Note that this tool selects collection objects based on their *origins*
    (i.e., `offsets`).

    Parameters
    ----------
    ax : :class:`~matplotlib.axes.Axes`
        Axes to interact with.

    collection : :class:`matplotlib.collections.Collection` subclass
        Collection you want to select from.

    alpha_other : 0 <= float <= 1
        To highlight a selection, this tool sets all selected points to an
        alpha value of 1 and non-selected points to `alpha_other`.
    """

    def __init__(self, ax, collection, alpha_other=0.3):
        self.canvas = ax.figure.canvas
        self.collection = collection
        self.alpha_other = alpha_other

        self.xys = collection.get_offsets()
        self.Npts = len(self.xys)

        # Ensure that we have separate colors for each object
        self.fc = collection.get_facecolors()
        if len(self.fc) == 0:
            raise ValueError('Collection must have a facecolor')
        elif len(self.fc) == 1:
            self.fc = np.tile(self.fc, (self.Npts, 1))

        self.lasso = LassoSelector(ax, onselect=self.onselect)
        self.ind = []

    def onselect(self, verts):
        path = Path(verts)
        self.ind = np.nonzero(path.contains_points(self.xys))[0]
        self.fc[:, -1] = self.alpha_other
        self.fc[self.ind, -1] = 1
        self.collection.set_facecolors(self.fc)
        self.canvas.draw_idle()

    def disconnect(self):
        self.lasso.disconnect_events()
        self.fc[:, -1] = 1
        self.collection.set_facecolors(self.fc)
        self.canvas.draw_idle()


def read_dataframe(modules_list, start_module, outDir):

    # target_module_idx = modules_list.index(start_module) - 1
    # target_module_name = modules_list[target_module_idx]

    fileList = glob.glob(os.path.join(outDir, 'dataframe_archive/*.parquet'))
    parquet_name = fileList[0].split('/')[-1]
    logger.info(f'Reading: {parquet_name}')

    for filePath in fileList:
        df = pd.read_parquet(filePath)

    return df


def save_dataframe(df, outDir, moduleName):

    fileList = glob.glob(os.path.join(outDir, 'dataframe_archive/*.parquet'))

    for filePath in fileList:
        os.remove(filePath)

    df.to_parquet(
        os.path.join(outDir, f'dataframe_archive/{moduleName}.parquet'), index=True
    )


def categorical_cmap(numUniqueSamples, numCatagories, cmap='tab10', continuous=False):

    numSubcatagories = math.ceil(numUniqueSamples / numCatagories)

    if numCatagories > plt.get_cmap(cmap).N:
        raise ValueError('Too many categories for colormap.')
    if continuous:
        ccolors = plt.get_cmap(cmap)(np.linspace(0, 1, numCatagories))
    else:
        ccolors = plt.get_cmap(cmap)(np.arange(numCatagories, dtype=int))
        # rearrange hue order to taste
        cd = {
            'B': 0, 'O': 1, 'G': 2, 'R': 3, 'Pu': 4,
            'Br': 5, 'Pi': 6, 'Gr': 7, 'Y': 8, 'Cy': 9,
        }
        myorder = [
            cd['B'], cd['O'], cd['G'], cd['Pu'], cd['Y'],
            cd['R'], cd['Cy'], cd['Br'], cd['Gr'], cd['Pi']
        ]
        ccolors = [ccolors[i] for i in myorder]

        # use Okabe and Ito color-safe palette for first 6 colors
        # ccolors[0] = np.array([0.91, 0.29, 0.235]) #E84A3C
        # ccolors[1] = np.array([0.18, 0.16, 0.15]) #2E2926
        ccolors[0] = np.array([0.0, 0.447, 0.698, 1.0])  # blue
        ccolors[1] = np.array([0.902, 0.624, 0.0, 1.0])  # orange
        ccolors[2] = np.array([0.0, 0.620, 0.451, 1.0])  # bluish green
        ccolors[3] = np.array([0.8, 0.475, 0.655, 1.0])  # reddish purple
        ccolors[4] = np.array([0.941, 0.894, 0.259, 1.0])  # yellow
        ccolors[5] = np.array([0.835, 0.369, 0.0, 1.0])  # vermillion

    cols = np.zeros((numCatagories * numSubcatagories, 3))
    for i, c in enumerate(ccolors):
        chsv = colors.rgb_to_hsv(c[:3])
        arhsv = np.tile(chsv, numSubcatagories).reshape(numSubcatagories, 3)
        arhsv[:, 1] = np.linspace(chsv[1], 0.25, numSubcatagories)
        arhsv[:, 2] = np.linspace(chsv[2], 1, numSubcatagories)
        rgb = colors.hsv_to_rgb(arhsv)
        cols[i * numSubcatagories:(i + 1) * numSubcatagories, :] = rgb
    cmap = colors.ListedColormap(cols)

    # trim colors if necessary
    if len(cmap.colors) > numUniqueSamples:
        trim = len(cmap.colors) - numUniqueSamples
        cmap_colors = cmap.colors[:-trim]
        cmap = colors.ListedColormap(cmap_colors, name='from_list', N=None)

    return cmap


def cluster_expression(df, markers, cluster, num_proteins, clus_dim):

    if cluster != -1:

        df = df[df[f'cluster_{clus_dim}d'] != -1]

        cluster_means = (
            df[markers + [f'cluster_{clus_dim}d']]
            .groupby(f'cluster_{clus_dim}d').mean()
        )

        if cluster_means.shape[0] > 1:
            
            # Compute per channel z-scores across clusters
            cluster_means = (
                (cluster_means - cluster_means.mean()) / cluster_means.std()
            )
            # assign NaNs (channels with no variation in signal) to 0
            cluster_means[cluster_means.isna()] = 0

            # Zero-center colorbar
            norm = TwoSlopeNorm(
                vcenter=0, vmin=cluster_means.min().min(), vmax=cluster_means.max().max()
            )

            g = sns.clustermap(
                cluster_means, cmap='coolwarm', standard_scale=None, square=False,
                yticklabels=1, linewidth=0.0, cbar=True, norm=norm 
            )
            
            # isolate markers with highest expression values across clusters
            hi_markers = (
                g.data2d
                .loc[cluster]
                .sort_values(ascending=False)[:num_proteins]
                .index.tolist()
            )

        else:
            # isolate markers with highest expression values across clusters
            hi_markers = (
                cluster_means
                .loc[cluster]
                .sort_values(ascending=False)[:num_proteins]
                .index.tolist()
            )

        return hi_markers

    else:
        hi_markers = 'unclustered cells'

        return hi_markers


def gate_expression(pop, gate_dir):

    if os.path.exists(os.path.join(gate_dir, 'signatures.yml')):
        signatures = yaml.safe_load(open(f'{gate_dir}/signatures.yml'))
        hi_markers = [str(i) for i in signatures[pop] if '~' not in i]
        return hi_markers
    else:
        logger.info('Aborting; Cell classification dictionary does not exit in gating output.')
        sys.exit()


def fdrcorrection(pvals, alpha=0.05, method='indep', is_sorted=False):

    # from statsmodels.stats.multitest

    '''
    pvalue correction for false discovery rate.

    This covers Benjamini/Hochberg for independent or positively correlated and
    Benjamini/Yekutieli for general or negatively correlated tests.

    Parameters
    ----------
    pvals : array_like, 1d
        Set of p-values of the individual tests.
    alpha : float, optional
        Family-wise error rate. Defaults to ``0.05``.
    method : {'i', 'indep', 'p', 'poscorr', 'n', 'negcorr'}, optional
        Which method to use for FDR correction.
        ``{'i', 'indep', 'p', 'poscorr'}`` all refer to ``fdr_bh``
        (Benjamini/Hochberg for independent or positively
        correlated tests). ``{'n', 'negcorr'}`` both refer to ``fdr_by``
        (Benjamini/Yekutieli for general or negatively correlated tests).
        Defaults to ``'indep'``.
    is_sorted : bool, optional
        If False (default), the p_values will be sorted, but the corrected
        pvalues are in the original order. If True, then it assumed that the
        pvalues are already sorted in ascending order.

    Returns
    -------
    rejected : ndarray, bool
        True if a hypothesis is rejected, False if not
    pvalue-corrected : ndarray
        pvalues adjusted for multiple hypothesis testing to limit FDR

    Notes
    -----
    If there is prior information on the fraction of true hypothesis,
    then alpha should be set to ``alpha * m/m_0`` where m is the number of
    tests, given by the p-values, and m_0 is an estimate of the true
    hypothesis. (see Benjamini, Krieger and Yekuteli)

    The two-step method of Benjamini, Krieger and Yekutiel that estimates the
    number of false hypotheses will be available (soon).

    Both methods exposed via this function
    (Benjamini/Hochberg, Benjamini/Yekutieli) are also available in the
    function ``multipletests``, as ``method="fdr_bh"`` and
    ``method="fdr_by"``, respectively.

    See also
    --------
    multipletests

    '''

    def _ecdf(x):

        '''no frills empirical cdf used in fdrcorrection
        '''
        nobs = len(x)
        return np.arange(1, nobs + 1) / float(nobs)

    pvals = np.asarray(pvals)
    assert pvals.ndim == 1, "pvals must be 1-dimensional, of shape (n,)"

    if not is_sorted:
        pvals_sortind = np.argsort(pvals)
        pvals_sorted = np.take(pvals, pvals_sortind)
    else:
        pvals_sorted = pvals  # alias

    if method in ['i', 'indep', 'p', 'poscorr']:
        ecdffactor = _ecdf(pvals_sorted)
    elif method in ['n', 'negcorr']:
        cm = np.sum(1. / np.arange(1, len(pvals_sorted) + 1))  # corrected this
        ecdffactor = _ecdf(pvals_sorted) / cm
    # elif method in ['n', 'negcorr']:
    #     cm = np.sum(np.arange(len(pvals)))
    #     ecdffactor = ecdf(pvals_sorted)/cm
    else:
        raise ValueError('only indep and negcorr implemented')
    reject = pvals_sorted <= ecdffactor * alpha
    if reject.any():
        rejectmax = max(np.nonzero(reject)[0])
        reject[:rejectmax] = True

    pvals_corrected_raw = pvals_sorted / ecdffactor
    pvals_corrected = np.minimum.accumulate(pvals_corrected_raw[::-1])[::-1]
    del pvals_corrected_raw
    pvals_corrected[pvals_corrected > 1] = 1
    if not is_sorted:
        pvals_corrected_ = np.empty_like(pvals_corrected)
        pvals_corrected_[pvals_sortind] = pvals_corrected
        del pvals_corrected
        reject_ = np.empty_like(reject)
        reject_[pvals_sortind] = reject
        return reject_, pvals_corrected_
    else:
        return reject, pvals_corrected


def triangulate_ellipse(corners, num_segments=100):

    # from Napari's GitHub page: napari/napari/layers/shapes/_shapes_utils.py

    """Determines the triangulation of a path. The resulting `offsets` can
    multiplied by a `width` scalar and be added to the resulting `centers`
    to generate the vertices of the triangles for the triangulation, i.e.
    `vertices = centers + width*offsets`. Using the `centers` and `offsets`
    representation thus allows for the computed triangulation to be
    independent of the line width.
    Parameters
    ----------
    corners : np.ndarray
        4xD array of four bounding corners of the ellipse. The ellipse will
        still be computed properly even if the rectangle determined by the
        corners is not axis aligned
    num_segments : int
        Integer determining the number of segments to use when triangulating
        the ellipse
    Returns
    -------
    vertices : np.ndarray
        Mx2 array coordinates of vertices for triangulating an ellipse.
        Includes the center vertex of the ellipse, followed by `num_segments`
        vertices around the boundary of the ellipse
    triangles : np.ndarray
        Px2 array of the indices of the vertices for the triangles of the
        triangulation. Has length given by `num_segments`
    """
    if not corners.shape[0] == 4:
        raise ValueError(
            trans._(
                "Data shape does not match expected `[4, D]` shape"
                "specifying corners for the ellipse",
                deferred=True,
            )
        )

    center = corners.mean(axis=0)
    adjusted = corners - center

    vec = adjusted[1] - adjusted[0]
    len_vec = np.linalg.norm(vec)
    if len_vec > 0:
        # rotate to be axis aligned
        norm_vec = vec / len_vec
        if corners.shape[1] == 2:
            transform = np.array(
                [[norm_vec[0], -norm_vec[1]], [norm_vec[1], norm_vec[0]]]
            )
        else:
            transform = np.array(
                [
                    [0, 0],
                    [norm_vec[0], -norm_vec[1]],
                    [norm_vec[1], norm_vec[0]],
                ]
            )
        adjusted = np.matmul(adjusted, transform)
    else:
        transform = np.eye(corners.shape[1])

    radii = abs(adjusted[0])
    vertices = np.zeros((num_segments + 1, 2), dtype=np.float32)
    theta = np.linspace(0, np.deg2rad(360), num_segments)
    vertices[1:, 0] = radii[0] * np.cos(theta)
    vertices[1:, 1] = radii[1] * np.sin(theta)

    if len_vec > 0:
        # rotate back
        vertices = np.matmul(vertices, transform.T)

    # Shift back to center
    vertices = vertices + center

    triangles = np.array([[0, i + 1, i + 2] for i in range(num_segments)])
    triangles[-1, 2] = 1

    return vertices, triangles


def sort_qc_report(qc_report, module, order=None):
    
    # sort top-level (module) keys
    module_order = [
        'selectROIs', 'intensityFilter', 'areaFilter', 'cycleCorrelation',
        'pruneOutliers', 'metaQC', 'setContrast', 'gating', 'clustering'
    ]
    qc_report = {
        outer_key: qc_report[outer_key] for outer_key in module_order if outer_key in qc_report
    }

    # sort ROI-type keys 
    roi_order = [
        'Manual ROI Selections (pos.)', 'Manual ROI Selections (neg.)',
        'Automated ROI Selections (neg.)'
    ]

    if 'selectROIs' in qc_report:
        sorted_subkeys = sorted(
            [i for i in qc_report['selectROIs'].keys()], key=lambda x: roi_order.index(x)
        )
        qc_report['selectROIs'] = {
            subkey: qc_report['selectROIs'][subkey] for subkey in sorted_subkeys
        }

    # preserve channel order defined in markers.csv
    if module in ['pruneOutliers', 'setContrast'] and order is not None:
        qc_report[module] = dict(
            sorted(qc_report[module].items(), key=lambda x: order.index(x[0]))
        )

    # preserve original order of gate_dict keys
    if module in ['gating'] and order is not None:
        qc_report[module] = dict(
            sorted(qc_report[module].items(), key=lambda x: order.index(x[0]))
        )

    # natually sort sample keys
    if module in ['intensityFilter', 'areaFilter', 'cycleCorrelation'] and order is None:
        qc_report[module] = dict(
            natsorted(qc_report[module].items(), key=lambda x: x[0])
        )

    return qc_report


def compute_gmm(data, x_min, x_max, ax):
    
    # select number components based on Bayesian Information Criterion (BIC)
    
    best_bic = np.inf  # initializing with a high value for minimization
    best_n_components = -1

    for n_components in range(1, 3 + 1):

        gmm = GaussianMixture(
            n_components=n_components, init_params='kmeans', random_state=0
        )
        
        with warnings.catch_warnings():  # block kmeans warnings during GMM fit
            warnings.filterwarnings(
                "ignore",
                category=RuntimeWarning,
                module="sklearn.cluster._kmeans"
            )
            warnings.filterwarnings(
                "ignore",
                category=RuntimeWarning,
                module="sklearn.mixture._gaussian_mixture"
            )
            gmm.fit(data)

        bic = gmm.bic(data)  # calculate BIC

        if bic < best_bic:
            best_bic = bic
            best_n_components = n_components

    # fit a Gaussian mixture model to histogram data using best_n_components
    gmm = GaussianMixture(
        n_components=best_n_components, init_params='kmeans', random_state=0
    )

    with warnings.catch_warnings():  # block kmeans warnings during GMM fit
        warnings.filterwarnings(
            "ignore",
            category=RuntimeWarning,
            module="sklearn.cluster._kmeans"
        )
        warnings.filterwarnings(
            "ignore",
            category=RuntimeWarning,
            module="sklearn.mixture._gaussian_mixture"
        )
        gmm.fit(data)

    # generate points (along the DNA intensity histogram X range) for plotting the GMM 
    x = np.linspace(x_min, x_max, 100)
    log_prob = gmm.score_samples(x.reshape(-1, 1))
    pdf = np.exp(log_prob)

    # plot overall GMM fit
    # ax.plot(x, pdf, c='k', lw=3, alpha=0.75, label='GMM fit')

    # plot individual GMM components
    peak_maxs = []
    for i in range(gmm.n_components):
        pdf = (
            (gmm.weights_[i] * 
             norm.pdf(x, gmm.means_[i, 0], np.sqrt(gmm.covariances_[i, 0, 0])))
        )
        ax.plot(x, pdf, '--', lw=3, alpha=0.75, label=f'GMM {i+1}')
        peak_maxs.append(pdf.max())
    
    ax.set_ylim(0, None)  # ensuring GMM y-axis starts at 0
    
    leg = ax.legend(prop={'size': 7})
    for legobj in leg.legend_handles:
        legobj.set_linewidth(5.0)

    ax.grid(False)

    # find the GMM component with the tallest peak
    comp_index = np.argmax(peak_maxs)

    # find index of GMM component with mean closest to the mean of the overall histogram 
    # comp_index = np.argmin(np.abs(gmm.means_ - np.mean(data)))
    
    comp_mean = gmm.means_[comp_index, 0]
    comp_std = np.sqrt(gmm.covariances_[comp_index, 0, 0])
    comp_lower_percentile = norm.ppf(0.005, comp_mean, comp_std)
    comp_upper_percentile = norm.ppf(0.995, comp_mean, comp_std)

    return comp_lower_percentile, comp_upper_percentile


def artifact_detector_v3(pyramid, downscale=2, erosion_kernel_size=5, lower_quantile_cutoff=0.2, max_contrast=20, h=None, debug=False):

    if debug:
        fig, axes = plt.subplots(1, 6, figsize=(24, 4))
    
    kernel = disk(erosion_kernel_size)
    kernel_large = disk(erosion_kernel_size * 4)
    im = rescale_intensity(pyramid[downscale].compute(), out_range=np.uint8)
    im_eroded = rank_min(im, kernel)
    lower_quantile = np.quantile(im_eroded.ravel(), lower_quantile_cutoff)
    im_eroded[im_eroded < lower_quantile] = lower_quantile
    im_transformed = rank_max(mean(im_eroded, kernel), kernel)
    local_contrast = gradient(im_transformed, kernel_large)

    # if h is None:
    #     avg_ccmp_areas = []
    #     for i in range(max_contrast):
    #         num = np.sum(local_contrast > i)
    #         denom = np.max(label(local_contrast > i))
    #         if denom==0:
    #             break
    #         else: 
    #             avg_ccmp_areas.append(num/denom)
    #     h = np.argmin(avg_ccmp_areas)

    if h is None:
        try:
            lower_quantile = np.quantile(local_contrast.ravel(), 0.5)
            local_contrast_ = local_contrast[(local_contrast > lower_quantile)]
            h = skimage.filters.threshold_minimum(local_contrast_)
        except RuntimeError:
            h = 255
    
    local_maxima_ = (
        h_maxima(im_transformed, h=h, footprint=kernel_large) if h > 0 
        else local_maxima(im_transformed)
    )
    local_maxima_labeled = label(local_maxima_)
    artifact_mask = np.zeros_like(im, dtype=np.int16)
    max_contrast = np.max(im_transformed) - np.min(im_transformed)
    
    num_local_maxima = np.max(local_maxima_labeled)
    seeds = np.empty((num_local_maxima, 2), dtype=int)
    optimal_tols = np.empty((num_local_maxima,), dtype=int)
    
    for seg_id in range(1, num_local_maxima + 1):
        seed = np.argwhere(local_maxima_labeled == seg_id)[0]
        num_filled_pixels = [np.sum(flood(im_transformed, seed_point=tuple(seed), 
                                          tolerance=tol)) for tol in range(max_contrast + 5)]
        delta_num = np.diff(num_filled_pixels)
        try: 
            optimal_tol = argrelextrema(delta_num, np.greater)[0][-2] 
            if optimal_tol >= 20:
                optimal_tol -= 2  # heuristic factor
        except:
            optimal_tol = max(0, np.argmax(delta_num > np.mean(delta_num)) - 1) 
            # -1 is a conservative heuristic factor here
        
        seeds[seg_id - 1, :] = seed
        optimal_tols[seg_id - 1] = optimal_tol
        artifact_mask += flood(im_transformed, seed_point=tuple(seed), tolerance=optimal_tol)        

    if debug:
        axes[0].imshow(im, cmap='gray')
        axes[1].imshow(im_eroded, cmap='gray')
        axes[2].imshow(im_transformed, cmap='gray')
        axes[3].imshow(local_contrast, cmap='gray')
        axes[4].imshow(local_maxima_labeled, cmap='gray')
        axes[5].imshow(artifact_mask, cmap='gray')
    
    return artifact_mask, im_transformed, seeds, optimal_tols, h


def upscale(raw_im, target_im):
    
    return skimage.transform.resize(
        raw_im, target_im.shape, order=0, preserve_range=True, anti_aliasing=False
    )


def _nearest_source_index(n_out, n_in):
    """Source index of each of n_out nearest-neighbor-upscaled pixels.

    Mirrors the pixel mapping of upscale() (skimage.transform.resize with
    order=0) so low-resolution masks can be queried without upscaling them.
    """

    # (i + 0.5) * (n_in / n_out) - 0.5, rounded half up
    idx = np.floor((np.arange(n_out) + 0.5) * (n_in / n_out)).astype(np.intp)
    return np.clip(idx, 0, n_in - 1)


def upscale_mask(mask, shape):
    """Nearest-neighbor upscale of a 2D mask to shape, keeping the mask dtype.

    Equivalent to upscale() but without the intermediate float64 image
    (8 bytes/pixel), which is prohibitive for whole-slide images.
    """

    mask = np.asarray(mask)
    rows = _nearest_source_index(shape[0], mask.shape[0])
    cols = _nearest_source_index(shape[1], mask.shape[1])
    return mask[rows][:, cols]


def sample_mask(mask, shape, ys, xs):
    """Values of mask (upscaled to shape) at pixel coordinates (ys, xs).

    Equivalent to upscale_mask(mask, shape)[ys, xs] but never materializes
    the full-resolution mask.
    """

    mask = np.asarray(mask)
    ys = np.asarray(ys)
    xs = np.asarray(xs)
    if ys.size and (ys.min() < -shape[0] or ys.max() >= shape[0] or
                    xs.min() < -shape[1] or xs.max() >= shape[1]):
        raise IndexError('cell centroid lies outside of the image bounds')
    rows = _nearest_source_index(shape[0], mask.shape[0])[ys]
    cols = _nearest_source_index(shape[1], mask.shape[1])[xs]
    return mask[rows, cols]


def _shape_polygon(shape_type, verts):
    """Polygon vertices, as (x, y) tuples, used to rasterize a napari shape."""

    # snap any floating point verts to array
    selection_verts = np.round(verts).astype(int)

    if shape_type == 'ellipse':
        vertices, triangles = triangulate_ellipse(selection_verts)

        # flip 2-tuple coordinates returned by triangulate_ellipse()
        return [tuple(reversed(tuple(i))) for i in vertices]

    return list(tuple(zip(selection_verts[:, 1], selection_verts[:, 0])))


def shapes_to_mask(layer_data, shape):
    """Boolean image of the given shape that is True inside napari shapes.

    layer_data is a list of (shape_type, vertices) pairs. This allocates a
    full-resolution image; use shapes_contain() to test cell centroids.
    """

    ih, iw = shape
    img = Image.new('L', (iw, ih))
    for shape_type, verts in layer_data:
        ImageDraw.Draw(img).polygon(
            _shape_polygon(shape_type, verts), outline=1, fill=1)

    return np.array(img, dtype=bool)


def shapes_contain(layer_data, shape, ys, xs, max_pixels=2**26):
    """Whether pixel coordinates (ys, xs) fall inside napari shapes.

    Equivalent to shapes_to_mask(layer_data, shape)[ys, xs], but the shapes
    are rasterized in horizontal strips of at most max_pixels pixels that
    span only the columns and rows the shapes can touch, so memory use does
    not grow with the image size. Strips are shifted in y only, by whole
    pixels, which leaves the rasterization unchanged.
    """

    ih, iw = shape
    ys = np.asarray(ys)
    xs = np.asarray(xs)
    inside = np.zeros(ys.shape, dtype=bool)
    if ys.size and (ys.min() < -ih or ys.max() >= ih or
                    xs.min() < -iw or xs.max() >= iw):
        raise IndexError('cell centroid lies outside of the image bounds')
    ys = np.where(ys < 0, ys + ih, ys)
    xs = np.where(xs < 0, xs + iw, xs)

    polygons = [
        np.asarray(_shape_polygon(shape_type, verts), dtype=float)
        for shape_type, verts in layer_data
    ]
    polygons = [i for i in polygons if len(i)]
    if not polygons or not ys.size:
        return inside

    # rows and columns the shapes can touch (with a margin), within the image
    every = np.concatenate(polygons)
    width = int(min(iw, np.ceil(every[:, 0].max()) + 2))
    top = int(max(0, np.floor(every[:, 1].min()) - 2))
    bottom = int(min(ih, np.ceil(every[:, 1].max()) + 2))
    if width <= 0 or bottom <= top:
        return inside

    candidates = np.flatnonzero((xs < width) & (ys >= top) & (ys < bottom))
    if not candidates.size:
        return inside
    cys = ys[candidates]
    cxs = xs[candidates]

    strip_height = max(1, max_pixels // width)
    for start in range(top, bottom, strip_height):
        stop = min(start + strip_height, bottom)
        rows = (cys >= start) & (cys < stop)
        if not rows.any():
            continue
        img = Image.new('L', (width, stop - start))
        draw = ImageDraw.Draw(img)
        for shape_type, verts in layer_data:
            vertices = _shape_polygon(shape_type, verts)
            if not len(vertices):
                continue
            # coordinates are truncated to integers when drawn, so truncate
            # before shifting to keep the result identical
            draw.polygon(
                [(int(x), int(y) - start) for x, y in vertices],
                outline=1, fill=1)
        strip = np.asarray(img)
        inside[candidates[rows]] = strip[cys[rows] - start, cxs[rows]] != 0
        del strip, img, draw

    return inside


@dataclass
class ArtifactInfo():
    params: Dict
    mask: np.ndarray
    transformed: np.ndarray
    seeds: np.ndarray
    tols: np.ndarray
    features: pd.DataFrame = None
    artifact_layer: napari.layers.Image = None
    seed_layer: napari.layers.Points = None
        
    def update_mask(self, new_mask):
        
        # the layer displays the low-resolution mask directly (stretched over
        # the image by the layer scale), so no full-resolution copy is made
        self.mask = new_mask
        self.artifact_layer.data = self.mask
        self.artifact_layer.refresh()

    def _layer_geometry(self, viewer, loaded_ims, abx_channel):
        """Scale/translate/units that overlay a low-res mask on its image."""

        full_shape = np.array(loaded_ims[abx_channel][0].shape[-2:], dtype=float)
        factor = full_shape / np.array(self.mask.shape[-2:], dtype=float)

        base_scale = np.ones(2)
        units = None
        try:
            image_layer = viewer.layers[abx_channel]
            base_scale = np.asarray(image_layer.scale, dtype=float)[-2:]
            units = getattr(image_layer, 'units', None)
        except Exception:
            pass

        geometry = {
            'image_scale': base_scale,
            'mask_scale': base_scale * factor,
            # align the centers of the mask pixels with the image
            # pixels that they cover
            'mask_translate': base_scale * (factor - 1) / 2,
        }
        kwargs = {} if units is None else {'units': units}

        return geometry, kwargs

    def bind_listener_seeds(self, viewer, global_state, tolerance_spinbox):
        
        seed_layer = self.seed_layer
        if seed_layer is None:
            return
        
        def point_clicked_callback(event):
            
            current_layer = viewer.layers.selection.active
            global_state.current_layer = current_layer
            features = seed_layer.current_properties
            global_state.current_point = self.seeds[features['id'][0]]
            global_state.current_tol = features['tol'][0]
            tolerance_spinbox.value = features['tol'][0]
        
        def point_changed_callback(event):
            
            current_layer = viewer.layers.selection.active
            abx_channel = current_layer.metadata['abx_channel']
            pt_id = current_layer.current_properties['id'][0]
            artifact_info = self
            im_transformed = artifact_info.transformed
            global_state.current_layer = current_layer
            df = artifact_info.seed_layer.features.copy() 
            # preemptive...but might be wasteful if df is large
            
            if event.action == 'add':
                df = seed_layer.features
                pt_id = uuid4()
                df.loc[df.index[-1], 'id'] = pt_id
                df.loc[df.index[-1], 'tol'] = 0
                seed = (
                    (current_layer.data[-1] / 
                     (2**current_layer.metadata['downscale'])).astype(int)
                )
                artifact_info.seeds[pt_id] = seed
                new_fill = flood(im_transformed, seed_point=tuple(seed), tolerance=0)
                artifact_info.update_mask(artifact_info.mask + new_fill)
            elif event.action == 'remove':
                optimal_tol = global_state.current_tol
                old_fill = flood(
                    im_transformed, seed_point=tuple(global_state.current_point),
                    tolerance=optimal_tol
                ) 
                artifact_info.update_mask(artifact_info.mask - old_fill)
        
        seed_layer.events.current_properties.connect(point_clicked_callback)
        seed_layer.events.data.connect(point_changed_callback)
    
    def render_seeds(self, viewer, loaded_ims, layer_name, abx_channel):

        if len(self.seeds) > 0:
            seeds = np.vstack(list(self.seeds.values()))
            ids = list(self.seeds.keys())
        else:
            seeds = ids = []
        geometry, kwargs = self._layer_geometry(viewer, loaded_ims, abx_channel)
        self.seed_layer = viewer.add_points(
            seeds * (2**self.params['downscale']), name=layer_name[abx_channel + '_seeds'],
            face_color=[1, 0, 0, 1], border_color=[0, 0, 0, 0],
            size=int(max(*self.mask.shape) * (2**self.params['downscale']) / 100),
            features={'id': ids, 'tol': self.tols}, visible=False,
            scale=geometry['image_scale'], **kwargs)
        self.features = self.seed_layer.features
        self.seed_layer.metadata['abx_channel'] = abx_channel
        self.seed_layer.metadata['downscale'] = self.params['downscale']

    def render_mask(self, viewer, loaded_ims, layer_name, abx_channel):
        
        # Show the low-resolution mask stretched over the image rather than
        # upscaling it to full resolution, which costs gigabytes of RAM per
        # channel for whole-slide images.
        geometry, kwargs = self._layer_geometry(viewer, loaded_ims, abx_channel)
        self.artifact_layer = viewer.add_image(
            self.mask > 0, name=layer_name[abx_channel + '_mask'],
            opacity=0.5, visible=False, blending='additive',
            interpolation2d='nearest',
            scale=geometry['mask_scale'], translate=geometry['mask_translate'],
            **kwargs
        )
        self.artifact_layer.metadata['abx_channel'] = abx_channel

    def render(self, viewer, loaded_ims, layer_name, abx_channel):
        
        self.render_seeds(viewer, loaded_ims, layer_name, abx_channel)
        self.render_mask(viewer, loaded_ims, layer_name, abx_channel)
