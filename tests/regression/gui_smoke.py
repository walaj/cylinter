"""Smoke test of GUI-facing changes with a real (hidden) napari viewer.

usage: gui_smoke.py <input dir made by make_data.py ... 2048 pyr>
Needs a real display (do not set QT_QPA_PLATFORM=offscreen).
"""
import sys, types, numpy as np
import napari
from cylinter import utils
S = sys.argv[1]
qc = types.SimpleNamespace(inDir=S, sampleNames={'s1': 's1', 's2': 's2', 's3': 's3'})
check, _ = utils.input_check(qc)
viewer = napari.Viewer(show=False)
seg, lo, hi, scale, units = utils.read_segmentation(qc, check, 's1')
print('scale/units', scale, units)
viewer.add_image(seg, name='segmentation', scale=scale, units=units, contrast_limits=(lo, hi))
img, lo, hi, _, _ = utils.single_channel_pyramid(utils.get_filepath(qc, check, 's1', 'TIF'), 1)
layer = viewer.add_image(img, name='CD3', scale=scale, units=units, contrast_limits=(lo, hi))
mask = np.zeros((512, 512), dtype=np.int16); mask[100:150, 200:260] = 1
info = utils.ArtifactInfo(params={'downscale': 2}, mask=mask, transformed=mask.astype(np.uint8),
                          seeds={0: np.array([120, 230])}, tols=[3])
names = {'CD3_seeds': 'CD3 Artifact Seeds', 'CD3_mask': 'CD3 Artifact Mask'}
info.render(viewer, {'CD3': img}, names, 'CD3')
m = info.artifact_layer
print('mask layer data shape', m.data.shape, 'scale', tuple(m.scale), 'translate', tuple(m.translate))
# world-space extent of the mask layer must coincide with that of the image layer
print('image extent', np.round(layer.extent.world, 3).tolist()); print('mask  extent', np.round(m.extent.world, 3).tolist())
edges = lambda l: l.extent.world + np.array([[-0.5], [0.5]]) * np.asarray(l.scale)
print('image edges', edges(layer).tolist(), 'mask edges', edges(m).tolist())
assert np.allclose(edges(layer), edges(m)), 'mask layer misaligned'
# a point at full-res pixel (480, 920) is inside the mask region [400:600, 800:1040]
m.visible = True
print('value in/out:', m.get_value(np.array([480, 920]) * np.array(scale), world=True), m.get_value(np.array([10, 10]) * np.array(scale), world=True))
w = np.array([480, 920]) * np.array(scale)
assert m.get_value(w, world=True) and not m.get_value(np.array([10, 10]) * np.array(scale), world=True)
info.update_mask(mask + 1); assert m.data.shape == (512, 512)
print('seed layer coords (world):', (info.seed_layer.data * np.array(info.seed_layer.scale)).tolist())
pts = viewer.add_points(np.array([[5, 5]]), name='Intensity')
utils.remove_layer(viewer, 'Intensity'); utils.remove_layer(viewer, 'Intensity')
assert 'Intensity' not in viewer.layers
print('layers:', [l.name for l in viewer.layers]); viewer.close(); print('GUI SMOKE OK')
