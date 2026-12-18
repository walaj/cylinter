"""Run ONE cylinter module headlessly from a given source tree.
usage: run.py <src_root> <config.yml> <module>
napari.run() is patched to return immediately so only non-interactive code runs.
"""
import sys, os, time, resource
src, cfg, module = sys.argv[1:4]
sys.path.insert(0, src)
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import matplotlib
matplotlib.use('Agg')
import napari
from qtpy import QtWidgets, QtCore, QtGui  # promotes PyQt6 enums like a real napari session
napari.run = lambda *a, **k: None
from unittest.mock import MagicMock
napari.Viewer = MagicMock
import cylinter
assert os.path.realpath(cylinter.__file__).startswith(os.path.realpath(src)), cylinter.__file__
from cylinter import components, pipeline
from cylinter.config import Config
import logging
logging.basicConfig(level=logging.INFO, format='%(relativeCreated)d %(levelname)s: %(message)s' if os.environ.get('PROFILE') else '%(levelname)s: %(message)s')
if os.environ.get('PROFILE'):
    import threading, psutil
    def _sample():
        pr = psutil.Process(); t0 = time.time()
        while True:
            print(f'## t={1000*(time.time()-t0):.0f} rss={pr.memory_info().rss/1e6:.0f}MB', flush=True); time.sleep(0.25)
    threading.Thread(target=_sample, daemon=True).start()
i = components.pipeline_module_names.index(module)
del components.pipeline_modules[i + 1:]
config = Config.from_path(cfg)
config.outDir.mkdir(parents=True, exist_ok=True)
t = time.time()
pipeline.run_pipeline(config, module)
print(f'@@ {module} time={time.time()-t:.1f}s peakRSS={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.0f}MB')
