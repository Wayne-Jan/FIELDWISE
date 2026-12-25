"""Pre-season Sentinel-2 L2A for the TESSERA reference window. Run through python -m fieldwise.collect; see docs/DATA_COLLECTION.md."""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import ee
from .settings import config, project
import numpy as np
import pandas as pd

FD, BI, OUT = map(Path, sys.argv[1:4])
OUT.mkdir(parents=True, exist_ok=True)
ee.Initialize(project=project())
G = json.loads((FD / 'FIELDS.json').read_text())['grid']
GRID = {'dimensions': {'width': G['w'], 'height': G['h']},
        'affineTransform': {'scaleX': 10, 'shearX': 0, 'translateX': G['x0'], 'shearY': 0, 'scaleY': -10, 'translateY': G['y1']},
        'crsCode': G['crs']}
roi = ee.Geometry.Rectangle(G['box'])
with np.load(BI / 'corn_grid.npz') as z:
    ROW, COL = z['row'].astype(np.int64), z['col'].astype(np.int64)
L2A = ['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B9', 'B11', 'B12', 'SCL']
PRODUCT = 's2_l2a_pre'
COLLECTION = 'COPERNICUS/S2_SR_HARMONIZED'


def call(fn, what):
    for attempt in range(6):
        try:
            return fn()
        except ee.EEException as e:
            if attempt == 5:
                raise RuntimeError(f'{what}: {str(e)[:200]}')
            time.sleep(10 * (attempt + 1))


def listing():
    c = ee.ImageCollection(COLLECTION).filterBounds(roi).filterDate(config()['pre_start'], config()['base_start'])
    sel = ['system:index', 'system:time_start']
    info = call(lambda: c.reduceColumns(ee.Reducer.toList(2), sel).get('list').getInfo(), PRODUCT)
    n = call(lambda: c.size().getInfo(), f'{PRODUCT} size')
    if len(info) != n:
        raise ValueError(f'{PRODUCT}: received {len(info)} of {n} scenes')
    return pd.DataFrame(info, columns=['key', 'start'])


def get(key):
    out = OUT / 'parts' / PRODUCT / f'{key}.npz'
    if out.exists():                                                      # safe to rerun
        return
    arr = call(lambda: ee.data.computePixels({'expression': ee.Image(f'{COLLECTION}/{key}').select(L2A).unmask(0), 'fileFormat': 'NUMPY_NDARRAY',
                                              'grid': GRID}), f'{PRODUCT}/{key}')
    v = np.stack([np.asarray(arr[b])[ROW, COL] for b in L2A], -1)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name('.tmp.' + out.name)
    with open(tmp, 'wb') as f:
        np.savez(f, v=v)
    os.replace(tmp, out)


def read(key):
    with np.load(OUT / 'parts' / PRODUCT / f'{key}.npz') as z:
        return z['v']


t0 = time.time()
im = listing()
with ThreadPoolExecutor(8) as ex:
    list(ex.map(get, im.key))
    values = np.stack(list(ex.map(read, im.key))) if len(im) else np.empty((0, len(ROW), len(L2A)), np.uint16)
keep = (values != 0).any((1, 2))
im, values = im[keep], values[keep]
tmp = OUT / f'.tmp.{PRODUCT}.npz'
with open(tmp, 'wb') as f:
    np.savez(f, values=values, keys=im.key.to_numpy().astype(str), acquisition_ms=im.start.to_numpy(np.int64),
             bands=np.array(L2A))
os.replace(tmp, OUT / f'{PRODUCT}.npz')
log = {PRODUCT: dict(collection=COLLECTION, images=len(im), dropped_no_value=int((~keep).sum())),
       'seconds': round(time.time() - t0, 1)}
(OUT / 'EXTRACT.json').write_text(json.dumps(log, indent=1) + '\n')
print(json.dumps(log, indent=1))
