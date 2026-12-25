"""Encode each distinct forecast window once with TESSERA v2 Nano.

Run python -m fieldwise.collect.encode <collect_root> <paths.json> <out_dir> [device] [chunk].
RPT uses the original per-pixel rows, aligned with the field grid by case and pixel order.
Only the field-mean residual estimator uses pooled vectors.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fieldwise.collect.reader import CollectionData
from fieldwise.fm import DIM, MODEL, WINDOWS, views
from fieldwise.fm.encode import Encoder, ModelPaths


def save(path, write):
    tmp = path.with_name('.' + path.name + '.tmp' + path.suffix)
    write(tmp)
    os.replace(tmp, path)


def encode(d, enc, cases, out, chunk):
    out.mkdir(parents=True, exist_ok=True)
    order = list(cases.case_id)
    prefix = cases.case_id.str.rsplit(':', n=1).str[0]
    slots = np.stack([prefix + ':' + WINDOWS[0], prefix + ':tau1', cases.case_id], 1)
    keys = list(dict.fromkeys(slots.ravel()))
    sizes = cases.n_pix.to_numpy(np.int64)
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    index = pd.DataFrame(dict(case_id=order, row_start=starts, n_pixels=sizes))
    own = dict(zip(order, zip(starts, sizes)))
    if len(own) != len(order) or chunk <= 0:
        raise ValueError('Expected unique case IDs and a positive pixel batch size')
    pixels = np.full((sizes.sum(), DIM), np.nan, np.float16)
    mean_of, n_enc = {}, 0
    t0 = time.time()
    for key in keys:
        fid, window = d.case(key)
        field = views.Field(d, fid, window)
        if key in own and own[key][1] != field.n:
            raise ValueError(f'{key}: pixel count differs from the field grid')
        total, n = np.zeros(DIM, np.float64), 0
        for pos in field.chunks(chunk):
            # Use the same precision for the stored maps and the means.
            emb = enc.encode(views.tessera(field, pos)).astype(np.float16)
            if key in own:
                pixels[own[key][0] + pos] = emb
            good = np.isfinite(emb).all(1)
            total += emb[good].sum(0, dtype=np.float64)
            n += int(good.sum())
            n_enc += len(pos)
        mean_of[key] = (total / n).astype(np.float32) if n else np.full(DIM, np.nan, np.float32)
    means = np.stack([mean_of[key] for key in slots.ravel()]).reshape(len(order), len(WINDOWS), 1, DIM)
    stats = dict(weights_sha256=enc.weights_sha256, dim=DIM, pixels_encoded=n_enc,
                 seconds=round(time.time() - t0, 2))
    log = dict(cases=len(order), stages=cases.stage.value_counts().to_dict(), windows=len(keys), models={MODEL: stats},
               tessera_rows=len(pixels), tessera_nan_row_share=float((~np.isfinite(pixels).all(1)).mean()),
               means_nan_share=float(np.isnan(means).any(-1).mean()))
    save(out / 'tessera_pixels.npy', lambda p: np.save(p, pixels))
    save(out / 'tessera_index.parquet', lambda p: index.to_parquet(p, index=False))
    save(out / 'fm_means.npz', lambda p: np.savez_compressed(p, case_ids=np.array(order), means=means,
                                                           windows=np.array(WINDOWS), models=np.array([MODEL])))
    save(out / 'ENCODE.json', lambda p: p.write_text(json.dumps(log, indent=1)))
    return log


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path)
    ap.add_argument('paths', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('device', nargs='?', default='cuda')
    ap.add_argument('chunk', nargs='?', default=4096, type=int)
    args = ap.parse_args()
    cfg = json.loads(args.paths.read_text())
    paths = ModelPaths(Path(cfg['tessera_code']), Path(cfg['tessera_weights']))
    d = CollectionData(args.root)
    cases = d.cases.reset_index().sort_values(['fid', 'stage']).reset_index(drop=True)
    enc = Encoder(paths, device=args.device, batch=args.chunk)
    print(json.dumps(encode(d, enc, cases, args.out, args.chunk), indent=1))


if __name__ == '__main__':
    main()
