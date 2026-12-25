"""Reader for public acquisitions produced by fieldwise.collect. No YieldSAT loader or dataset is required."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from typing import NamedTuple

class Window(NamedTuple):
    start_ms: int
    end_ms: int
    decision_ms: int

DAY, HOUR = 86_400_000, 3_600_000
S2B = ['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B9', 'B11', 'B12', 'SCL']


class CollectionData:
    def __init__(self, tw):
        tw = Path(tw)
        self.cases = pd.read_parquet(tw / 'base_inputs/CASES.parquet').set_index('case_id')
        with np.load(tw / 'base_inputs/corn_grid.npz') as z:
            row, col, fids, pix0 = z['row'].astype(np.int64), z['col'].astype(np.int64), z['fid'], z['pix0']
        self.fid_px = np.repeat(fids, np.diff(pix0))
        with np.load(tw / 'raw/s1_rtc/PIXELS_LONLAT.npz') as z:
            self.lon, self.lat = z['lon'], z['lat']
            assert np.array_equal(z['fid'], self.fid_px)
        self.sl = {int(f): slice(int(pix0[k]), int(pix0[k + 1])) for k, f in enumerate(fids)}
        # ---- S2 L2A: base grids + pre-season service-pixel values ----
        im = pd.DataFrame(json.loads((tw / 'raw/base_inputs/s2/IMAGES.json').read_text()))[['image_id', 'time_ms', 'tile']]
        cube = np.zeros((len(im), len(row), len(S2B)), np.uint16)

        def read(i):
            with np.load(tw / f'raw/base_inputs/s2/{im.image_id[i]}.npz') as z:
                cube[i] = np.stack([z[b][row, col] for b in S2B], -1)
        with ThreadPoolExecutor(8) as ex:
            list(ex.map(read, range(len(im))))
        with np.load(tw / 'raw/fm_products/s2_l2a_pre.npz') as z:
            assert list(z['bands']) == S2B
            pre = pd.DataFrame(dict(image_id=z['keys'], time_ms=z['acquisition_ms'], tile=[k[-5:] for k in z['keys']]))
            cube = np.concatenate([z['values'].astype(np.uint16), cube])
        im = pd.concat([pre, im], ignore_index=True)
        assert im.image_id.is_unique
        o = np.lexsort((im.tile.to_numpy(), im.time_ms.to_numpy()))
        self.s2_im, self.s2_cube = im.iloc[o].reset_index(drop=True), cube[o]
        scl_any = self.s2_cube[..., 12] != 0
        self.s2_of = {f: np.flatnonzero(scl_any[:, s].any(1)) for f, s in self.sl.items()}
        # ---- S1 RTC: both extractions ----
        parts, fis, off = [], [], 0
        for d in ('raw/s1_rtc_pre', 'raw/s1_rtc'):
            with np.load(tw / d / 'RTC.npz') as z:
                parts.append({k: z[k] for k in z.files})
            fis.append(pd.read_parquet(tw / d / 'FIELD_IMAGES.parquet').assign(image=lambda g, o_=off: g.image + o_))
            off += len(parts[-1]['time_ms'])
        self.r = {k: np.concatenate([p[k] for p in parts]) for k in ('values', 'valid', 'time_ms', 'orbit', 'rtc_id')}
        assert len(np.unique(self.r['rtc_id'])) == len(self.r['rtc_id'])
        fi = pd.concat(fis, ignore_index=True)
        rank = np.empty(len(self.r['time_ms']), np.int64)
        rank[np.lexsort((self.r['rtc_id'], self.r['time_ms']))] = np.arange(len(rank))
        self.r1_of = {int(f): g.image.to_numpy()[np.argsort(rank[g.image.to_numpy()])] for f, g in fi.groupby('fid')}

    def case(self, case_id):
        if case_id.endswith(':pre_sowing_calendar_year'):
            tau1 = case_id.replace(':pre_sowing_calendar_year', ':tau1')
            r = self.cases.loc[tau1]
            y = pd.Timestamp(int(r.input_start_utc_ms), unit='ms').year
            s, e = (int(pd.Timestamp(f'{y - 1}-01-01').value // 1_000_000), int(pd.Timestamp(f'{y}-01-01').value // 1_000_000))
            return int(r.fid), Window(s, e, min(e + 6 * DAY, int(r.decision_utc_ms)))
        r = self.cases.loc[case_id]
        return int(r.fid), Window(int(r.input_start_utc_ms), int(r.window_end_utc_ms), int(r.decision_utc_ms))

    def pixels(self, fid):
        s = self.sl[int(fid)]
        return dict(fid=int(fid), lon=self.lon[s], lat=self.lat[s])

    def _pos(self, fid, positions):
        s = self.sl[int(fid)]
        return s, (np.arange(s.stop - s.start) if positions is None else np.asarray(positions, np.int64))

    # ------------------------------------------------------------------ S2 L2A, S1 RTC
    def s2(self, fid, w, positions=None):
        s, pos = self._pos(fid, positions)
        idx = self.s2_of[int(fid)]
        t = self.s2_im.time_ms.to_numpy(np.int64)[idx]
        idx = idx[(t >= w.start_ms) & (t < w.end_ms) & (t + 24 * HOUR <= w.decision_ms)]
        v = self.s2_cube[idx[:, None], s.start + pos].astype(np.float64)
        found = v != 0
        sel = self.s2_im.iloc[idx]
        return dict(fid=int(fid), image_ids=sel.image_id.tolist(), kind=np.full(len(idx), 'gee_s2_sr_harmonized', object),
                    acquisition_ms=sel.time_ms.to_numpy(np.int64), boa_add_offset=np.zeros(len(idx), np.int64), bands=S2B, positions=pos,
                    values=np.where(found, v, np.nan), found=found, valid=found.copy(), window=w._asdict())

    def s1_rtc(self, fid, w=None, *, latency_hours=48, positions=None):
        s, pos = self._pos(fid, positions)
        idx = self.r1_of.get(int(fid), np.zeros(0, np.int64))
        t = self.r['time_ms'][idx]
        if w is not None:
            idx = idx[(t >= w.start_ms) & (t < w.end_ms) & (t + latency_hours * HOUR <= w.decision_ms)]
        values = self.r['values'][idx[:, None], s.start + pos]
        return dict(product='s1_rtc', units='gamma0_linear_power', fid=int(fid), bands=['VV', 'VH'], positions=pos, values=values,
                    found=np.ones(values.shape, bool), valid=self.r['valid'][idx[:, None], s.start + pos], acquisition_ms=self.r['time_ms'][idx],
                    keys=self.r['rtc_id'][idx].tolist(), orbit=self.r['orbit'][idx].astype(object), unavailable=[],
                    served_by='taiwan_mpc_rtc', latency_hours=latency_hours)
