"""Per-pixel inputs to TESSERA v2 Nano. The reader enforces the observation and availability cutoffs."""
import numpy as np

L2A = ['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B9', 'B11', 'B12']   # D.s2 band order (SCL is band 12)
SCL_INVALID_TESSERA = (0, 1, 2, 3, 8, 9)
TESSERA_S2 = ('B4', 'B2', 'B3', 'B8', 'B8A', 'B5', 'B6', 'B7', 'B11', 'B12')


def day_of_year(ms):
    d = np.asarray(ms, dtype='datetime64[ms]').astype('datetime64[D]')
    return (d - d.astype('datetime64[Y]').astype('datetime64[D]')).astype(np.int64) + 1


class Field:
    """Read the optical and radar time series for one chunk of a field at a time."""

    def __init__(self, D, fid, w):
        self.D, self.fid, self.w = D, int(fid), w
        self.n = len(D.pixels(fid)['lat'])

    def chunks(self, size=8192):
        for lo in range(0, self.n, size):
            yield np.arange(lo, min(self.n, lo + size))

    def l2a(self, pos):
        s = self.D.s2(self.fid, self.w, positions=pos)
        v = s['values'][..., :12] + s['boa_add_offset'][:, None, None].astype(np.float64)
        ok = s['found'][..., :12] & s['valid'][..., :12] & np.isfinite(v) & (v >= 0)
        scl = np.where(s['found'][..., 12] & s['valid'][..., 12], s['values'][..., 12], -1.0)
        return s, v, ok, scl

    def s1_rtc(self, pos):
        return self.D.s1_rtc(self.fid, self.w, latency_hours=48, positions=pos)


def tessera_rtc_scale(power, valid):
    """Exact vendored amplitude_to_db operations, including float32 and 32767 cap.

    MPC calls its values gamma0 power; this reproduces TESSERA's preprocessing
    (20*log10), not the physical power-to-dB formula (10*log10).
    """
    power = np.asarray(power, np.float32)
    good = np.asarray(valid, bool) & np.isfinite(power) & (power > 0)
    out = np.zeros(power.shape, np.int16)
    out[good] = np.clip((20.0 * np.log10(power[good]) + 50.0) * 200.0, 0, 32767).astype(np.int16)
    return out.astype(np.float32)


def tessera(F, pos):
    s, v, ok, scl = F.l2a(pos)
    ix = [L2A.index(b) for b in TESSERA_S2]
    clear = (scl >= 0) & ~np.isin(scl, SCL_INVALID_TESSERA) & ok[..., ix].all(-1)            # [images, pixels]
    s2 = np.where(clear[..., None], v[..., ix], 0.0).transpose(1, 0, 2).astype(np.float32)
    r = F.s1_rtc(pos)
    val = tessera_rtc_scale(r['values'], r['found'] & r['valid']).transpose(1, 0, 2)
    doy1 = day_of_year(r['acquisition_ms'])
    out = dict(model='tessera', s2_bands=s2, s2_doys=day_of_year(s['acquisition_ms']), s2_masks=clear.T,
               has_observation=clear.any(0), positions=pos, s2_image_ids=s['image_ids'], relaxed=[])
    for o, name in (('A', 'asc'), ('D', 'desc')):
        k = np.flatnonzero(r['orbit'] == o)
        out[f's1_{name}_bands'], out[f's1_{name}_doys'] = val[:, k], doy1[k]
    out['s1_valid'] = np.any(val != 0, axis=-1)  # official encoder treats all-zero scaled frames as absent
    out['s1_image_ids'] = r['keys']
    out['s1_unavailable'] = r['unavailable']
    out['s1_source'] = 'MPC RTC gamma0; validated native windows'
    return out
