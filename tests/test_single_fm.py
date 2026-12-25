"""Single-encoder regression tests. All inputs here are synthetic."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from fieldwise import readout
from fieldwise.collect.encode import encode
from fieldwise.collect.reader import CollectionData, DAY, S2B
from fieldwise.explain.inference import field_offsets, readout_contributions
from fieldwise.fm import DIM, MODEL, WEIGHTS_SHA256, WINDOWS
from fieldwise.tutorial import model
from fieldwise.tutorial.study import load_tessera


def fixture(root):
    """One field, three mapped pixels, two in-season stages, one persistently cloudy pixel."""
    for sub in ('base_inputs', 'raw/s1_rtc', 'raw/s1_rtc_pre', 'raw/base_inputs/s2', 'raw/fm_products'):
        (root / sub).mkdir(parents=True)
    t = pd.Timestamp('2022-01-01').value // 1_000_000
    end = t + np.array([15, 30]) * DAY
    fid = 900001
    cases = pd.DataFrame(dict(case_id=['demo:tau1', 'demo:tau2'], stage=['tau1', 'tau2'], fid=fid, n_pix=3,
                              input_start_utc_ms=t, window_end_utc_ms=end, decision_utc_ms=end + 6 * DAY))
    cases.to_parquet(root / 'base_inputs/CASES.parquet')
    np.savez(root / 'base_inputs/corn_grid.npz', row=[0, 0, 0], col=[0, 1, 2], fid=[fid], pix0=[0, 3])
    np.savez(root / 'raw/s1_rtc/PIXELS_LONLAT.npz', lon=[1., 2., 3.], lat=np.ones(3), fid=[fid] * 3)
    s2 = root / 'raw/base_inputs/s2'
    scenes = []
    for i, time in enumerate([t - 10 * DAY, t, end[0]]):
        data = np.full((1, 3, len(S2B)), 1000 * (i + 1), np.uint16)
        data[0, 1, :-1] += 100
        data[0, :, -1] = [4, 4, 9]
        if i == 0:
            np.savez(root / 'raw/fm_products/s2_l2a_pre.npz', values=data, bands=S2B,
                     keys=['earlier'], acquisition_ms=[time])
        else:
            scenes.append(dict(image_id=str(i), time_ms=int(time), tile='test'))
            np.savez(s2 / f'{i}.npz', **{b: data[..., j] for j, b in enumerate(S2B)})
    (s2 / 'IMAGES.json').write_text(json.dumps(scenes))
    for folder, day in [('s1_rtc_pre', -10), ('s1_rtc', 1)]:
        dst = root / 'raw' / folder
        np.savez(dst / 'RTC.npz', values=np.full((2, 3, 2), .15), valid=np.ones((2, 3, 2), bool),
                 time_ms=t + DAY * np.array([day, day + 1]), orbit=['A', 'D'], rtc_id=[folder + 'A', folder + 'D'])
        pd.DataFrame(dict(fid=fid, image=[0, 1])).to_parquet(dst / 'FIELD_IMAGES.parquet')
    return CollectionData(root), cases


class Probe:
    weights_sha256 = WEIGHTS_SHA256

    def encode(self, v):
        values = np.where(v['has_observation'], v['s2_bands'][:, -1, 0], np.nan)
        return np.tile(values[:, None], (1, DIM))


class TestTessera(unittest.TestCase):
    def test_reuse_and_cutoff(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d, cases = fixture(root)
            out = root / 'encode'
            log = encode(d, Probe(), cases, out, chunk=2)
            self.assertEqual(log['windows'], 3)
            self.assertEqual(log['models'][MODEL]['pixels_encoded'], 9)
            means, _, px = load_tessera(out, cases.iloc[::-1])
            np.testing.assert_equal(px[:, 0], [2000, 2100, np.nan, 3000, 3100, np.nan])
            np.testing.assert_equal(means['demo:tau1'][:, 0], [1050, 2050, 2050])
            np.testing.assert_equal(means['demo:tau2'][:, 0], [1050, 2050, 3050])
            with np.load(out / 'fm_means.npz') as z:
                self.assertEqual(z['models'].tolist(), [MODEL])
                m, ids = z['means'], z['case_ids']
            # A previous release can put TESSERA in a different column.
            def rewrite(models, windows=WINDOWS):
                np.savez(out / 'fm_means.npz', means=np.concatenate([np.zeros_like(m), m], axis=2),
                         case_ids=ids, windows=windows, models=models)
            rewrite(['other', MODEL])
            old, _, _ = load_tessera(out, cases)
            np.testing.assert_equal(old['demo:tau2'], means['demo:tau2'])
            for labels, slots in [([MODEL, MODEL], WINDOWS), (['other', MODEL], WINDOWS[::-1]),
                                  (['other', 'unused'], WINDOWS)]:
                rewrite(labels, slots)
                with self.assertRaises(ValueError):
                    load_tessera(out, cases)
            rewrite(['other', MODEL])
            with self.assertRaises(ValueError):
                load_tessera(out, cases.assign(n_pix=4))
            log['models'][MODEL]['weights_sha256'] = 'wrong'
            (out / 'ENCODE.json').write_text(json.dumps(log))
            with self.assertRaisesRegex(ValueError, 'checkpoint'):
                load_tessera(out, cases)

    def test_old_model_needs_refit(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'config.json').write_text(json.dumps({'foundation_models': [MODEL, 'other']}))
            with self.assertRaisesRegex(ValueError, 'Refit'):
                model.load(tmp)

    def test_figure_3_and_no_readout(self):
        bundle = dict(config=dict(strengths=dict(gamma=.5, kappa=.5), alpha=.1))
        cases = pd.DataFrame(dict(case_id=['a', 'b'], fid=1, stage='tau3', base_mean=14.,
                                  G=-2.920, Cal=-2.740, rhat=[-1.124, np.nan]))
        offsets = field_offsets(bundle, cases)
        np.testing.assert_allclose(offsets.u_shrink, [-1.124, -2.83])
        np.testing.assert_allclose(offsets.u_f16, [-1.370, -2.83])
        np.testing.assert_allclose(offsets.u, [-1.1486, -2.83])
        means = field_offsets(bundle, cases.assign(beta=.5, s15_mean=[1e-7, 0])).fieldwise_mean
        np.testing.assert_allclose(means, [14 - 1.1486 + .5e-7, 14 - 2.83], rtol=0, atol=1e-12)

    def test_readout_decomposition(self):
        rng = np.random.default_rng(42)
        b7 = rng.normal(size=(9, 7))
        means = rng.normal(size=(9, 3, DIM))
        means[0, 0] = np.nan
        full, first = readout.window_blocks(means, np.full(9, 2))
        for s, features in [('tau1', first), ('tau2', full), ('harvest', full)]:
            cases = pd.DataFrame(dict(stage=s, year=np.repeat([2020, 2021, 2022], 3),
                                      label_ms=0, decision_ms=1))
            rh, models = readout.readouts(cases, b7, means, np.full(9, 2), rng.normal(size=9))
            bundle = dict(readouts={MODEL: {s: models[s, 2022]}})
            self.assertEqual(len(models[s, 2022].beta), 7 + features.shape[1])
            terms = readout_contributions(bundle, cases.stage, b7, means)
            np.testing.assert_allclose(terms.rhat.to_numpy()[-3:], rh[-3:], atol=1e-12)
