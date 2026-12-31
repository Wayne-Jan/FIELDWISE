"""Unit tests for season-to-date retrieval descriptor ratios and the tutorial version guard."""
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from fieldwise import bank as fb, retrieval
from fieldwise.base.data import DATE_PAD
from fieldwise.tutorial import descriptors as D
from fieldwise.tutorial import infer as tutorial_infer
from fieldwise.tutorial import run as tutorial_run
from fieldwise.tutorial.study import Study, season_crop

DAY = D.DAY


class FakeSeason:
    """Minimal season wrapper matching Season.case_inputs slicing semantics."""

    def __init__(self, s2, scl, ok, day, weather, weather_day, soil, dem):
        self._s2 = s2
        self._scl = scl
        self._ok = ok
        self._day = day
        self._weather = weather
        self._weather_day = weather_day
        self.soil = soil
        self.dem = dem

    def case_inputs(self, c, gpix0):
        p0, n = int(c.pix0), int(c.n_pix)
        return dict(
            case_id=c.case_id,
            pix0=int(gpix0),
            s2=self._s2[p0:p0 + n, int(c.i0):int(c.i1)],
            scl=self._scl[p0:p0 + n, int(c.i0):int(c.i1)],
            ok=self._ok[p0:p0 + n, int(c.i0):int(c.i1)],
            day=self._day[int(c.i0):int(c.i1)],
            weather=self._weather[int(c.w0):int(c.w1)],
            weather_day=self._weather_day[int(c.w0):int(c.w1)],
        )


def make_fixture(prefix='f0', i1_harvest=15, w1_harvest=15, vi_scale=1.0, temp_offset=0.0,
                 soil_offset=0.0, topo_offset=0.0, extra_invalid_s2=(), extra_invalid_w=()):
    """Build a FakeSeason and case table with nonzero start offsets (full.i0=3, c.i0=5, full.w0=4, c.w0=5)."""
    n_pix, total_s2, total_w = 2, 30, 30
    day = np.arange(100, 100 + total_s2, dtype=np.int32)
    wday = np.arange(100, 100 + total_w, dtype=np.int64)

    s2 = np.zeros((n_pix, total_s2, 12), dtype=np.float32)
    s2[..., 3] = 0.10
    s2[..., 4] = 0.15
    s2[..., 7] = 0.40 * vi_scale
    s2[..., 8] = 0.45 * vi_scale
    s2[..., 10] = 0.20
    scl = np.full((n_pix, total_s2), 4, dtype=np.int16)
    ok = np.ones((n_pix, total_s2), dtype=bool)

    # Pre-cut S2 invalidity modes across indices 5..14 (days 105..114)
    scl[:, 6] = 3                 # stage 0: bad SCL on all pixels -> invalid slot
    scl[0, 7] = 5                 # stage 0: pixel 0 valid, pixel 1 invalid -> field mean finite
    ok[1, 7] = False
    scl[:, 8] = 7                 # stage 0: NaN B08 on all pixels -> invalid slot
    s2[:, 8, 7] = np.nan
    scl[:, 9] = 7                 # stage 1: valid on all pixels
    scl[:, 10] = 9                # stage 1: bad SCL on all pixels -> invalid slot
    ok[:, 11] = False             # stage 1: ok=False on all pixels -> invalid slot
    s2[:, 13, 3] = -0.1           # stage 2: negative B04 -> invalid slot
    for idx in extra_invalid_s2:
        ok[:, idx] = False

    weather = np.tile(np.array([290.0 + temp_offset, 295.0 + temp_offset, 285.0 + temp_offset, 0.001],
                               dtype=np.float64), (total_w, 1))
    weather[6, 3] = np.nan        # stage 0: NaN precip -> invalid slot
    wday[7] = DATE_PAD            # stage 0: DATE_PAD -> invalid slot
    weather[10, 0] = np.nan       # stage 1: NaN tmean -> invalid slot
    weather[11, 2] = np.nan       # stage 1: NaN tmin -> invalid slot
    for idx in extra_invalid_w:
        weather[idx, 1] = np.nan

    soil = (np.linspace(1.0, 2.0, n_pix * len(D.SOIL)).reshape(n_pix, len(D.SOIL)) + soil_offset).astype(np.float32)
    dem = (np.linspace(10.0, 20.0, n_pix * len(D.TERRAIN)).reshape(n_pix, len(D.TERRAIN)) + topo_offset).astype(np.float32)

    season = FakeSeason(s2, scl, ok, day, weather, wday, soil, dem)
    cases = pd.DataFrame([
        dict(case_id=f'{prefix}:tau1', stage='tau1', pix0=0, n_pix=n_pix, i0=5, i1=9, w0=5, w1=9, window_end_utc_ms=109 * DAY),
        dict(case_id=f'{prefix}:tau2', stage='tau2', pix0=0, n_pix=n_pix, i0=5, i1=12, w0=5, w1=12, window_end_utc_ms=112 * DAY),
        dict(case_id=f'{prefix}:tau3', stage='tau3', pix0=0, n_pix=n_pix, i0=5, i1=14, w0=5, w1=14, window_end_utc_ms=114 * DAY),
        dict(case_id=f'{prefix}:tau4', stage='tau4', pix0=0, n_pix=n_pix, i0=5, i1=15, w0=5, w1=15, window_end_utc_ms=115 * DAY),
        dict(case_id=f'{prefix}:harvest', stage='harvest', pix0=0, n_pix=n_pix, i0=3, i1=i1_harvest, w0=4, w1=w1_harvest,
             window_end_utc_ms=130 * DAY),
    ])
    return season, cases


class TestAsOfDescriptors(unittest.TestCase):
    def test_crop_identity(self):
        self.assertEqual(season_crop(pd.DataFrame({'year': [2021]})), 'corn')
        self.assertEqual(season_crop(pd.DataFrame({'crop': ['wheat', 'wheat']})), 'wheat')
        with self.assertRaisesRegex(ValueError, 'one supported crop'):
            season_crop(pd.DataFrame({'crop': ['corn', 'wheat']}))
        with mock.patch('fieldwise.tutorial.study.Season', side_effect=[types.SimpleNamespace(crop=c)
                                                                       for c in ('wheat', 'corn')]):
            with self.assertRaisesRegex(ValueError, 'one crop'):
                Study(['first', 'second'])

    def test_expected_ratios_counts_and_nonzero_offsets(self):
        season, cases = make_fixture(i1_harvest=24, w1_harvest=26)
        df = pd.DataFrame(D.field_season(season, cases, crop='corn')).set_index('case_id')

        s2_ratio_cols = [c for c in df.columns if c.startswith('q_s2_fixedgdd4__') and c.endswith('__valid_ratio')]
        w_ratio_cols = [c for c in df.columns if c.startswith('q_weather_fixedgdd4__') and c.endswith('__valid_ratio')]
        self.assertEqual(len(s2_ratio_cols), 15)
        self.assertEqual(len(w_ratio_cols), 4)
        self.assertEqual(len(df.columns), 353)

        # (stage_case, s2_denom, s2_season_obs, s2_stage_obs, px_time_ratio, w_denom, w_stage_days)
        expected = [
            ('f0:tau1', 4, 2, [2, None, None, None], 3 / 8, 4, [2, None, None, None]),
            ('f0:tau2', 7, 3, [2, 1, None, None], 5 / 14, 7, [2, 1, None, None]),
            ('f0:tau3', 9, 4, [2, 1, 1, None], 7 / 18, 9, [2, 1, 2, None]),
            ('f0:tau4', 10, 5, [2, 1, 1, 1], 9 / 20, 10, [2, 1, 2, 1]),
        ]
        for cid, s2_den, s2_obs, st_obs, px_ratio, w_den, st_days in expected:
            row = df.loc[cid]
            for vi in ('ndvi', 'ndre', 'ndmi'):
                self.assertEqual(row[f'q_s2_fixedgdd4__{vi}__valid_obs'], s2_obs)
                self.assertAlmostEqual(row[f'q_s2_fixedgdd4__{vi}__valid_ratio'], s2_obs / s2_den, places=12)
                for st, cnt in enumerate(st_obs):
                    obs_col = f'q_s2_fixedgdd4__stage{st}__{vi}__valid_obs'
                    rat_col = f'q_s2_fixedgdd4__stage{st}__{vi}__valid_ratio'
                    if cnt is None:
                        self.assertTrue(np.isnan(row[obs_col]))
                        self.assertTrue(np.isnan(row[rat_col]))
                    else:
                        self.assertEqual(row[obs_col], cnt)
                        self.assertAlmostEqual(row[rat_col], cnt / s2_den, places=12)
            self.assertAlmostEqual(row['q_s2_asof__valid_pixel_time_ratio'], px_ratio, places=12)
            for st, cnt in enumerate(st_days):
                day_col = f'q_weather_fixedgdd4__stage{st}__valid_days'
                rat_col = f'q_weather_fixedgdd4__stage{st}__valid_ratio'
                if cnt is None:
                    self.assertTrue(np.isnan(row[day_col]))
                    self.assertTrue(np.isnan(row[rat_col]))
                else:
                    self.assertEqual(row[day_col], cnt)
                    self.assertAlmostEqual(row[rat_col], cnt / w_den, places=12)

    def test_zero_denominators_return_nan(self):
        season, cases = make_fixture(prefix='z0', i1_harvest=15, w1_harvest=15)
        zero_cases = pd.DataFrame([
            dict(case_id='z0:tau1', stage='tau1', pix0=0, n_pix=2, i0=5, i1=5, w0=6, w1=6, window_end_utc_ms=109 * DAY),
            dict(case_id='z0:harvest', stage='harvest', pix0=0, n_pix=2, i0=3, i1=15, w0=4, w1=15, window_end_utc_ms=130 * DAY),
        ])
        row = pd.DataFrame(D.field_season(season, zero_cases, crop='corn')).iloc[0]
        for vi in ('ndvi', 'ndre', 'ndmi'):
            self.assertEqual(row[f'q_s2_fixedgdd4__{vi}__valid_obs'], 0)
            self.assertTrue(np.isnan(row[f'q_s2_fixedgdd4__{vi}__valid_ratio']))
            self.assertEqual(row[f'q_s2_fixedgdd4__stage0__{vi}__valid_obs'], 0)
            self.assertTrue(np.isnan(row[f'q_s2_fixedgdd4__stage0__{vi}__valid_ratio']))
            for st in (1, 2, 3):
                self.assertTrue(np.isnan(row[f'q_s2_fixedgdd4__stage{st}__{vi}__valid_ratio']))
        self.assertTrue(np.isnan(row['q_s2_asof__valid_pixel_time_ratio']))
        self.assertEqual(row['q_weather_fixedgdd4__stage0__valid_days'], 0)
        self.assertTrue(np.isnan(row['q_weather_fixedgdd4__stage0__valid_ratio']))
        for st in (1, 2, 3):
            self.assertTrue(np.isnan(row[f'q_weather_fixedgdd4__stage{st}__valid_ratio']))

        # S2 denominator zero while weather denominator is nonzero (idx 5 valid, idx 6 invalid NaN)
        one_zero_cases = pd.DataFrame([
            dict(case_id='z1:tau1', stage='tau1', pix0=0, n_pix=2, i0=5, i1=5, w0=5, w1=7, window_end_utc_ms=109 * DAY),
            dict(case_id='z1:harvest', stage='harvest', pix0=0, n_pix=2, i0=3, i1=15, w0=4, w1=15, window_end_utc_ms=130 * DAY),
        ])
        row1 = pd.DataFrame(D.field_season(season, one_zero_cases, crop='corn')).iloc[0]
        self.assertTrue(np.isnan(row1['q_s2_fixedgdd4__ndvi__valid_ratio']))
        self.assertTrue(np.isnan(row1['q_s2_asof__valid_pixel_time_ratio']))
        self.assertEqual(row1['q_weather_fixedgdd4__stage0__valid_days'], 1)
        self.assertAlmostEqual(row1['q_weather_fixedgdd4__stage0__valid_ratio'], 0.5, places=12)

    def test_tail_length_invariance_descriptors_and_selection(self):
        specs = [
            ('2021:f0', 2021, 20, 19, 1.00, 0.0, 0.0, 0.0, (), ()),
            ('2021:f1', 2021, 24, 23, 1.25, 1.5, 0.5, 2.0, (9,), ()),
            ('2021:f2', 2021, 29, 28, 0.85, -1.0, 1.2, -1.5, (), (8,)),
            ('2022:q0', 2022, 22, 21, 1.10, 0.5, 0.3, 1.0, (), ()),
            ('2022:q1', 2022, 27, 26, 0.90, -0.5, 0.9, -0.8, (12,), (9,)),
        ]

        def build(use_long_tails):
            q_rows, case_rows = [], []
            for prefix, year, i1_long, w1_long, vi_s, t_off, s_off, topo_off, ex_s2, ex_w in specs:
                i1_h = i1_long if use_long_tails else 15
                w1_h = w1_long if use_long_tails else 15
                season, cases = make_fixture(prefix, i1_harvest=i1_h, w1_harvest=w1_h, vi_scale=vi_s,
                                             temp_offset=t_off, soil_offset=s_off, topo_offset=topo_off,
                                             extra_invalid_s2=ex_s2, extra_invalid_w=ex_w)
                early = cases[cases.stage.isin(('tau1', 'tau2', 'harvest'))].copy()
                q_rows.extend(D.field_season(season, early, crop='corn'))
                for st, dec, lab in (('tau1', 1_000_000 if year == 2021 else 10_000_000,
                                      5_000_000 if year == 2021 else 20_000_000),
                                     ('tau2', 2_000_000 if year == 2021 else 11_000_000,
                                      5_000_000 if year == 2021 else 20_000_000)):
                    case_rows.append(dict(case_id=f'{prefix}:{st}', year=year, stage=st,
                                          decision_ms=float(dec), label_ms=float(lab)))
            q_df = pd.DataFrame(q_rows)
            bank_cases = pd.DataFrame(case_rows)
            num_cols = [c for c in q_df.columns if c != 'case_id']
            groups = retrieval.prefix_groups(num_cols, tutorial_run.QGROUPS)
            refs = retrieval.select_references(bank_cases, q_df[num_cols], groups, k=3)
            return q_df, refs

        q_short, refs_short = build(False)
        q_long, refs_long = build(True)
        pd.testing.assert_frame_equal(q_short, q_long, check_exact=True)
        self.assertEqual(len(refs_short), 12)
        pd.testing.assert_frame_equal(refs_short, refs_long, check_exact=True)

    def test_descriptor_version_guard_export_and_serving(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            legacy_db = root / 'legacy_db'
            legacy_db.mkdir()
            pd.DataFrame({'case_id': ['c1'], 'q_s2_fixedgdd4__ndvi__valid_ratio': [0.2]}).to_parquet(
                legacy_db / 'descriptors.parquet', index=False
            )
            with self.assertRaises(ValueError):
                tutorial_run.check_descriptor_version(legacy_db, 'RPT database')

            wrong_db = root / 'wrong_db'
            wrong_db.mkdir()
            (wrong_db / tutorial_run.DB_META).write_text(json.dumps({'descriptor_version': 'legacy_full_season'}))
            with self.assertRaises(ValueError):
                tutorial_run.check_descriptor_version(wrong_db, 'RPT database')

            bad_json_db = root / 'bad_json_db'
            bad_json_db.mkdir()
            (bad_json_db / tutorial_run.DB_META).write_text('{invalid')
            with self.assertRaises(ValueError):
                tutorial_run.check_descriptor_version(bad_json_db, 'RPT database')

            B = pd.DataFrame([
                dict(case_id='c1', year=2021, field=1, stage='tau1', decision_ms=1.0, label_ms=2.0),
                dict(case_id='c2', year=2022, field=1, stage='tau1', decision_ms=3.0, label_ms=4.0),
            ])
            bank = fb.Bank(B.copy(), np.array([0, 0, 1, 1], np.int64), np.array([0, 1, 2, 3], np.int64),
                           np.ones(4, np.float32), np.ones(4, np.float32), np.ones(4, bool))
            S = types.SimpleNamespace(
                crop='wheat',
                emb_index=pd.DataFrame(dict(case_id=['c1', 'c2'], row_start=[0, 2], n_pixels=[2, 2])),
                emb=np.ones((4, 3), np.float16),
                lon=np.zeros(4),
                lat=np.zeros(4),
            )
            Q = pd.DataFrame({'q_s2_fixedgdd4__ndvi__valid_ratio': [0.5, 0.25]},
                             index=pd.Index(['c1', 'c2'], name='case_id'))

            with self.assertRaises(ValueError):
                tutorial_run.save_database(legacy_db, bank, B, S, Q, 2022)

            fresh_db = root / 'fresh_db'
            tutorial_run.save_database(fresh_db, bank, B, S, Q, 2022)
            meta = json.loads((fresh_db / tutorial_run.DB_META).read_text())
            self.assertEqual(meta['descriptor_version'], D.DESCRIPTOR_VERSION)
            self.assertEqual(tutorial_run.check_descriptor_version(fresh_db, 'RPT database'), 'wheat')

            good_model = root / 'good_model'
            good_model.mkdir()
            tutorial_run.write_descriptor_version(good_model)
            with mock.patch('sys.argv', ['infer', '--model', str(good_model), '--database', str(fresh_db),
                                         '--season', 'unused', '--out', str(root / 'wrong_crop')]):
                with self.assertRaisesRegex(ValueError, 'same crop'):
                    tutorial_infer.main()
            # Models from the Tainan release predate the crop field.
            path = good_model / tutorial_run.DB_META
            previous = json.loads(path.read_text())
            previous.pop('crop')
            path.write_text(json.dumps(previous))
            self.assertEqual(tutorial_run.check_descriptor_version(good_model, 'model'), 'corn')
            legacy_model = root / 'legacy_model'
            legacy_model.mkdir()

            out_legacy_db = root / 'out_legacy_db'
            with mock.patch('sys.argv', ['infer', '--model', str(good_model), '--database', str(legacy_db),
                                         '--season', str(root / 'unused'), '--out', str(out_legacy_db)]):
                with self.assertRaises(ValueError):
                    tutorial_infer.main()
            self.assertFalse(out_legacy_db.exists())

            out_legacy_model = root / 'out_legacy_model'
            with mock.patch('sys.argv', ['infer', '--model', str(legacy_model), '--database', str(fresh_db),
                                         '--season', str(root / 'unused'), '--out', str(out_legacy_model)]):
                with self.assertRaises(ValueError):
                    tutorial_infer.main()
            self.assertFalse(out_legacy_model.exists())


if __name__ == '__main__':
    unittest.main()
