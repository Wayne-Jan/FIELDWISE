"""Tiny generated GeoTIFFs only. No YieldSAT download or credentials in CI."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

HAS_RASTERIO = importlib.util.find_spec('rasterio') is not None
if HAS_RASTERIO:
    import rasterio
    from rasterio.transform import from_origin
    from fieldwise import yieldsat as ys


@unittest.skipUnless(HAS_RASTERIO, 'install rasterio for the optional YieldSAT example')
class TestYieldSAT(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.raw = self.root / 'Raw'
        self.grid = dict(driver='GTiff', width=3, height=3, crs='EPSG:32632',
                         transform=from_origin(400000, 5200000, 10, 10))
        for year in range(2016, 2020):
            d = self.raw / 'Germany' / f'toy_wheat_{year}'
            for sub in ('weather', 's2_images', 'scl_masks'):
                (d / sub).mkdir(parents=True)
            m = dict(year=year, crop='wheat', seeding_date=f'01.01.{year}', harvesting_date=f'01.07.{year}',
                     seeding_date_type='provided_by_farmer', yield_ground_truth=99999)
            (d / 'metadata-toy.json').write_text(json.dumps(m))
            dates = pd.date_range(f'{year}-01-01', f'{year}-07-01')
            pd.DataFrame(dict(Date=dates, Temp_mean=293.15)).to_csv(d / 'weather/test.csv', index=False)
            with rasterio.open(d / f's2_images/S2_L2A_{year}0107.tif', 'w', **self.grid,
                               count=12, dtype='uint16') as dst:
                dst.descriptions = tuple(f'B{b:02} - test' for b in range(1, 13))
                dst.write(np.full((3, 3), 800, 'uint16'), 4)
                dst.write(np.arange(9, dtype='uint16').reshape(3, 3) * 100 + 2000, 8)
            with rasterio.open(d / f'scl_masks/S2_L2A_SCL_{year}0107.tif', 'w', **self.grid,
                               count=1, dtype='uint8') as dst:
                dst.write(np.array([[0, 9, 4], [4, 4, 4], [4, 4, 4]], 'uint8'), 1)
            # A malformed scene after the cutoff must never be opened.
            (d / f's2_images/S2_L2A_{year}0601.tif').write_bytes(b'not a raster')
            if year < 2019:
                self.yield_file(d)

    def yield_file(self, folder):
        (folder / 'yield_masks').mkdir()
        with rasterio.open(folder / 'yield_masks/mean_toy.tif', 'w', **self.grid, count=1,
                           dtype='float32', nodata=-1) as dst:
            dst.write(np.linspace(2, 6, 9, dtype='float32').reshape(3, 3), 1)

    def test_cutoff_and_oos_base(self):
        scenes = ys.load(self.root, 'Germany', 'wheat', 2019, 'tau3', 2)
        self.assertIsNone(scenes[-1].truth)
        self.assertEqual(scenes[-1].dates, 1)
        self.assertEqual(len(scenes[-1].row), 8)
        self.assertTrue(np.isnan(scenes[-1].features[0]).all())
        np.testing.assert_allclose(scenes[-1].features[1], [.14, 0., .14, 1.], atol=1e-7)
        px, _, fits = ys.prepare(scenes, 'wheat', 'tau3')
        self.assertTrue(all(f['last_label_ms'] <= f['cutoff_ms'] for f in fits))
        self.assertTrue(px[px.year == 2019].target.isna().all())
        scenes[2].truth[:] += 9
        new, _, _ = ys.prepare(scenes, 'wheat', 'tau3')
        np.testing.assert_array_equal(px.pred[px.year == 2018], new.pred[new.year == 2018])
        self.assertFalse(np.allclose(px.pred[px.year == 2019], new.pred[new.year == 2019]))

    def test_target_maps_optional_and_used_only_for_scoring(self):
        dest = self.root / 'out'
        cmd = ['fieldwise.yieldsat', '--raw', str(self.raw), '--out', str(dest), '--target', '2019']
        with patch('sys.argv', cmd):
            ys.main()
        first, = dest.iterdir()
        self.yield_file(self.raw / 'Germany/toy_wheat_2019')
        with patch('sys.argv', cmd + ['--evaluate']):
            ys.main()
        second, = set(dest.iterdir()) - {first}
        pd.testing.assert_frame_equal(pd.read_parquet(first / 'predictions.parquet'),
                                      pd.read_parquet(second / 'predictions.parquet'))
        self.assertNotIn('measured_pixels', pd.read_csv(first / 'fields.csv'))
        self.assertEqual(pd.read_csv(second / 'fields.csv').measured_pixels.iloc[0], 8)
        with rasterio.open(second / 'map_1.tif') as f:
            self.assertEqual(f.transform, self.grid['transform'])
            self.assertEqual(f.descriptions, ('pred_base', 'within_field', 'field_offset', 'pred_fieldwise', 's15'))
            a = f.read()
            np.testing.assert_allclose(a[0] + a[1] + a[2], a[3], atol=1e-5)

    def test_ambiguous_roots_and_incomplete_archives(self):
        with self.assertRaisesRegex(ValueError, 'earlier years'):
            ys.load(self.raw, 'Germany', 'wheat', 2017, 'tau3', 1)
        (self.root / 'Germany').mkdir()
        with self.assertRaisesRegex(ValueError, 'single Germany'):
            ys.load(self.root, 'Germany', 'wheat', 2019, 'tau3', 1)
