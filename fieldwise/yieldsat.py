"""Offline example using the Flexible Format of YieldSAT and FieldWise's direct pixel API.

The lightweight Base and Sentinel-2 features here are for onboarding. See docs/YIELDSAT.md
for the differences from the paper and the separate tutorial with foundation models.
"""
import argparse
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import reproject, Resampling

from . import correct_pixels
from .schedule import CROPS, DAY_MS, STAGES, schedule
from .tutorial.descriptors import SCL_VALID_CLASSES


def day(text, fmt='%d.%m.%Y'):
    return (datetime.strptime(text, fmt) - datetime(1970, 1, 1)).days


def single(folder, pattern):
    files = list(folder.glob(pattern))
    if len(files) != 1:
        raise ValueError(f'Expected one {pattern} in {folder}, found {len(files)}. Check the extracted archive.')
    return files[0]


@dataclass
class Scene:
    folder: Path
    year: int
    decision: int
    label: int
    grid: dict
    row: np.ndarray
    col: np.ndarray
    features: np.ndarray
    dates: int
    truth: np.ndarray | None = None

    def read_yield(self):
        # Only earlier maps are read during fitting. Evaluation opens held-out maps separately.
        path = single(self.folder / 'yield_masks', 'mean_*.tif')
        values = np.full((self.grid['height'], self.grid['width']), np.nan, np.float32)
        with rasterio.open(path) as src:
            if src.count != 1 or src.crs is None:
                raise ValueError(f'Expected a georeferenced single-band yield map in {path}')
            reproject(rasterio.band(src, 1), values, resampling=Resampling.nearest,
                      dst_crs=self.grid['crs'], dst_transform=self.grid['transform'], dst_nodata=np.nan)
        y = values[self.row, self.col]
        good = np.isfinite(y) & (y >= 0)
        if not good.any():
            raise ValueError(f'No aligned yield observations in {path}')
        return np.where(good, y, np.nan)


def timing(folder, metadata, stage):
    s, h = day(metadata['seeding_date']), day(metadata['harvesting_date'])
    if not 0 < h - s < 730:
        raise ValueError(f'Invalid season length in {folder}')
    data = pd.read_csv(single(folder / 'weather', '*.csv'), usecols=['Date', 'Temp_mean'])
    d = pd.to_datetime(data.Date, utc=True).dt.normalize()
    date_index = pd.date_range(pd.Timestamp(s, unit='D', tz='UTC'), periods=h - s + 1)
    temp = pd.Series(data.Temp_mean.to_numpy(float), index=d).reindex(date_index).to_numpy()
    if np.any(np.isfinite(temp) & ((temp < 180) | (temp > 350))):
        raise ValueError(f'Expected daily Temp_mean in kelvin in {folder}')
    season = pd.DataFrame([dict(season_id=folder.name, crop=metadata['crop'], sowing_day=s,
                                harvest_day=h, sowing_type=metadata['seeding_date_type'])])
    times = schedule(season, (temp - 273.15)[None, :], [s])
    c = times[times.stage == stage].iloc[0]
    return s, c


def optical(folder, sow, end):
    """Use the image footprint through the cutoff. Never derive target pixels from harvest coverage."""
    images = []
    for f in sorted((folder / 's2_images').glob('S2_L2A_*.tif')):
        stamp = f.stem.split('_')[-1]
        if sow <= day(stamp, '%Y%m%d') < end:
            images.append((f, folder / 'scl_masks' / f'S2_L2A_SCL_{stamp}.tif'))
    if not images:
        raise ValueError(f'No Sentinel-2 scenes in the requested window in {folder}')
    grid = None
    for image, mask in images:
        with rasterio.open(image) as src, rasterio.open(mask) as scl:
            info = dict(height=src.height, width=src.width, crs=src.crs, transform=src.transform)
            if grid is None:
                if not src.crs or not src.crs.is_projected or src.crs.linear_units != 'metre':
                    raise ValueError(f'Expected a projected grid in metres in {image}')
                grid = info
                footprint = np.zeros(src.shape, bool)
                count, total, squares, peak = np.zeros((4, *src.shape), np.float64)
                peak.fill(-np.inf)
            if info != grid or any(getattr(scl, k) != v for k, v in grid.items()):
                raise ValueError(f'Sentinel-2 and SCL grids must agree across all dates in {folder}')
            for b in (4, 8):
                if src.count < b or not (src.descriptions[b-1] or '').startswith(f'B{b:02}'):
                    raise ValueError(f'Cannot verify B04 and B08 band order in {image}')
            red, nir = src.read((4, 8), out_dtype='float32', masked=True).filled(np.nan)
            classes = scl.read(1, masked=True).filled(0)
            footprint |= (classes > 0) & (classes <= 11)
            valid = (np.isin(classes, SCL_VALID_CLASSES) & np.isfinite(red) & np.isfinite(nir)
                     & (red < 60000) & (nir < 60000))
            delta = np.where(valid, (nir.astype(float) - red) / 10000, 0.)
            count += valid
            total += delta
            squares += delta ** 2
            np.maximum(peak, delta, out=peak, where=valid)
    if not count.any():
        raise ValueError(f'No usable optical observations by this stage in {folder}. Try a later stage.')
    row, col = np.nonzero(footprint)
    mean = total / count.clip(min=1)
    sd = np.sqrt((squares / count.clip(min=1) - mean**2).clip(min=0))
    features = np.column_stack([a[row, col] for a in (mean, sd, peak, count / len(images))])
    features[count[row, col] == 0] = np.nan
    return grid, row, col, features, len(images)


def load(raw, country, crop, target, stage, per_year):
    # Only read the selected crop's metadata. A second top-level extraction must not duplicate cases.
    roots = [root / country for root in (raw, raw / 'Raw') if (root / country).is_dir()]
    if len(roots) != 1:
        raise ValueError(f'Expected a single {country}/ under {raw} or {raw}/Raw. '
                         'Unzip the YieldSAT Flexible Format first. See docs/YIELDSAT.md.')
    entries = sorted(roots[0].glob(f'*_{crop}_*/metadata-*.json'))
    records = {}
    seen = set()
    for path in entries:
        m = json.loads(path.read_text(encoding='utf-8-sig'))
        year = int(m['year'])
        if m['crop'] != crop or not path.parent.name.endswith(f'_{crop}_{year}'):
            raise ValueError(f'Inconsistent year or crop in {path}')
        if path.parent in seen:
            raise ValueError(f'Multiple metadata files in {path.parent}')
        seen.add(path.parent)
        if year <= target:
            records.setdefault(year, []).append((path.parent, m))
    if target not in records or len(records) < 4:
        raise ValueError(f'Need {country} {crop} in {target} and at least three earlier years. '
                         f'Found {sorted(records)}. Check the country, crop and archive format.')
    scenes = []
    for year, rows in sorted(records.items()):
        used = 0
        for folder, m in rows:
            if per_year and used >= per_year:
                break
            sow, c = timing(folder, m, stage)
            if not c.eligible:
                print(f'  {folder.name} skipped ({c.reason})')
                continue
            image = optical(folder, sow, int(c.window_end_ms) // DAY_MS)
            scene = Scene(folder, year, int(c.decision_ms), int(c.label_ms), *image)
            if year < target:
                scene.truth = scene.read_yield()
            scenes.append(scene)
            used += 1
        print(f'{year}  {used} eligible field-seasons selected', flush=True)
    if not scenes or scenes[-1].year != target:
        raise ValueError('No eligible target fields. Check dates or choose another stage.')
    return scenes


def prepare(scenes, crop, stage):
    """Fit an illustrative pixel regression on earlier years only. Keep the first year for warm-up."""
    frames, features, fits = [], [], []
    years = sorted({s.year for s in scenes})
    for year in years[1:]:
        current = [s for s in scenes if s.year == year]
        cutoff = min(s.decision for s in current)
        hist = [s for s in scenes if s.year < year and max(s.label, s.decision) <= cutoff]
        if not hist:
            raise ValueError(f'No earlier labels available by the first {year} decision.')
        x = np.concatenate([s.features[:, 0] for s in hist])
        y = np.concatenate([s.truth for s in hist])
        ok = np.isfinite(x) & np.isfinite(y)
        if not ok.any():
            raise ValueError(f'No observed historical pixels overlap the optical data for {year}.')
        xm, ym = x[ok].mean(), y[ok].mean()
        dx = x[ok] - xm
        denom = dx @ dx
        slope = (dx @ (y[ok] - ym)) / denom if denom > 1e-12 else 0.
        fits.append(dict(year=year, cutoff_ms=cutoff, history=len(hist), last_label_ms=max(s.label for s in hist),
                         mean_x=float(xm), mean_y=float(ym), slope=float(slope)))
        for s in current:
            f = s.features
            affine = s.grid['transform']
            x0 = affine.c + affine.a * (s.col + .5) + affine.b * (s.row + .5)
            y0 = affine.f + affine.d * (s.col + .5) + affine.e * (s.row + .5)
            pred = ym + slope * (np.where(np.isfinite(f[:, 0]), f[:, 0], xm) - xm)
            frames.append(pd.DataFrame(dict(case_id=s.folder.name, field=s.folder.name, year=year, stage=stage,
                                            crop=crop, row=s.row, col=s.col, x=x0, y=y0, decision_ms=s.decision,
                                            label_ms=s.label, pred=pred,
                                            target=np.nan if year == years[-1] else s.truth)))
            features.append(f)
    if len(fits) < 3 or not any(s.year < years[-1] and s.year > years[0] and s.label <= fits[-1]['cutoff_ms']
                                for s in scenes):
        raise ValueError('Not enough eligible seasons for forward correction. Choose a later target or earlier stage.')
    return pd.concat(frames, ignore_index=True), np.vstack(features), fits


def write_outputs(folder, result, scenes, fits, evaluate):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    target = fits[-1]['year']
    query = result.pixels[result.pixels.year == target]
    names = ['pred_base', 'within_field', 'field_offset', 'pred_fieldwise', 's15']
    px = query[['case_id', 'row', 'col', *names]]
    if not np.isfinite(px[names[:-1]]).all().all():
        raise ValueError('Non-finite predictions. Check historical inputs.')
    if not np.isfinite(query.s15).all():
        raise ValueError('No target pixels have reference matches. Check historical dates and optical coverage.')
    summary = []
    for n, s in enumerate(s for s in scenes if s.year == target):
        group = px[px.case_id == s.folder.name]
        raster = np.full((len(names), s.grid['height'], s.grid['width']), np.nan, np.float32)
        raster[:, s.row, s.col] = group[names].to_numpy().T
        with rasterio.open(folder / f'map_{n+1}.tif', 'w', driver='GTiff', count=len(names), dtype='float32',
                           compress='deflate', nodata=np.nan, **s.grid) as dst:
            dst.write(raster)
            dst.descriptions = tuple(names)
        record = dict(map=f'map_{n+1}.tif', case_id=s.folder.name, decision_ms=s.decision, dates=s.dates,
                      pixels=len(group), pixels_with_optical=int(np.isfinite(s.features[:, 0]).sum()))
        if evaluate:
            y = s.read_yield()
            record['measured_pixels'] = int(np.isfinite(y).sum())
            for col in ('pred_base', 'pred_fieldwise'):
                record['rmse_' + col] = float(np.sqrt(np.nanmean((group[col].to_numpy() - y) ** 2)))
        summary.append(record)
        if n == 0:
            from matplotlib.ticker import MaxNLocator
            fig, axes = plt.subplots(1, 3, figsize=(11, 4.8), layout='constrained')
            lo, hi = np.nanpercentile(raster[[0, 3]], [1, 99])
            lim = max(.001, np.nanpercentile(np.abs(raster[4]), 99))
            beta = result.choices[target]['beta']
            offset = group.field_offset.iloc[0]
            status = 'not applied' if beta == 0 else f'weight {beta:g}'
            titles = ['Base prediction', f'RPT proposal ({status})', f'Corrected (offset {offset:+.2f} t/ha)']
            for ax, i, title in zip(axes, [0, 4, 3], titles):
                colors = ('RdBu', -lim, lim) if i == 4 else ('viridis', lo, hi)
                im = ax.imshow(raster[i], cmap=colors[0], vmin=colors[1], vmax=colors[2], interpolation='nearest')
                ax.set_title(title)
                ax.axis('off')
                fig.colorbar(im, ax=ax, orientation='horizontal', fraction=.06, label='t/ha',
                             ticks=MaxNLocator(nbins=4))
            fig.suptitle(f'YieldSAT  ·  {target}  ·  {query.stage.iloc[0]}   |   FieldWise introductory example')
            fig.savefig(folder / 'preview.png', dpi=140, bbox_inches='tight', pad_inches=.15)
            plt.close(fig)
    pd.DataFrame(summary).to_csv(folder / 'fields.csv', index=False)
    px.to_parquet(folder / 'predictions.parquet', index=False)
    refs = result.references.copy()
    for side in ('query', 'donor'):
        refs[side] = result.cases.case_id.to_numpy()[refs[side + '_row']]
    refs[['query', 'donor', 'weight']].to_csv(folder / 'references.csv', index=False)
    (folder / 'run.json').write_text(json.dumps(dict(example='YieldSAT Flexible Format, optical demo',
        stage=query.stage.iloc[0], selected=[s.folder.name for s in scenes],
        base=fits, choices=result.choices, evaluated=evaluate, target_pixels=len(px)), indent=2, allow_nan=False))
    print(f'{len(summary)} target fields, {len(px)} pixels. Forward-selected strengths: {result.choices[target]}')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--raw', type=Path, default=Path('/raw'))
    ap.add_argument('--out', type=Path, default=Path('/out'))
    ap.add_argument('--country', choices=['Germany', 'Argentina', 'Brazil', 'Uruguay'], default='Germany')
    ap.add_argument('--crop', choices=sorted(CROPS), default='wheat')
    ap.add_argument('--target', type=int, default=2020)
    ap.add_argument('--stage', choices=STAGES, default='tau3')
    ap.add_argument('--per-year', type=int, default=2, help='First N eligible records by folder name each year, 0 for all')
    ap.add_argument('--evaluate', action='store_true', help='Read target maps after prediction for local RMSE only')
    a = ap.parse_args()
    if a.per_year < 0:
        ap.error('--per-year must be nonnegative')
    if a.out.resolve().is_relative_to(a.raw.resolve()):
        ap.error('Keep output separate from the raw archive.')
    print(f'FieldWise introductory run | {a.country} {a.crop} | {a.target} {a.stage} | CPU')
    try:
        scenes = load(a.raw, a.country, a.crop, a.target, a.stage, a.per_year)
        pixels, emb, fits = prepare(scenes, a.crop, a.stage)
        print('Running FieldWise with historical labels and optical features...', flush=True)
        result = correct_pixels(pixels, emb, device='cpu')
        a.out.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=a.out) as tmp:
            write_outputs(Path(tmp), result, scenes, fits, a.evaluate)
            dst = a.out / f'{a.country}_{a.crop}_{a.target}_{a.stage}_{uuid4().hex[:8]}'
            Path(tmp).rename(dst)
        print(f'Results saved to {dst}')
    except (ValueError, OSError, KeyError, rasterio.errors.RasterioError) as error:
        ap.error(str(error))


if __name__ == '__main__':
    main()
