"""Compare the Swiss tutorial forecasts with harvest measurements after inference."""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

YIELD = LinearSegmentedColormap.from_list('yield', ['#f3f0b5', '#b9d66b', '#5ea83e', '#1f6b2a', '#0b3d1c'])
INK = '#143c33'


def load_outputs(run, infer, season):
    cases = pd.read_parquet(infer / 'cases.parquet').set_index('case_id')
    pixels = pd.read_parquet(infer / 'pixels.parquet')
    # Fit uses global pixel numbers, inference uses season-local numbers. Match by location.
    truth = pd.read_parquet(run / 'pixels.parquet', columns=['case_id', 'lon', 'lat', 'truth'])
    pixels = pixels.merge(truth, on=['case_id', 'lon', 'lat'], how='left', validate='one_to_one')
    if not np.isfinite(pixels[['truth', 'base', 'rpt_only', 'fieldwise']]).all().all():
        raise ValueError('Missing Swiss observations or predictions. Check the run and inference directories.')
    with np.load(season / 'collect/base_inputs/wheat_grid.npz') as grid:
        pixels['row'] = grid['row'][pixels.pixel]
        pixels['col'] = grid['col'][pixels.pixel]
    pixels['within'] = pixels.rpt_only - pixels.base
    pixels['offset'] = pixels.fieldwise - pixels.rpt_only
    by_case = pixels.groupby('case_id')
    means = by_case[['base', 'rpt_only', 'fieldwise', 'truth']].mean()
    summary = cases[['field_name', 'stage', 'decision_ms', 'c', 'u']].join(means)
    summary['date'] = pd.to_datetime(summary.pop('decision_ms'), unit='ms').dt.date
    summary['n_pixels'] = by_case.size()
    summary['min_within'] = by_case.within.min()
    summary['max_within'] = by_case.within.max()
    refs = pd.read_parquet(infer / 'references.parquet')
    summary['reference_count'] = refs.groupby('query').reference.nunique().reindex(summary.index, fill_value=0)
    if not np.allclose(summary.base, summary.rpt_only, rtol=0, atol=1e-5):
        raise ValueError('The within-field correction changed the field mean.')
    if not np.allclose(pixels.offset, pixels.case_id.map(cases.u), rtol=0, atol=1e-6):
        raise ValueError('The field-wide adjustment was not uniform.')
    return summary, pixels


def draw(s, p, out):
    # All four maps use the same physical units and colour scale.
    maps = [('base', 'Base forecast'), ('rpt_only', 'After RPT'), ('fieldwise', 'FieldWise'), ('truth', 'Measured yield')]
    values = p[[key for key, _ in maps]].to_numpy()
    lo, hi = np.floor(values.min()), np.ceil(values.max())
    rr = (p.row - p.row.min()).to_numpy(dtype=int) + 2
    cc = (p.col - p.col.min()).to_numpy(dtype=int) + 2
    fig, axes = plt.subplots(1, 4, figsize=(11, 4.2))
    fig.subplots_adjust(left=.035, right=.965, wspace=.14, top=.69, bottom=.30)
    fig.text(.04, .90, f'Winter wheat   /   {s.field_name}', color=INK, size=16, weight='bold')
    fig.text(.96, .91, f'Switzerland    ·    {s.date:%d %B %Y}    ·    {int(s.reference_count)} reference field-seasons',
             ha='right', size=10, color='#476159')
    for ax, (key, label) in zip(axes, maps):
        data = np.full((rr.max() + 3, cc.max() + 3), np.nan)
        data[rr, cc] = p[key]
        im = ax.imshow(data, cmap=YIELD, vmin=lo, vmax=hi, interpolation='nearest')
        ax.set_axis_off()
        x = (ax.get_position().x0 + ax.get_position().x1) / 2
        fig.text(x, .79, label, color=INK, ha='center', weight='bold', size=11)
        fig.text(x, .73, f'{s[key]:.2f} t/ha', color=INK, ha='center', size=10)
    fig.text(.5, .236, f'Within-field change    {s.min_within:+.2f} to {s.max_within:+.2f} t/ha'
             f'          |          Field-wide offset    {s.u:+.2f} t/ha at every pixel',
             color=INK, ha='center', size=10)
    cb = fig.colorbar(im, cax=fig.add_axes([.33, .15, .34, .024]), orientation='horizontal')
    cb.ax.tick_params(labelsize=8, length=2)
    cb.ax.text(1.055, .5, 't/ha', transform=cb.ax.transAxes, size=8, va='center')
    fig.text(.5, .028, 'Field means above each map     ·     Harvest data held out for evaluation     ·     '
             'Adapted from Perich et al. (2022), doi.org/10.3929/ethz-b-000581023, CC BY-NC 4.0',
             ha='center', color='#476159', size=7.5)
    for fmt in ('png', 'pdf', 'svg'):
        fig.savefig(out / f'inference.{fmt}', dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for flag in ('run', 'infer', 'season', 'out'):
        ap.add_argument('--' + flag, type=Path, required=True)
    ap.add_argument('--field', default='P21')
    ap.add_argument('--stage', default='tau2')
    a = ap.parse_args()
    summary, pixels = load_outputs(a.run, a.infer, a.season)
    match = summary[(summary.field_name == a.field) & (summary.stage == a.stage)]
    if len(match) != 1:
        ap.error('Choose P21 or P112 and tau1, tau2 or tau3.')
    case = match.index[0]
    sample = pixels[pixels.case_id == case]
    a.out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(a.out / 'summary.csv')
    sample.to_csv(a.out / 'inference.csv', index=False)
    draw(match.iloc[0], sample, a.out)
    manifest = dict(case_id=case, units='t/ha', source='https://doi.org/10.3929/ethz-b-000581023',
                    licence='CC BY-NC 4.0', inputs={k: str(v) for k, v in vars(a).items()})
    (a.out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(summary[['field_name', 'date', 'base', 'rpt_only', 'u', 'fieldwise', 'truth']].round(3).to_string(index=False))
    print(f'Open figures/inference.png for {case} and figures/summary.csv for all forecasts.')


if __name__ == '__main__':
    main()
