# Run FieldWise on your copy of YieldSAT

[Request access from DFKI](https://forms.office.com/e/VzgL85A3x8). The [YieldSAT project page](https://yieldsat.github.io/)
also links to the form under **Dataset**. Choose **Flexible Format**, which provides separate files for each field
and season. The 24-step ML-ready Xarray product has a different layout.

This CPU example reads the files directly, fits a simple yield predictor and passes its out-of-sample forecasts
to [`fieldwise.correct_pixels`](../fieldwise/pipeline.py). It uses actual historical yields. The [Swiss winter wheat Quick Start](../README.md#quick-start-swiss-winter-wheat)
uses measured yields without requiring YieldSAT. The [Tainan tutorial](TAINAN.md) uses synthetic yields.

## 1. Unpack the data

Clone the repository or download its source. Extract the archive to the **top-level** `Raw` directory in your
local copy of FIELDWISE. Keep the folder names supplied by DFKI. The default example needs the German wheat
files for 2016–2020. A single extra `Raw` wrapper is accepted.

```text
FIELDWISE/
  compose.yieldsat.yaml
  Raw/
    Germany/
      <field-season>/
        metadata-<field-season>.json
        weather/<field-season>.csv
        s2_images/S2_L2A_YYYYMMDD.tif
        scl_masks/S2_L2A_SCL_YYYYMMDD.tif
        yield_masks/mean_*.tif
```

If the data already live elsewhere, leave them in place. Set `YIELDSAT_RAW` to the directory containing
`Germany/` before running Docker Compose. For example, use `$env:YIELDSAT_RAW = 'D:/datasets/YieldSAT/Raw'`
in PowerShell or `export YIELDSAT_RAW=/data/YieldSAT/Raw` in Bash.

## 2. Run the example

Install Docker with Compose v2 or later. From the directory containing `compose.yieldsat.yaml`, run

```bash
docker compose -f compose.yieldsat.yaml run --rm --build yieldsat
```

The first build downloads Python and its dependencies. The example runs with networking disabled and reads
the archive through a read-only mount. Neither Earth Engine credentials nor a GPU are required. Keep the archive
and the outputs private. The outputs include field identifiers, coordinates and georeferenced predictions.
The default source and output directories are excluded from Git and the Docker build context.

The default run uses the first two eligible field-seasons in folder-name order in each year, a single crop
(wheat), and one stage (τ3). It uses 2016 to initialise the baseline, generates historical forecasts for
2017–2019 and predicts 2020. No target-year yield raster is required. To score predictions after fitting, run

```bash
docker compose -f compose.yieldsat.yaml run --rm yieldsat --evaluate
```

For a different slice, pass `--country`, `--crop`, `--target`, `--stage` and `--per-year`. For example,

```bash
docker compose -f compose.yieldsat.yaml run --rm yieldsat --country Germany --crop wheat --target 2021 --stage tau2 --per-year 3
```

Select one crop and a target with at least three earlier eligible years. Use `--per-year 0` to include all eligible
records in that slice. Larger runs can require substantial CPU time and memory because the pixel API compares
each query against pixels in up to 50 earlier fields. The default slice is an example, not a benchmark split.

## 3. Inspect the output

Each run creates its own folder under `out/yieldsat/`.

| File | How to read it |
|---|---|
| `preview.png` | First target field. The two outer maps share a yield scale. The centre shows the proposed spatial adjustment and whether it was applied. |
| `map_*.tif` | One georeferenced map per target. Bands 1–5 contain Base, applied spatial change, field offset, corrected prediction and unscaled RPT proposal (t/ha). Band 4 equals the sum of bands 1–3 up to rounding. |
| `fields.csv` | Field-to-map index, issue time in UTC milliseconds, observation counts and, with `--evaluate`, RMSE on measured pixels only. |
| `predictions.parquet` | Target predictions and corrections by field, row and column. |
| `references.csv` | Earlier fields retrieved for each query and their weights. |
| `run.json` | Selected fields, annual fitting cutoffs, linear coefficients and selected strengths. |

RPT transfers a spatial pattern of historical forecast errors. Earlier seasons determine how much of that
pattern to apply. When `beta` is zero the centre panel still shows the proposal, but only a field-wide offset
can change the final map. Both adjustments may be zero.

## What the example measures

- **Timing.** The [thermal clock](../fieldwise/schedule.py) uses the archive's daily `Temp_mean` in kelvin.
  Acquisition dates run from sowing through the requested threshold day. The forecast is issued six days after
  the window closes. Harvest dates determine retrospective eligibility and label availability (harvest plus
  30 days). Records with unusable sowing dates or ineligible stages are skipped with a reason.
- **Grid.** The example retains the Sentinel-2 footprint covered by scene classification values 1–11 at least
  once by the cutoff. A supplied image may extend outside the field. This footprint is independent of the
  pattern of yield measurements. Historical maps are aligned to the image grid with nearest-neighbour sampling.
- **Baseline.** For each year a linear regression with an intercept relates measured yield to the time mean of
  (B08 − B04) / 10,000 on valid observations (SCL 4, 5 or 7). Only earlier seasons with labels available by
  the earliest selected issue date that year enter the fit. Each measured pixel has equal weight.
- **Correction.** The pixel features are the mean, standard deviation and maximum of the band difference,
  plus the fraction of usable dates. Field averages guide retrieval. The direct API applies RPT with 15 m
  smoothing, affine calibration and forward strength selection. Pixels with no usable date receive the
  historical mean baseline and no spatial adjustment. The target yield raster is read only for optional scoring.

## Relation to the paper

The paper used separately collected data, Transformer and 3D-LSTM baselines, Sentinel-1 and Sentinel-2
embeddings from TESSERA Nano, environmental inputs and a TESSERA-based ridge readout. This example uses
the direct API without the environmental and readout branches. It omits the paper's cohort curation,
multi-stage fitting and seed ensembles. Its scores cannot be compared with the paper's reported results.
See [data collection](DATA_COLLECTION.md), [TESSERA](FOUNDATION_MODELS.md) and
[the full input specification](INPUTS.md) for the additional inputs.

If the command reports a missing mount, point `YIELDSAT_RAW` to an existing folder containing the country
folders. If the optical window is empty, verify that the paired images and SCL masks were extracted and
try a later stage. Incomplete archives and mismatched grids are reported explicitly.
