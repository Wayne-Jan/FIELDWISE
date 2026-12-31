# Swiss winter wheat

Run a retrospective forecast for two fields on one Swiss farm. The [measured yields and field records](https://doi.org/10.3929/ethz-b-000581023)
come from Perich et al. (2022), ETH Zurich. Please read the [data notice](NOTICE.md) before use.
The Swiss data are for noncommercial use under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

## Run from the repository root

With Docker Compose on Linux, macOS or Windows in Linux container mode, run

```bash
docker compose -f compose.swiss.yaml run --rm --build swiss
```

The first build downloads Python packages. The container then runs offline. It checks
`inputs.tar.xz` against `SHA256SUMS`, unpacks it in temporary storage and saves results to
`out/swiss/`. Keep that folder to inspect the model. For a second run, set the
`FIELDWISE_OUTPUT` environment variable to a new directory before starting Compose.

On an Intel Xeon W-1250 with four CPU threads, the run took about 17 minutes after the build.
Docker used about 9 GiB of memory during training. We recommend allowing 12 GiB.
Fitting and evaluation took 16 min 45 s on that CPU and 1 min 35 s on an NVIDIA TITAN RTX.
These timings exclude the image build, input extraction, model reload and plotting.

### Optional NVIDIA GPU

With the NVIDIA Container Toolkit, run these commands from a Bash shell instead.
Use a separate output directory for the GPU results.

```bash
docker build -t fieldwise .
mkdir -p out/swiss-gpu
docker run --rm --init --network none --gpus all \
  -v "$PWD/examples/swiss:/demo:ro" -v "$PWD/out/swiss-gpu:/out" fieldwise sh /demo/run.sh
```

## What happens during a run?

1. **Fit annual forecasts.** The [run script](run.sh) supplies measured yields with `--labels`.
   The earliest fields train the first Transformer. Subsequent fits use only earlier seasons
   whose labels are available at the annual cutoff. Each prediction for a historical season
   is made before its yield enters the residual bank.
2. **Learn both corrections.** FieldWise retrieves reference fields and matches pixels using
   frozen TESSERA v2 Nano embeddings. It fits RPT, the environmental and calibration terms,
   the field-mean residual estimate and the offset revision rule using eligible history.
3. **Predict 2021 again.** A separate process reloads the model and historical bank and
   computes forecasts using the 2021 inputs without yield observations. After prediction,
   `--check` compares each output with the saved forecast at the same location.
4. **Compare with harvest.** [The plotting script](plot.py) joins the withheld measurements
   by field-season, forecast stage and pixel coordinates. It checks that RPT preserves the
   field mean and the final offset is uniform across the field.

The tutorial uses one seed (42) and up to three epochs per annual base model. The short run
demonstrates the correction method. Predictions and selected offsets can vary across devices.
The figure rounds all means and adjustments separately. The CSV files retain full precision.
For the study design and the separate YieldSAT example, see the [main README](../../README.md).

## Inspect the results

| File under `out/swiss/` | What to look for |
|---|---|
| `figures/inference.png` | Field P21 at the second forecast, shown on a common yield scale |
| `figures/summary.csv` | All six forecasts. Compare `base`, `rpt_only` and `fieldwise` means with `truth`. `c` is the proposed offset and `u` the applied offset. |
| `figures/inference.csv` | Individual pixels in the figure. `within` varies by pixel, while `offset` is constant. |
| `run/RUN.json` | Training times, RPT validation choice and correction strengths for each year |
| `new/references.parquet` | Historical field-season IDs and weights for each prediction |
| `new/INFER.json` | Number of cases, pixel predictions and maximum differences after reloading |
| `run/model/` and `run/rpt_database/` | Fitted model and historical reference bank for 2021 |

## Where the inputs come from

The archive contains 20,170 grid cells across 19 winter wheat field-seasons.
Folders are named by **harvest year**. Measurements are stored once per field-season
in `labels.npz`, in the same pixel order as the five season folders.

| Harvest year | Fields | Role |
|---|---:|---|
| 2017 | 2 | First training season |
| 2018 | 7 | First out-of-sample forecasts |
| 2019 | 4 | Additional forecast and harvest pairs |
| 2020 | 4 | Last season available for fitting |
| 2021 | 2 | Held-out P21 and P112, each forecast at three stages |

Each year contains prepared `collect/` and `encode/` inputs. These include Sentinel-2 time
series, weather, land surface temperature, soil, terrain, and precomputed TESSERA embeddings
from Sentinel-2 and Sentinel-1 RTC. No fitted yield models are included.
The Quick Start uses these inputs directly, so you can skip the Earth Engine collector.

The field footprints come from locations on the harvest maps. Harvest dates use the last day
in each field's weather file as a proxy. For the two 2021 fields, only the first three wheat
thresholds produced eligible forecasts before that date. This example tests the workflow
within one farm. It does not establish performance on new farms.

[Input formats and timing](../../docs/INPUTS.md#12-tutorial-files) · [Tainan synthetic example](../../docs/TAINAN.md)
