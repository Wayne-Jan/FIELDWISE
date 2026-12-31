<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo-on-white.svg">
    <img src="docs/images/logo.png" width="238" alt="FieldWise">
  </picture>
</p>

<p align="center"><strong>Two-scale correction of in-season yield maps</strong></p>

<p align="center">
  <a href="https://try.fieldwise.science/workspace/?lang=en">Demo</a> &nbsp; · &nbsp;
  <a href="#quick-start-swiss-winter-wheat">Quick start</a> &nbsp; · &nbsp;
  <a href="#how-it-works">Python</a> &nbsp; · &nbsp;
  <a href="#scouting-without-local-yield-records">Scouting</a>
</p>

<p align="center">
  <a href="https://try.fieldwise.science/workspace/?lang=en#argentina-fifty">
    <picture>
      <source media="(max-width: 610px)" srcset="docs/images/argentina-mobile.gif">
      <img width="100%" src="docs/images/argentina.gif" alt="Maize in Argentina. The forecast falls at A and rises at B before a uniform offset lowers both by 0.53 t/ha.">
    </picture>
  </a>
</p>

**Argentina · Maize** &nbsp; The forecasts at A and B differed by just 0.02 t/ha. Why did one fall and the other rise? [Trace the corrections back to 50 fields →](https://try.fieldwise.science/workspace/?lang=en#argentina-fifty)

<a id="quick-start-end-to-end-tutorial"></a>

## Quick start: Swiss winter wheat

Run FieldWise on 19 field-seasons from a single Swiss farm. The repository includes measured yields,
environmental observations and TESSERA embeddings. **No YieldSAT access, Earth Engine account or GPU is required.**

Run this command from the repository root with Docker Compose.

```bash
docker compose -f compose.swiss.yaml run --rm --build swiss
```

Open **`out/swiss/figures/inference.png`** to compare the forecasts with the harvest map.
The [Swiss tutorial](examples/swiss/README.md) covers all six forecasts and the held-out 2021 yields.

The first build downloads dependencies. The example then runs offline. Allow about 17 minutes on a
desktop CPU and 12 GiB of Docker memory. Use a fresh output folder for each run.

[GPU instructions](examples/swiss/README.md#optional-nvidia-gpu) · [YieldSAT](docs/YIELDSAT.md)

## How it works

FieldWise corrects a fitted model’s forecasts without changing its parameters.
The two steps below reproduce the Quick Start predictions from the saved outputs.

1. **Within-field correction.** Residual pattern transfer (RPT) matches pixels across seasons using
   satellite time-series embeddings. It combines historical errors relative to each field’s mean error
   into a smoothed, zero-mean pattern `s15`, scaled by `beta`.
2. **Field-wide offset.** Adding `u` shifts the field mean while preserving the ranking of locations.

```python
import pandas as pd
from numpy.testing import assert_allclose

pixels = pd.read_parquet("out/swiss/new/pixels.parquet")
cases = pd.read_parquet("out/swiss/new/cases.parquet").set_index("case_id")
p = pixels.join(cases[["beta", "u"]], on="case_id")

# 1. Transfer the local pattern of historical forecast errors.
after_rpt = p.base + p.beta * p.s15

# 2. Apply one offset to every pixel in the field.
forecast = after_rpt + p.u

assert_allclose(after_rpt, p.rpt_only)
assert_allclose(forecast, p.fieldwise)
```

[Pixel matching](fieldwise/rpt.py) · [Offset revision](fieldwise/decision.py) · [Inference](fieldwise/tutorial/infer.py) · [Use your own data](#use-directly-with-your-own-pixel-level-data)

## Scouting without local yield records

**Switzerland · Winter wheat** &nbsp; With four hectares to inspect, where should scouting begin?
This 2020 demonstration draws on 42 German and 8 Argentine fields. The local Quick Start uses only Swiss data.

<p align="center">
  <a href="https://try.fieldwise.science/workspace/?lang=en#switzerland-task">
    <picture>
      <source media="(max-width: 610px)" srcset="docs/images/switzerland-mobile.gif">
      <img width="100%" src="docs/images/switzerland.gif" alt="Swiss winter wheat. At a fixed scouting area of 4 ha, coverage of the lowest-yielding fifth rises from 60.8% to 68.1%.">
    </picture>
  </a>
</p>

FieldWise redirected 0.9 ha of scouting and left the field mean unchanged. The same 4 ha covered
**68.1%** of the lowest-yielding fifth of this field, up from **60.8%**.
[Explore the scouting map →](https://try.fieldwise.science/workspace/?lang=en#switzerland-task)

## YieldSAT example

[Request YieldSAT from DFKI](https://forms.office.com/e/VzgL85A3x8) and choose **Flexible Format**.
The [CPU example](docs/YIELDSAT.md) uses German wheat fields and measured historical yields.
It runs locally with Docker Compose, without a GPU or an Earth Engine account.

Extract the **Flexible Format** archive into `Raw/` in this repository, so that `Raw/Germany/` contains the
field-season folders. With Docker Compose, run the following command from the repository root.

```bash
docker compose -f compose.yieldsat.yaml run --rm --build yieldsat
```

Open `preview.png` in the new folder under `out/yieldsat/`. This example uses a simple optical baseline.
Reproducing the manuscript results requires additional observations, model weights and training.

## Use directly with your own pixel-level data

If you already have forecasts, historical yield maps and aligned pixel features or embeddings, pass them
to [`fieldwise.correct_pixels`](fieldwise/pipeline.py). The [input guide](docs/INPUTS.md) describes the
tables and timing rules. The target season needs no yield observations.

```python
import pandas as pd
import numpy as np
import fieldwise

# pixels: one row per pixel with required columns:
#   case_id, year, field, stage, pred, target (target may be NaN for the unlabelled target year)
# optional columns:
#   gt_valid, decision_ms, label_ms, and pixel coordinates (lon, lat) or (x, y) for 15 m smoothing
pixels = pd.read_parquet("my_pixels.parquet")

# emb: [N_pixels, D] array aligned with pixels (foundation-model embeddings or pixel-level spectral/temporal features)
emb = np.load("my_pixel_embeddings.npy")

# Runs rolling temporal retrieval -> RPT -> calibration -> forward strength selection
# (pass G=... and rhat=... to include environmental offsets and the TESSERA readout)
res = fieldwise.correct_pixels(pixels, emb, k=50, radius=15.0, device="cuda")

# Output DataFrame in the exact input row order with:
#   pred_base, s15, within_field, field_offset, pred_rpt_only, pred_correction_only, pred_fieldwise
print(res.pixels[["case_id", "pred_base", "pred_rpt_only", "field_offset", "pred_fieldwise"]].head())
print("Selected strengths per year:", res.choices)
```

> **Using the direct API**
> - By default, `correct_pixels` retrieves fields by mean embedding and runs RPT and affine calibration.
>   Without `rhat`, `pred_fieldwise` equals `pred_correction_only` and retains the proposed offset.
>   The full tutorial uses optical, weather, soil and terrain descriptors and computes both `G` and `rhat`.
>   To supply your own estimates, pass `G` and `rhat` as mappings keyed by `case_id`, fitted on eligible history.
>   The first year supplies the reference bank and is excluded from selection of the revision weight.
> - Run one crop per call. Pass actual `decision_ms` and `label_ms` whenever available.
>   Otherwise the API approximates these dates using fixed offsets of 180 and 330 days from the start of each model year.
>   [Retrieval](fieldwise/retrieval.py) uses earlier years with labels available by each decision.

## Explainability and decision diagnostics

The [diagnostic modules](fieldwise/explain/) separate changes in the spatial pattern from changes in the field
mean. They also support checks on which historical information contributes to a correction.

| Question | Code |
|---|---|
| How did each scale affect error? | [Error decomposition](fieldwise/explain/errors.py) |
| Which information matters for pixel matching? | [Spatial controls and reconstruction](fieldwise/explain/spatial.py) and [concept erasure](fieldwise/explain/erasure.py) with caller-supplied descriptors |
| How did the field-wide offset change? | [Readout and offset contributions](fieldwise/explain/inference.py) and [risk diagnostics](fieldwise/explain/decisions.py) |

<a id="build-your-own-region-from-earth-engine"></a>

## Prepare inputs for your own fields with Earth Engine

Use this workflow to prepare data for a new region. The collector currently supports **maize only**
and assumes harvest in the year after sowing. The Swiss Quick Start includes all required data.

1. **Define the fields.** Map each field on a 10 m grid and supply its sowing and harvest dates.
   Keep one folder per season. See the [input formats](docs/INPUTS.md#12-tutorial-files).
2. **Collect observations.** FieldWise combines satellite imagery, weather, soil and terrain data from
   Google Earth Engine and [other public sources](docs/DATA_COLLECTION.md).
3. **Encode the imagery.** FieldWise uses [TESSERA v2 Nano](docs/FOUNDATION_MODELS.md) pixel embeddings
   to match locations and field-mean embeddings to revise the field-wide offset.

<details>
<summary>Docker commands for data collection and encoding</summary>

Authenticate with [Earth Engine](https://developers.google.com/earth-engine/guides/access) on the host.
From the repository root, build the images once.

```bash
docker build -t fieldwise .
docker build -f Dockerfile.collect -t fieldwise-collect .
docker build -f Dockerfile.encode -t fieldwise-encode .
```

Set `Y` to the sowing year. Place `FIELDS.json`, `FIELDS.parquet` and `PIXELS.parquet` in
`work/$Y/fields/`. Store the grid under `grid` in the JSON file and include each field centre's
`lon` and `lat` in `FIELDS.parquet` for weather sampling.

```bash
export FIELDWISE_EE_PROJECT="your-project-id"
Y=2020
docker run --rm --init -e FIELDWISE_EE_PROJECT -e Y="$Y" \
  -v "$HOME/.config/earthengine:/root/.config/earthengine:ro" \
  -v "$PWD/work/$Y:/season" fieldwise-collect bash -ec '
    python -m fieldwise.collect.init_fields /season/fields /season/collect "$Y"
    for step in base soil terrain build-base lst build-environment fm rtc-pre rtc; do
      python -m fieldwise.collect "$step" --root /season/collect --config /season/collect/collection.json
    done'
```

Encode the same season on an NVIDIA GPU. Repeat collection and encoding for each season.

```bash
docker run --rm --init --gpus all -v "$PWD/work/$Y:/season" fieldwise-encode \
  python -m fieldwise.collect.encode /season/collect /opt/fm/paths.json /season/encode
```

</details>

To [fit FieldWise](fieldwise/tutorial/run.py), list the season folders in chronological order with
`--seasons`. Set `--target` to the harvest year and pass [historical yield maps](docs/INPUTS.md#12-tutorial-files)
with `--labels`. For [inference](fieldwise/tutorial/infer.py), use the model and residual database from
the same run. The target season needs no measured yields.

## Citation, data and licenses

- **Paper:** *FieldWise: Two-scale correction of in-season yield maps using historical forecast errors* (manuscript in
  preparation). To cite the software, see [`CITATION.cff`](CITATION.cff).
- **Swiss tutorial:** adapted from [Perich et al. (2022), ETH Zurich](https://doi.org/10.3929/ethz-b-000581023)
  under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See the [data notice](examples/swiss/NOTICE.md).
- **Study data:** the study uses [YieldSAT](https://yieldsat.github.io/) (Miranda et al., 2026).
  [Apply for access through the official request form](https://forms.office.com/e/VzgL85A3x8).
  DFKI manages access. Obtain the original field records and yield maps directly from the provider.
- **Encoder:** please cite TESSERA (Feng et al., 2026) and [TESSERA v2](https://doi.org/10.48550/arXiv.2607.03949). See [versions and licenses](docs/FOUNDATION_MODELS.md#versions-and-licenses).
- **Licenses:** The code is available under the [MIT license](LICENSE). The [Swiss tutorial data](examples/swiss/NOTICE.md) are subject to the providers’ terms.

<details>
<summary>References</summary>

Feng, Z., Atzberger, C., Jaffer, S., Knezevic, J., Sormunen, S., Young, R., Lisaius, M.C., Immitzer, M., Jackson, T.,
Ball, J., Coomes, D.A., Madhavapeddy, A., Blake, A., Keshav, S., 2026. TESSERA: Temporal embeddings of surface spectra
for Earth representation and analysis. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern
Recognition (CVPR), pp. 34818-34831.

Miranda, M., Pathak, D., Helber, P., Bischke, B., Najjar, H., Mena, F., Sanchez, C., Pai, A., Arenas, D.,
Valdenegro-Toro, M., Charfuelan, M., Nuske, M., Dengel, A., 2026. YieldSAT: A multimodal benchmark dataset for
high-resolution crop yield prediction. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern
Recognition (CVPR), pp. 22920-22930.

</details>

## AI use

The code and documentation in this repository were written with the assistance of AI coding tools, Claude Code
(Anthropic) and Codex (OpenAI). The authors designed the method, reviewed and tested the code, and take
responsibility for its content.
