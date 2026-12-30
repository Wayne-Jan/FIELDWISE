<p align="center"><img src="docs/images/logo.png" alt="FieldWise" width="420"></p>

<p align="center"><strong>Two-scale correction of in-season yield maps</strong></p>

<p align="center">
  <a href="#quick-start-end-to-end-tutorial">Run the Tainan demo</a> ·
  <a href="docs/YIELDSAT.md">YieldSAT example</a> ·
  <a href="#use-directly-with-your-own-pixel-level-data">Python API</a> ·
  <a href="#citation-data-and-licences">Citation</a>
</p>

FieldWise uses historical forecast errors to correct yield maps without retraining the base model.
The **within-field correction** helps locate low-yielding areas for scouting. A separate **field-wide offset**
adjusts mean yield to update the estimate of total production.

![Argentine wheat field before and after correction, with the yield map measured at harvest](docs/images/figure1.png)

*Wheat, Argentina, 2023.* FieldWise raised the predicted field mean but lowered the forecast at the marked
pixel. The local decrease in blue outweighed the field-wide increase in red. The harvest map later confirmed
low yield at that location.

## How it works

FieldWise compares forecasts from earlier seasons with the corresponding harvest maps.
The residual at each pixel is measured yield minus predicted yield.

- **Within-field correction.** Residual pattern transfer (RPT) matches pixels across fields and seasons
  using satellite time-series embeddings. It subtracts each reference field’s mean residual before combining
  the matched residuals. Each matched pixel contributes a signed amount in tonnes per hectare.
  These contributions sum exactly to the local correction.
- **Field-wide offset.** A single adjustment shifts the predicted field mean without changing the ranking
  of locations after RPT. This lets an agronomist use the same scouting priorities with or without the offset.

Both steps share one frozen [TESSERA v2 Nano encoder](docs/FOUNDATION_MODELS.md). RPT uses pixel embeddings.
The offset model uses field means of the uncentered embeddings and their changes over time.

<details>
<summary>See the workflow and a worked example of offset revision</summary>

![FieldWise workflow from observations through pixel matching and offset revision to the final map](docs/images/figure4.png)

*Maize, Argentina, 15 January 2022.* The base forecast averages five 3D-LSTM runs. In panel D, the
proposed offset of −2.830 t/ha is revised to −1.149 t/ha. This adjustment applies to every pixel.
Clock symbols mark information from earlier seasons.

| Prediction | Calculation | Use |
|---|---|---|
| `base` | Original forecast | Reference for all comparisons |
| `rpt_only` | Base + β·S15 | Change the spatial pattern using matched historical residuals |
| `correction_only` | RPT only + c | Inspect the proposed offset before revision |
| `fieldwise` | RPT only + u | Apply the revised offset to every mapped pixel |

The environmental and calibration terms give the proposal. The TESSERA readout estimates a residual of
−1.124 t/ha. Shrinkage gives −1.124 t/ha and reweighting gives −1.370 t/ha. Weights of 0.9 and 0.1,
selected on earlier years, combine them into the applied offset. If no readout can be fitted, FieldWise
keeps the proposal.

| Panel | Implementation |
|---|---|
| A | [Base model training](fieldwise/base/) and [historical residuals](fieldwise/bank.py) |
| B | [Forecast schedule](fieldwise/schedule.py) and [label availability](fieldwise/selection.py) |
| C | [Reference field selection](fieldwise/retrieval.py), [pixel matching and 15 m smoothing](fieldwise/rpt.py) |
| D | [Environment](fieldwise/environment.py), [calibration](fieldwise/calibration.py), [TESSERA readout](fieldwise/readout.py) and [offset revision](fieldwise/decision.py) |
| E | [Pixel predictions](fieldwise/pipeline.py) and [inference on a new season](fieldwise/tutorial/infer.py) |

</details>

## Quick start (end-to-end tutorial)

**No YieldSAT access or Earth Engine account is needed.** This example uses public Earth observation data
and **synthetic yields** for ten areas near Tainan, Taiwan. It fits the models on earlier seasons, then
forecasts the 2025/26 season without using its yields. The withheld yields are used only for evaluation.

![Tainan tutorial output with base predictions, local corrections, corrected predictions and synthetic yields](docs/images/inference.png)

*Expected output in `out/figures/inference.png`.* The second map shows the local adjustment in t/ha.
The field-wide offset was zero in this run, so the RPT and FieldWise maps coincide.

The [demo archive](https://github.com/Wayne-Jan/FIELDWISE/releases/tag/demo-data-v1) includes precomputed
embeddings for seven seasons. Folders use sowing years, so folder `2025` corresponds to harvest year `2026`.

The commands below use Docker with an NVIDIA GPU and the NVIDIA Container Toolkit. On CPU,
omit `--gpus all` and pass `--device cpu` to both tutorial commands. Full RPT training can take considerably
longer on CPU. The [YieldSAT starter](docs/YIELDSAT.md) is a smaller CPU example.

```bash
git clone https://github.com/Wayne-Jan/FIELDWISE.git && cd FIELDWISE
docker build -t fieldwise .
docker run --rm --init fieldwise python -m unittest discover -s tests     # unit, pipeline and leakage tests

# demo inputs, 44 MB
curl -LO https://github.com/Wayne-Jan/FIELDWISE/releases/download/demo-data-v1/fieldwise_tainan_demo_v1.tar.gz
tar -xzf fieldwise_tainan_demo_v1.tar.gz
mkdir -p out

RUN="docker run --rm --init --gpus all -v $PWD/fieldwise_tainan_demo_v1:/data:ro -v $PWD/out:/out fieldwise"
SEASONS="/data/2019 /data/2020 /data/2021 /data/2022 /data/2023 /data/2024 /data/2025"

# 1. fit: Base (--strategy truncated by default; or whole), RPT database and corrections
$RUN python -m fieldwise.tutorial.run --seasons $SEASONS --target 2026 --out /out/run --strategy truncated --seeds 42 --epochs 3
# 2. serve the new season from the saved model and database, without its yields and without refitting
$RUN python -m fieldwise.tutorial.infer --model /out/run/model --database /out/run/rpt_database --season /data/2025 --out /out/new --check /out/run/pixels.parquet
# 3. draw the maps
$RUN python docs/tutorial_figures.py --run /out/run --infer /out/new --season /data/2025 --stage tau2 --out /out/figures
```

Step 2 writes predictions to `out/new/`. The optional `--check` compares them with the saved forecasts after inference.
The quick start uses the Transformer with one seed and up to three
epochs for Base training. The study used five seeds and up to 55 epochs
(`--seeds 42 43 44 45 46 --epochs 55`). Pass your own pixel-level yield maps with `--labels my_yields.npz`.

<details>
<summary>Upgrading from an earlier tutorial</summary>

The existing demo archive works unchanged. The reader selects `tessera_nano` by name, validates the checkpoint
and ignores other encoders in legacy caches. Refit in a **fresh** output directory. Use the model and RPT database
from the same run. Older fitted artifacts lack the single-encoder metadata. The [input guide](docs/INPUTS.md#12-tutorial-files)
describes the checks. Retrieval ratios still use only the season through the forecast cutoff.

</details>

## Quick start with YieldSAT (introductory example)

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

## Build your own region from Earth Engine

One folder per season, oldest first. Build the collection and encoding images, then open the collection image with your
[Earth Engine](https://developers.google.com/earth-engine/guides/access) project:

```bash
docker build -f Dockerfile.collect -t fieldwise-collect .
docker build -f Dockerfile.encode -t fieldwise-encode .
export FIELDWISE_EE_PROJECT="your-project-id"     # after earthengine authenticate
docker run --rm --init -it -e FIELDWISE_EE_PROJECT -e PYTHONPATH=/workspace/FIELDWISE \
  -v ~/.config/earthengine:/root/.config/earthengine:ro -v $PWD/work:/work -w /work fieldwise-collect bash
```

1. **Fields and dates.** Your field boundaries and season dates ([format](docs/INPUTS.md#12-tutorial-files)), or, as in
   the Tainan demo, areas and season dates estimated from Sentinel-2 NDVI:
   ```bash
   python -m fieldwise.collect.extract_s2_season raw/s2_season <x0> <y1> <w> <h> <Y>-02-01 <Y+1>-08-01
   python -m fieldwise.collect.season_proxies raw/s2_season <parcels.gpkg> <Y> <cx> <cy> 10 3000 fields
   ```
2. **Collect** the public products of sowing year `Y` ([products](docs/DATA_COLLECTION.md)):
   ```bash
   python -m fieldwise.collect.init_fields fields <season>/collect <Y>
   for step in base soil terrain build-base lst build-environment fm rtc-pre rtc; do
     python -m fieldwise.collect $step --root <season>/collect --config <season>/collect/collection.json
   done
   ```
3. **Encode** with TESSERA v2 Nano from the host. A GPU is recommended
   ([TESSERA](docs/FOUNDATION_MODELS.md)):
   ```bash
   docker run --rm --init --gpus all -v $PWD/work/<season>:/season fieldwise-encode \
     python -m fieldwise.collect.encode /season/collect /opt/fm/paths.json /season/encode
   ```
4. **Fit and serve** as in the quick start. Pass your pixel-level yield maps with `--labels`; without them the tutorial
   generates synthetic yields. `tests/test_leakage.py` checks that the new season's yields never enter a fit.

Table formats and the timing rules that keep every fit to information available at the decision:
[docs/INPUTS.md](docs/INPUTS.md).

## Citation, data and licences

- **Paper:** *FieldWise: Two-scale correction of in-season yield maps using historical forecast errors* (manuscript in
  preparation). To cite the software, see [`CITATION.cff`](CITATION.cff).
- **Data:** the study uses [YieldSAT](https://yieldsat.github.io/) (Miranda et al., 2026).
  [Apply for access through the official request form](https://forms.office.com/e/VzgL85A3x8).
  DFKI manages access. Obtain the original field records and yield maps directly from the provider.
- **Encoder:** please cite TESSERA (Feng et al., 2026) and [TESSERA v2](https://doi.org/10.48550/arXiv.2607.03949). See [versions and licences](docs/FOUNDATION_MODELS.md#versions-and-licences).
- **Licences:** The code is available under the [MIT license](LICENSE). The demo inputs retain their providers’ terms (see `NOTICE.md` in the archive).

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
