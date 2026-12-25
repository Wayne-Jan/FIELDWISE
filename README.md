<p align="center"><img src="docs/images/logo.png" alt="FieldWise" width="420"></p>

**FieldWise uses errors from earlier seasons to correct an existing yield forecast before harvest.**
The base model stays fixed during correction. Historical yield maps supply both the spatial patterns of past errors
and information about field-wide bias.

**v8.2 uses one frozen encoder, TESSERA v2 Nano.** Pixel embeddings retain their locations for residual pattern
transfer (RPT). A separate ridge regression uses field means of those same embeddings and their changes over time
to estimate the field-mean residual. The encoder runs on observations available at each forecast date.

**Looking for the study data?** [Request YieldSAT from DFKI](https://forms.office.com/e/VzgL85A3x8)
or visit the [official YieldSAT project](https://yieldsat.github.io/) and select **Dataset**.
Choose **Flexible Format** for the original per-field files.

| What you have | Where to start |
|---|---|
| YieldSAT Flexible Format | [Unzip and run a local CPU example](docs/YIELDSAT.md) using your own copy of the data |
| No YieldSAT access | [Try the full training and inference tutorial](#quick-start-end-to-end-tutorial) with public satellite data and synthetic yields |
| Pixel predictions and features | [Run the Python API](docs/INPUTS.md) on your own fields |

![Example of FieldWise two-scale correction](docs/images/figure1.png)

*Two-scale correction of a wheat yield map from Argentina (2023, τ2). The base forecast uses satellite and weather
observations up to the cutoff. Reference fields contribute residuals once their yield maps become available.*

## How it works

![FieldWise workflow diagram](docs/images/figure4.png)

*Argentine maize, 15 January 2022 (τ3). The Base forecast averages five 3D-LSTM runs. Each pixel receives
a local adjustment from earlier fields and the same revised field-wide offset. The clock marks historical inputs
and fitted components.*

| Prediction | Calculation | Use |
|---|---|---|
| `base` | Original forecast | Reference for all comparisons |
| `rpt_only` | Base + β·S15 | Change the spatial pattern using matched historical residuals |
| `correction_only` | RPT only + c | Inspect the proposed offset before revision |
| `fieldwise` | RPT only + u | Apply the revised offset to every mapped pixel |

In panel D, the environmental and calibration terms give a proposal of −2.830 t/ha. The TESSERA readout estimates
a residual of −1.124 t/ha. Shrinkage gives −1.124 and reweighting selects 0·G + 0.5·K = −1.370 t/ha.
The weights selected on earlier years (0.9 and 0.1 here) give an applied offset of −1.149 t/ha.
If no readout can be fitted, FieldWise keeps the proposal. All fits use labels available by the forecast cutoff.

| Panel | Step | Code |
|---|---|---|
| A | Base model (Transformer or 3D-LSTM; truncated-season or whole-season training) and earlier-season residuals | `fieldwise/base/` (`truncation.py`, `train.py`) |
| B | Timing and label-availability schedule: observations end at the cutoff; earlier-season yield labels are assumed available 30 days after harvest | `fieldwise/schedule.py`, `fieldwise/selection.py` |
| C | Within-field correction (RPT): reference-field retrieval, learned pixel matching, 15 m smoothing (S15) | `fieldwise/retrieval.py`, `fieldwise/rpt.py` |
| D | Field-wide offset: environmental (G) and calibration (Cal) offsets, TESSERA readout and offset revision | `environment.py`, `calibration.py`, `readout.py`, `decision.py` |
| E | Final pixel-level prediction: `Base + β·S15 + u` (vs. `Correction only = Base + β·S15 + c`, the unrevised field-wide offset; distinct from RPT only, `Base + β·S15`) | `fieldwise/pipeline.py`, `fieldwise/tutorial/infer.py` |

## Use directly with your own pixel-level data

If you already have pixel-level predictions from your own Base model, historical pixel-level yield maps, and pixel-level
remote-sensing features or foundation-model embeddings, you can run FieldWise directly—no Earth Engine download or Base
retraining required:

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
>   Missing timestamp columns default to a midyear decision and year-end label availability.
>   [Retrieval](fieldwise/retrieval.py) uses earlier years with labels available by each decision.

## Explainability and decision diagnostics

The [diagnostic modules](fieldwise/explain/) separate changes in the spatial pattern from changes in the field
mean. They also support checks on which historical information contributes to a correction.

| Question | Code |
|---|---|
| How did each scale affect error? | [Error decomposition](fieldwise/explain/errors.py) |
| Which information matters for pixel matching? | [Spatial controls and reconstruction](fieldwise/explain/spatial.py) and [concept erasure](fieldwise/explain/erasure.py) with caller-supplied descriptors |
| How did the field-wide offset change? | [Readout and offset contributions](fieldwise/explain/inference.py) and [risk diagnostics](fieldwise/explain/decisions.py) |

## Quick start with YieldSAT (introductory example)

Extract the **Flexible Format** archive into `Raw/` in this repository, so that `Raw/Germany/` contains the
field-season folders. With Docker Compose, run the following command from the repository root.

```bash
docker compose -f compose.yieldsat.yaml run --rm --build yieldsat
```

Open `preview.png` inside the new folder under `out/yieldsat/`. The example runs the FieldWise pixel API with
a simple optical baseline and earlier yield maps. It requires no GPU or Earth Engine account. Reproducing the
paper requires additional observations, model weights and training. See the [input layout, outputs and limits](docs/YIELDSAT.md).

## Quick start (end-to-end tutorial)

The tutorial uses public Earth observation data for 10 areas near Tainan, Taiwan, over seven seasons
(2019/20–2025/26). The folders use sowing years. Folder `2025` contains the 2025/26 season, so the target **harvest** year is `2026`.
The target inputs supply the forecast windows. Its synthetic yields are masked before fitting and used only for evaluation.
This example demonstrates the workflow. Reproducing the study requires the separate YieldSAT data.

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

![Example label-free inference output](docs/images/inference.png)

*Tainan, τ2. The selected field-wide offset was zero in this run, so RPT only and FieldWise coincide.
The second map shows the local adjustment in t/ha. The last map shows the synthetic yields withheld for evaluation.*

Step 2 writes predictions to `out/new/`. The optional `--check` compares them with the saved forecasts after inference.
The quick start uses the Transformer with one seed and up to three
epochs for Base training. The study used five seeds and up to 55 epochs
(`--seeds 42 43 44 45 46 --epochs 55`). Pass your own pixel-level yield maps with `--labels my_yields.npz`.

**Upgrading from an earlier tutorial**

The existing demo archive works unchanged. The reader selects `tessera_nano` by name, validates the checkpoint
and ignores other encoders in legacy caches. Refit in a **fresh** output directory. Use the model and RPT database
from the same run. Older fitted artifacts lack the single-encoder metadata. The [input guide](docs/INPUTS.md#12-tutorial-files)
describes the checks. Retrieval ratios still use only the season through the forecast cutoff.

## Build your own region from Earth Engine

One folder per season, oldest first. Build the collection and encoding images, then open the collection image with your
[Earth Engine](https://developers.google.com/earth-engine/guides/access) project:

```bash
docker build -f Dockerfile.collect -t fieldwise-collect .
docker build -f Dockerfile.encode -t fieldwise-encode .
export FIELDWISE_EE_PROJECT=<your project>     # after earthengine authenticate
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
  preparation; full citation will be added upon publication). To cite the software, see `CITATION.cff`.
- **Data:** the study uses [YieldSAT](https://yieldsat.github.io/) (Miranda et al., 2026).
  [Apply for access through the official request form](https://forms.office.com/e/VzgL85A3x8).
  DFKI manages access. Obtain the original field records and yield maps directly from the provider.
- **Encoder:** please cite TESSERA (Feng et al., 2026) and [TESSERA v2](https://doi.org/10.48550/arXiv.2607.03949). See [versions and licences](docs/FOUNDATION_MODELS.md#versions-and-licences).
- **Licences:** code MIT (`LICENSE`); demo inputs under their providers' terms (`NOTICE.md` in the package).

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
