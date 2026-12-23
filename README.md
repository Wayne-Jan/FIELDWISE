<p align="center"><img src="docs/images/logo.png" alt="FieldWise" width="420"></p>

**FieldWise corrects pixel-level crop yield predictions for a new season before harvest—without retraining the base
model—using within-field residual patterns and field-wide offsets learned from earlier seasons whose harvest labels are
already available by the decision time.**

This repository provides (1) a direct Python API (`fieldwise.correct_pixels`) for applying FieldWise to **any
pixel-level dataset**, (2) the full Base training and Earth-observation pipeline (supporting both **truncated-season**
and **whole-season** training), and (3) the **explainability and decision-value diagnostics** (`fieldwise.explain`)
accompanying the FieldWise manuscript (in preparation).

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

*FieldWise workflow on an illustrative wheat field-season from YieldSAT (Miranda et al., 2026) at the third
in-season decision τ3 (Argentina, 2023-11-10, Transformer Base, truncated-season training). Clock icons mark
components fitted on earlier seasons.*

FieldWise adds two scale-separated corrections to any pixel-level Base prediction:
- a **within-field correction** β·S15, transferred from the residual maps of similar earlier fields via pixel-to-pixel
  matching and 15 m smoothing (residual pattern transfer, RPT), and
- a **field-wide offset** u, chosen by a shrinkage–reweighting decision layer from an environmental offset G, a linear
  calibration offset Cal (K in the equations) and residual readouts of four Earth-observation foundation models.

Every component is fitted only on earlier seasons whose harvest labels are already available by the decision time.

| Panel | Step | Code |
|---|---|---|
| A | Base model (Transformer or 3D-LSTM; truncated-season or whole-season training) and earlier-season residuals | `fieldwise/base/` (`truncation.py`, `train.py`) |
| B | Timing and label-availability schedule: observations end at the cutoff; earlier-season yield labels are assumed available 30 days after harvest | `fieldwise/schedule.py`, `fieldwise/selection.py` |
| C | Within-field correction (RPT): reference-field retrieval, learned pixel matching, 15 m smoothing (S15) | `fieldwise/retrieval.py`, `fieldwise/rpt.py` |
| D | Field-wide offset: environmental (G) and calibration (Cal) offsets, foundation-model readouts and shrinkage–reweighting decision layer | `environment.py`, `calibration.py`, `readout.py`, `decision.py` |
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
# (pass G=... and rhat=... to include environmental offsets and foundation-model readouts)
res = fieldwise.correct_pixels(pixels, emb, k=50, radius=15.0, device="cuda")

# Output DataFrame in the exact input row order with:
#   pred_base, s15, within_field, field_offset, pred_correction_only, pred_fieldwise
print(res.pixels[["case_id", "pred_base", "within_field", "field_offset", "pred_fieldwise"]].head())
print("Selected strengths per year:", res.choices)
```

> **Using the direct API**
> - By default, `correct_pixels` retrieves fields by mean embedding and runs RPT and affine calibration.
>   Without `rhat`, `pred_fieldwise` equals `pred_correction_only` and retains the proposed offset.
>   The full tutorial uses optical, weather, soil and terrain descriptors and computes both `G` and `rhat`.
> - Run one crop per call. Pass actual `decision_ms` and `label_ms` whenever available.
>   Missing timestamp columns default to a midyear decision and year-end label availability.
>   [Retrieval](fieldwise/retrieval.py) uses earlier years with labels available by each decision.

## Explainability and decision diagnostics

`fieldwise/explain/` provides building blocks for the scale decomposition, explanation fidelity tests and
decision-value diagnostics accompanying the manuscript (descriptor matrices are supplied by the caller):

| Analysis | What it tests | Module / functions |
|---|---|---|
| Spatial-scale error layers & sequential increments | Additive decomposition of MSE into within-field, remaining between-field and group-shared bias layers; sequential and component contributions | `fieldwise/explain/errors.py` (`Layers`, `correction_states`, `correction_contributions`) |
| Spatial fidelity: edge contrast & slope | Boundary-distance contrast error (10–20 m vs. ≥ 40 m) and within-field response slope with cluster bootstrap | `fieldwise/explain/spatial.py` (`boundary_distance`, `edge_contrast`, `response_slope`, `cluster_weights`) |
| Within-field mechanism & reconstruction | Pixel-matching shuffle ablation, LEACE concept erasure with matched random controls, and ridge reconstruction from caller-supplied descriptors (R² and retained benefit) | `fieldwise/explain/spatial.py` (`shuffle_residuals`, `reconstruct_ridge`, `retained_benefit`), `fieldwise/explain/erasure.py` (`fit_erasers`, `leace`) |
| Direct field-mean correction | Direct application of field-mean residual estimates before the decision layer, predictive skill and supplementary readout increments | `fieldwise/explain/decisions.py` (`readout_skill`, `loss_change`), `fieldwise/explain/increments.py` (`fit_blocks`) |
| Field-specific residual pairing | Within-country–year–stage permutation of field-mean residual estimates to test own-field pairing value | `fieldwise/explain/decisions.py` (`permuted_readouts`, `permutation_groups`, `permutation_losses`) |
| Decision-layer accuracy & severe-harm risk | Revising the field-wide offset vs. *Correction only* (unrevised offset), severe-harm rate (> 1.1 × Base MSE) and fixed-fraction baselines | `fieldwise/explain/decisions.py` (`layer_offsets`, `fraction_losses`, `loss_change`) |
| Per-pixel attribution & supplementary erasure | Exact additive breakdown of served predictions and supplementary field-wide readout erasure | `fieldwise/explain/inference.py`, `fieldwise/explain/erasure.py` (`readout_erasure`) |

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
(2019/20–2025/26). It generates synthetic yields and holds out the last season for evaluation.
This example demonstrates the workflow. Reproducing the study requires the separate YieldSAT data.

The tutorial requires Docker, an NVIDIA GPU and the NVIDIA Container Toolkit. The three steps take about
3.5 minutes on one NVIDIA TITAN RTX.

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
$RUN python -m fieldwise.tutorial.infer --model /out/run/model --database /out/run/rpt_database --season /data/2025 --out /out/new
# 3. draw the maps
$RUN python docs/tutorial_figures.py --run /out/run --infer /out/new --season /data/2025 --stage tau2 --out /out/figures
```

![Example label-free inference output](docs/images/inference.png)

*An earlier tutorial run shows approximately 120 areas near Tainan. The quick start maps 10.*

Step 2 writes pixel and field predictions to `out/new/`. The quick start uses one seed and up to three
epochs for Base training. The study used five seeds and up to 55 epochs
(`--seeds 42 43 44 45 46 --epochs 55`). Pass your own pixel-level yield maps with `--labels my_yields.npz`.

**Upgrading from an earlier tutorial**

Retrieval now divides valid counts by all image slots or weather days from season start to each forecast
cutoff, including invalid observations. The same denominator applies to each interval within that window.

Rerun step 1 in a fresh output directory using the existing inputs. Use the `model/` and `rpt_database/` folders
from that run together in step 2. The [version check](docs/INPUTS.md#12-tutorial-files) rejects missing or
incompatible version metadata. It cannot verify that the two folders came from the same run.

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
3. **Encode** with the four foundation models in the encoding image, from the host; a GPU is recommended
   ([models](docs/FOUNDATION_MODELS.md)):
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
- **Foundation models:** please cite TESSERA (Feng et al., 2026), Galileo (Tseng et al., 2025), OlmoEarth (Herzog et al.,
  2026) and Presto (Tseng et al., 2023) when you use the encoders; each keeps its own licence
  ([versions and licences](docs/FOUNDATION_MODELS.md#versions-and-licences)).
- **Licences:** code MIT (`LICENSE`); demo inputs under their providers' terms (`NOTICE.md` in the package).

<details>
<summary>References</summary>

Feng, Z., Atzberger, C., Jaffer, S., Knezevic, J., Sormunen, S., Young, R., Lisaius, M.C., Immitzer, M., Jackson, T.,
Ball, J., Coomes, D.A., Madhavapeddy, A., Blake, A., Keshav, S., 2026. TESSERA: Temporal embeddings of surface spectra
for Earth representation and analysis. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern
Recognition (CVPR), pp. 34818-34831.

Herzog, H., Bastani, F., Zhang, Y., Tseng, G., Redmon, J., Sablon, H., Park, R., Morrison, J., Buraczynski, A.,
Farley, K., Hansen, J., Howe, A., Johnson, P.A., Otterlee, M., Schmitt, T., Pitelka, H., Daspit, S., Ratner, R.,
Wilhelm, C., Wood, S., Jacobi, M., Kerner, H., Shelhamer, E., Farhadi, A., Krishna, R., Beukema, P., 2026. OlmoEarth:
Stable latent image modeling for multimodal Earth observation. In: Proceedings of the IEEE/CVF Conference on Computer
Vision and Pattern Recognition (CVPR), pp. 34806-34817.

Miranda, M., Pathak, D., Helber, P., Bischke, B., Najjar, H., Mena, F., Sanchez, C., Pai, A., Arenas, D.,
Valdenegro-Toro, M., Charfuelan, M., Nuske, M., Dengel, A., 2026. YieldSAT: A multimodal benchmark dataset for
high-resolution crop yield prediction. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern
Recognition (CVPR), pp. 22920-22930.

Tseng, G., Cartuyvels, R., Zvonkov, I., Purohit, M., Rolnick, D., Kerner, H., 2023. Lightweight, pre-trained
transformers for remote sensing timeseries. In: NeurIPS 2023 Workshop on Tackling Climate Change with Machine Learning.
https://www.climatechange.ai/papers/neurips2023/58

Tseng, G., Fuller, A., Reil, M., Herzog, H., Beukema, P., Bastani, F., Green, J.R., Shelhamer, E., Kerner, H.,
Rolnick, D., 2025. Galileo: Learning global & local features of many remote sensing modalities. In: Proceedings of the
42nd International Conference on Machine Learning, PMLR 267, pp. 60280-60300.

</details>

## AI use

The code and documentation in this repository were written with the assistance of AI coding tools, Claude Code
(Anthropic) and Codex (OpenAI). The authors designed the method, reviewed and tested the code, and take
responsibility for its content.
