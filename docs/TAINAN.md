# Archived Tainan tutorial with synthetic yields

[Swiss winter wheat with measured yields](../README.md#quick-start-swiss-winter-wheat) · [FieldWise](../README.md)

> The Tainan input archive is no longer available for download. To run this example, place your existing copy of
> `fieldwise_tainan_demo_v1.tar.gz` in the repository root. For a complete example with downloadable inputs,
> use the [Swiss winter wheat Quick Start](../README.md#quick-start-swiss-winter-wheat).

This example uses **synthetic yields** and public Earth observations for ten areas near Tainan, Taiwan.
It uses maize settings. The crop in the images has not been verified. No YieldSAT access or Earth Engine
account is required. The tutorial fits the models on earlier seasons and holds out the synthetic
2025/26 yields for evaluation.

![Tainan tutorial output with base predictions, local corrections, corrected predictions and synthetic yields](images/inference.png)

*Expected output in `out/figures/inference.png`.* The second map shows the local adjustment in t/ha.
The field-wide offset was zero in this run, so the RPT and FieldWise maps coincide.

The original archive contains precomputed
embeddings for seven seasons. Folders use sowing years, so folder `2025` corresponds to harvest year `2026`.

Run the commands from the root of your FieldWise checkout. They use Docker with an NVIDIA GPU and the NVIDIA Container Toolkit. On CPU,
omit `--gpus all` and pass `--device cpu` to both tutorial commands. Full RPT training can take considerably
longer on CPU. The [YieldSAT starter](YIELDSAT.md) is a smaller CPU example.

```bash
docker build -t fieldwise .
docker run --rm --init fieldwise python -m unittest discover -s tests     # unit, pipeline and leakage tests

# Extract your local copy of the original inputs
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
The Tainan example uses the Transformer with one seed and up to three
epochs for Base training. The study used five seeds and up to 55 epochs
(`--seeds 42 43 44 45 46 --epochs 55`). Pass your own pixel-level yield maps with `--labels my_yields.npz`.

<details>
<summary>Upgrading from an earlier tutorial</summary>

The original input archive works unchanged. The reader selects `tessera_nano` by name, validates the checkpoint
and ignores other encoders in legacy caches. Refit in a **fresh** output directory. Use the model and RPT database
from the same run. Older fitted artifacts lack the single-encoder metadata. The [input guide](INPUTS.md#12-tutorial-files)
describes the checks. Retrieval ratios still use only the season through the forecast cutoff.

</details>
