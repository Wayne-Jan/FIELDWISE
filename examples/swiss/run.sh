#!/bin/sh
# CPU by default. PyTorch selects CUDA when the container has a GPU.
set -eu
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4} OPENBLAS_NUM_THREADS=2
if [ -d /out/run/model ] || [ -d /out/run/rpt_database ]; then
  echo 'Choose a fresh output directory, e.g. FIELDWISE_OUTPUT=./out/swiss-2, before fitting again.' >&2
  exit 1
fi
echo "Checking and unpacking Swiss observations and measured yields..."
(cd /demo && sha256sum -c SHA256SUMS)
python -c "import tarfile; tarfile.open('/demo/inputs.tar.xz').extractall('/tmp/swiss', filter='data')"
s=/tmp/swiss
echo "1/3  Fitting annual forecasts and both corrections. Holding out 2021 yields."
python -m fieldwise.tutorial.run --seasons "$s/2017" "$s/2018" "$s/2019" "$s/2020" "$s/2021" \
  --target 2021 --labels "$s/labels.npz" --out /out/run --strategy truncated --seeds 42 --epochs 3
echo "2/3  Forecasting 2021 from the saved model and historical references."
python -m fieldwise.tutorial.infer --model /out/run/model --database /out/run/rpt_database \
  --season "$s/2021" --out /out/new --check /out/run/pixels.parquet
echo "3/3  Comparing both corrections with the withheld yield maps."
python /demo/plot.py --run /out/run --infer /out/new --season "$s/2021" --out /out/figures
