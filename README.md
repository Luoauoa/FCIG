# FCIG

Code for **Learning to Forecast on Convolution-Induced Geometry**.
FCIG learns convolutional coordinates for direct forecasting and uses an
auxiliary Koopman autoregressive regularizer (KAR) to constrain their temporal
evolution. Forecasts come from the prediction heads, not recursive application
of the Koopman matrix.

## Quick start

The verification environment uses Python 3.10.19 and PyTorch 2.10.0 with
CUDA 12.8 on RTX 4090.
Install the matching PyTorch wheel and the dependencies:

```bash
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

### Reproduce the main table

Download [FCIG_paper_checkpoints.zip](https://github.com/Luoauoa/FCIG/releases/download/v1.0.0/FCIG_paper_checkpoints.zip) and extract it into this directory.
Then run one dataset or the full FCIG column of Table 1:

```bash
bash scripts/reproduce.sh traffic
bash scripts/reproduce.sh all
```

The script uses the original seed-2021 checkpoints and evaluates horizons
96, 192, 336, and 720. It prints the average MSE and MAE, writes `table1.csv`
under `outputs/paper/`, and checks the scores against the paper. Missing CSVs
are downloaded from the [THUML benchmark release](https://huggingface.co/datasets/thuml/Time-Series-Library/tree/2b66e59ee19dac8f6f19fb5d4997f289fdfea357)
and verified by SHA-256. If you already have the benchmark CSVs, set
`DATA_ROOT=/path/to/dataset` or place them in the default `../dataset` directory:

```text
dataset/
  ETT-small/ETTh1.csv, ETTh2.csv, ETTm1.csv, ETTm2.csv
  weather/weather.csv
  electricity/electricity.csv
  traffic/traffic.csv
```

### Train from scratch

Each dataset has a Bash script with the paper's model and training parameters.
For example, run all four Traffic horizons with:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/traffic.sh
```

Use `run.py` for a single horizon. The output directory contains the resolved
configuration, log, training history, best EMA checkpoint, and test metrics.
Prediction arrays and plots are optional (`--save-arrays`, `--plot`).
Evaluate the saved checkpoint and compute the coordinate geometry metrics
using the same training output directory:

```bash
CUDA_VISIBLE_DEVICES=0 python run.py \
  --config configs/etth1.json --horizon 96 --seed 2021 \
  --data-root ../dataset --output-dir outputs/train/etth1/96 \
  --mode eval --geometry
```

Evaluation loads `checkpoint.pth` from the training directory and stores its
configuration, metrics, log, and optional plots under `eval/`. Repeated
evaluations get separate `eval-*/` folders. Use `--checkpoint PATH` to evaluate
another checkpoint with its matching configuration.
`--resolve-only` displays settings without loading data;
`--cpu` and `--no-compile` are available for debugging.

## Coordinate visualization

Download [FCIG_analysis_checkpoints.zip](https://github.com/Luoauoa/FCIG/releases/download/v1.0.0/FCIG_analysis_checkpoints.zip) and extract both checkpoint archives into the repository. With the benchmark data in place, run:

```bash
bash scripts/visualize.sh main   # ETTh1, Weather and the Lorenz63 rollout
bash scripts/visualize.sh all    # also the appendix coordinates and training comparisons
```

This writes the PCA, coordinate traces, spectra and comparison PDFs to
`outputs/coordinates/`. The synthetic datasets are generated automatically.
To inspect another checkpoint or variable:

```bash
python3 analysis/coordinates.py --config configs/etth1.json --horizon 96 \
  --checkpoint checkpoints/paper/etth1/96.pth --variate MUFL \
  --output outputs/coordinates/etth1_mufl
```

The figures use eight evenly spaced test windows, a width-five moving average
for real-data coordinate plots, and median normalized spectra. No large
latent arrays are saved. `scripts/learning_dynamics.sh` additionally trains
the Traffic snapshot and alternating-update comparisons from scratch.

## Main ablations

Each dataset uses its benchmark configuration. The three variants differ only
in the KAR weight and, for `no_dyn`, the temporal kernel sizes and dilation:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/ablation.sh etth1
# A short, single-horizon example:
SEEDS=2021 HORIZONS=96 bash scripts/ablation.sh weather
python3 analysis/ablations.py --results outputs/ablation
```

By default, the script trains all four horizons with seeds 2020, 2021 and 2022.
It computes MSE, MAE, KNN-FC and LTC automatically and saves no forecast arrays.
Use `bash scripts/ablation.sh all` for the complete eight-dataset comparison,
or set `VARIANTS`, `SEEDS` and `HORIZONS` for a subset. Use `eval` as the second
argument to evaluate saved checkpoints without retraining.

To redraw the original ablation figures and KAR sensitivity from their archived
numerical records, without retraining:

```bash
python3 analysis/ablations.py
python3 analysis/kar_sweep.py
```

The sensitivity experiments can also be trained with
`bash scripts/kar_sweep.sh etth1` (or `weather`, `lorenz63`, `all`). Then use
`python3 analysis/kar_sweep.py --results outputs/kar_sweep` to plot the new results.

## Model and experiments

The model is in [models/FCIG.py](models/FCIG.py); training and evaluation are
in [exp/exp_main.py](exp/exp_main.py). Each dataset JSON combines `common`
settings with horizon-specific overrides. The seven main configurations cover
ETTh1, ETTh2, ETTm1, ETTm2, Weather, Electricity, and Traffic at horizons
96/192/336/720. `configs/edm/` contains the separate DeepEDM comparison protocol
with horizons 48/96/144/192 and history length twice the horizon.

One shared implementation preserves the dataset-specific encoder, head, and
normalization choices through explicit settings. Channel LayerNorm and
window GroupNorm have different effects; retaining both preserves the
original configurations without assuming that one is best for every dataset.
The MidBlock convolution has dilation **1**. See the
[configuration notes](configs/README.md) for the component mapping.

The main training protocol retains shuffled, drop-last validation batches,
CUDA BF16 training, FP32 evaluation, and EMA checkpoint selection by validation
MAE. These details matter when comparing reruns. Geometry evaluation is
opt-in and uses the existing KNN-FC/LTC protocol.

See [reproduction records](paper/README.md) for the archived metrics and figure protocols.

The blockwise direct-output backbone follows [ReNF](https://github.com/Luoauoa/ReNF). The coordinate encoders,
KAR and forecasting blocks are kept together in the shared model file.
The benchmark utilities draw on [Time-Series-Library](https://github.com/thuml/Time-Series-Library),
with time features derived from [GluonTS](https://github.com/awslabs/gluonts)
and normalization adapted from [RevIN](https://github.com/ts-kim/RevIN).
Their license texts are in [licenses/](licenses/).

## Reproducibility

All 28 main benchmark checkpoints reproduce the archived MSE/MAE within
`1e-5`. The release also includes the coordinate visualizations, core ablation
recipes, and sensitivity analysis. The DeepEDM comparison configurations are
available in `configs/edm/`; the checkpoint verification covers the main LTSF
benchmark.
