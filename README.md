# FCIG: Learning to Forecast on Convolution-Induced Geometry

Official implementation of FCIG. We learn convolutional delay coordinates for direct forecasting, with Koopman autoregressive regularization (KAR) encouraging structured temporal evolution. The learned coordinates can be examined through linear projections on phase-space geometry and frequency analysis.

## Installation

Tested with Python 3.10, PyTorch 2.10 and CUDA 12.8.

```bash
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Use the [benchmark datasets](https://huggingface.co/datasets/thuml/Time-Series-Library/tree/2b66e59ee19dac8f6f19fb5d4997f289fdfea357) in `../dataset/` (subdirectories `ETT-small`, `weather`, `electricity`, and `traffic`), or set `DATA_ROOT` for the Bash scripts (`--data-root` for `run.py`).

## Forecasting

### Reproduce the main table

Download and extract the [paper checkpoints](https://github.com/Luoauoa/FCIG/releases/download/v1.0.0/FCIG_paper_checkpoints.zip) into the repository root. The reproduction script downloads missing benchmark datasets and evaluates the original checkpoints.

```bash
bash scripts/reproduce.sh traffic  # One dataset
bash scripts/reproduce.sh all      # All seven datasets
```

### Train from scratch

```bash
bash scripts/traffic.sh
python run.py --config configs/etth1.json --horizon 96 --seed 2021
```

Dataset- and horizon-specific settings are in [configs/](configs/), with the separate DeepEDM protocol in `configs/edm/`. Results and checkpoints are saved under `outputs/`.

## Analysis and ablations

For coordinate visualization, also download and extract the [analysis checkpoints](https://github.com/Luoauoa/FCIG/releases/download/v1.0.0/FCIG_analysis_checkpoints.zip).

```bash
bash scripts/visualize.sh all       # Coordinate projections, spectra and rollouts
bash scripts/ablation.sh weather    # FCIG, w/o KAR and w/o Dyn
python analysis/ablations.py        # Redraw the main ablation figures
python analysis/kar_sweep.py        # Redraw the KAR sensitivity figure
```

Use `SEEDS=2021 HORIZONS=96` for a single-seed, single-horizon ablation. `scripts/kar_sweep.sh` and `scripts/learning_dynamics.sh` reproduce the additional training analyses.

See [paper/README.md](paper/README.md) for the experimental protocols and reference results, and [configs/README.md](configs/README.md) for model settings.

## Acknowledgements

The direct-output backbone follows [ReNF](https://github.com/Luoauoa/ReNF). We also draw on [Time-Series-Library](https://github.com/thuml/Time-Series-Library), [GluonTS](https://github.com/awslabs/gluonts), and [RevIN](https://github.com/ts-kim/RevIN). Their license texts are provided in [licenses/](licenses/).
