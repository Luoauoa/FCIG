# Experimental results

| File | Contents |
| --- | --- |
| [`table1.csv`](table1.csv) | Main benchmark, averaged over four horizons |
| [`benchmark_reference.csv`](benchmark_reference.csv) | MSE and MAE for the 28 benchmark settings, seed 2021 |
| [`ablation_runs.csv`](ablation_runs.csv) | MSE, MAE, KNN-FC and LTC for 288 ablation runs |
| [`kar_sweep.csv`](kar_sweep.csv) | Per-horizon results for the KAR weight sweep |
| [`checkpoint_verification.json`](checkpoint_verification.json) | Benchmark checkpoint hashes and reference metrics |
| [`analysis_checkpoints.json`](analysis_checkpoints.json) | Analysis checkpoint hashes |
| [`data_fingerprints.json`](data_fingerprints.json) | Benchmark data hashes |
| [`synthetic_data_fingerprints.json`](synthetic_data_fingerprints.json) | Synthetic data hashes |
| [`environment.json`](environment.json) | Training environment |

## Reproduction

Download the main and analysis checkpoints linked in the [README](../README.md).
Run the following commands from the repository root.

```bash
bash scripts/reproduce.sh all
bash scripts/visualize.sh all
python analysis/ablations.py
python analysis/kar_sweep.py
```

Train the ablation variants and collect metrics with

```bash
bash scripts/ablation.sh weather
python analysis/summarize.py outputs --output summary.csv
```

The main benchmark uses H = 96, 192, 336 and 720. MSE and MAE are averaged
across all prediction elements. Ablations use three seeds (2020, 2021, 2022)
and the same four horizons. `full` uses a KAR weight of 0.05, `no_kar` sets
it to zero, and `no_dyn` also sets convolution kernels and dilations to one.
The aggregate plots average horizons within each seed, then report the mean
and sample standard deviation across seeds.

## Coordinate analysis

- Sample eight uniformly spaced test windows and display the selected window
  closest to the center. Use a width-five moving average for real-data
  coordinates and no smoothing for synthetic coordinates.
- Frequency plots show the median and interquartile range of normalized,
  detrended spectral energy across the eight windows.
- The Lorenz63 plot shows the first 336 steps of a 4096-step rollout. PCA is
  fitted to the full ground-truth coordinate trajectories.
- Training snapshots share a PCA basis. Independently trained Weather models
  are aligned by orthogonal Procrustes.
