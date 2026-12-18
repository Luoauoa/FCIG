# Reproduction records

`bash scripts/reproduce.sh <dataset>` evaluates the original four checkpoints for one
dataset. Use `bash scripts/reproduce.sh all` to regenerate the complete FCIG column of
Table 1. `table1.csv` records the exact printed values, averaged across horizons
before rounding. See the [quick start](../README.md#reproduce-the-main-table)
for the checkpoint archive and benchmark data.

`benchmark_reference.csv` contains the 28 seed-2021 MSE/MAE pairs extracted
from the original main-experiment logs. The paper rounds these values.
`checkpoint_verification.json` contains the checkpoint hashes and unrounded
reference metrics used by the reproduction script. All 28 checkpoints
were evaluated on their complete test splits, with absolute MSE/MAE
differences below `1e-5`.

Training uses each dataset's JSON configuration with `run.py`. Each run saves
its resolved settings, validation-selected EMA checkpoint, history and test
metrics. Collect them without filtering by performance:

```bash
python analysis/summarize.py outputs --output summary.csv
```

Training and standalone evaluation have separate output folders. The summary
records each run's mode, configuration seed, and evaluated checkpoint.

The final MSE/MAE averages every prediction element. Its bounded-memory
implementation uses float64 accumulation; the original final evaluation used
float32 accumulation. Both use the same weighting, including the last batch.
Exact training trajectories can vary with CUDA kernels, compilation and
software versions even with seed 2021.

Saved release checkpoints omit THOP parameter-counting buffers. The evaluator
also accepts historical checkpoints containing these counters, while loading
every model parameter strictly without renaming it.

## Coordinates and dynamical-system figures

The seven real-data representation examples use the same H=96 seed-2021
checkpoints as Table 1. The remaining 11 checkpoints are in the separate
`FCIG_analysis_checkpoints.zip` archive; their hashes are recorded in
[`analysis_checkpoints.json`](analysis_checkpoints.json).

Generate the paper panels with `bash scripts/visualize.sh all`. For a single
checkpoint, for example:

```bash
python analysis/coordinates.py --config configs/etth1.json --horizon 96 \
  --data-root ../dataset --checkpoint outputs/etth1_96/checkpoint.pth \
  --variate mean --output outputs/etth1_96/coordinates
```

The coordinate and spectrum protocol follows the figure source records:

- Select eight uniformly spaced test windows, with rounding to the nearest
  integer, and display the selected window closest to the middle of the test set.
- Use width-five valid smoothing for the real-data PCA and traces; use no
  smoothing for the synthetic examples. Fit the PCA separately to each block's
  displayed trajectory. The Traffic ForeBlock exports the expanded states,
  as in the original figures.
- For the spectra, remove the mean and linear trend from each window and sum
  rFFT power across coordinates. Normalize each window's energy and plot the
  median and interquartile range.
- The Lorenz63 closed-loop figure displays 336 steps from the original
  4096-step diagnostic rollout. Its eight starting windows and shared PCA,
  fitted on the true re-encoded trajectory, use the full diagnostic length.
- Traffic training and optimization comparisons use a common PCA basis and
  common axes without orthogonal alignment. Weather's independently trained
  states are aligned by orthogonal Procrustes without changing their scales.

The scripts regenerate the coordinate and rollout plots from the original
checkpoints. Their layout can differ from the paper.

## Main ablations and sensitivity

`ablation_runs.csv` contains all 288 archived runs used to build the main
dynamical ablation comparison: eight datasets, four horizons, three variants
and three seeds. `full` keeps the original convolution and KAR weight 0.05;
`no_kar` sets the weight to zero; `no_dyn` also uses unit kernel sizes and
dilations. Each variant uses the same remaining configuration for that
dataset and horizon. The full ablation runs are distinct from the single
seed-2021 benchmark runs in Table 1.

The archived main comparison records and plotting script contain seeds
2020, 2021 and 2022; the available manuscript's figure caption states four seeds.
The release uses the three documented seeds. `analysis/ablations.py` first
averages the four horizons within each seed, then calculates the mean and
sample standard deviation across seeds, matching the original figure source.
KNN-FC refers to the ratio of nearby-future distance to its random-neighbor
baseline; LTC uses the last time step of the final block's coordinate sequence.
Both use ten neighbors and the paper's temporal exclusion rule. Lower values
are better for both. The aggregation script requires matched seeds and
horizons across the three variants.

`kar_sweep.csv` contains the archived per-horizon means for ETTh1, Weather,
and Lorenz63. The sensitivity figure shows the percentage change at each
horizon relative to zero weight and their mean. Run `analysis/kar_sweep.py`
to redraw it. The corresponding training script uses the same settings with
different regularization weights.

All 288 archived core ablation checkpoints were evaluated with the shared
implementation. The largest absolute difference in averaged MSE/MAE was
below `4e-6`. The reference CSVs can be used to regenerate the aggregate
figures, and `scripts/ablation.sh` reruns the experiments from initialization.
