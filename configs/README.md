# Configurations

Each JSON file contains settings shared across horizons in `common` and the
remaining settings in `horizons`. The runner merges these two dictionaries.
The default seed is 2021. Configuration values are taken from the original
experiment scripts, including their horizon-specific choices.

| Files | Experiment | Prediction lengths | History length |
| --- | --- | --- | --- |
| `etth1.json`, `etth2.json`, `ettm1.json`, `ettm2.json`, `weather.json`, `electricity.json`, `traffic.json` | Main LTSF benchmarks | 96, 192, 336, 720 | Specified per dataset/horizon |
| `edm/*.json` | DeepEDM comparison protocol | 48, 96, 144, 192 | Twice the prediction length |
| `lorenz63.json` | Lorenz63 ablations / coordinate and rollout plots | 96, 192, 336, 720 | 192 |
| `vanderpol.json` | Van der Pol coordinate plot | 336 | 1024 |

`data_subdir` is relative to the dataset directory supplied to the runner.

## Model options

The original dataset-specific implementations are represented by explicit
options in one FCIG model. These choices preserve the experiment variants;
they do not introduce an additional model selection procedure.

| Datasets | ForeBlock normalization | Encoder width factor | ForeBlock head activation | MidBlock encoder | MidBlock head | Cross-block state addition | KAR strides |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ETTh1, ETTh2 | Channel LayerNorm | 1 | Tanh | Linear | Plain, depth 1 | No | 1, 1 |
| ETTm1, ETTm2, Electricity, Traffic | Window GroupNorm | 2 | GELU | Factorized linear | Residual RMSNorm, depth 1 | Yes | 4, 4 |
| Weather | Window GroupNorm | 1 | Tanh | Linear | Residual RMSNorm, depth 1 | No | 4, 6 |

Channel LayerNorm normalizes the channels separately at each time step.
Window GroupNorm uses one group and normalizes channels and time together
within each input window. These operations are not interchangeable, so the
original choices are retained. RevIN is a separate input/output normalization
option specified in each configuration.

The retained `freq='h'` default controls the four calendar features; it does
not resample the input series.

`dial_conv` contains the ForeBlock dilation base and the effective MidBlock
dilation. The latter is 1 in every configuration. `koopman_stride` specifies
the transition lag for the two block types and is separate from convolution
dilation. The benchmark configurations use direct forecasting and disable
the optional synthetic-system rollout decoder.

Some source settings vary independently of the main hyperparameter table:
Electricity at horizon 96 disables RevIN; ETTm2 at horizons 336 and 720 disables
positional encoding; Traffic uses variate compression and no positional
encoding. The EDM configurations retain their own script settings, including
30 training epochs for Traffic. The JSON files are the complete executable
settings for these variants.

The synthetic configurations use the original dynamical-system model variant,
including the additional rollout-head parameters retained for checkpoint
compatibility. Lorenz63 at H=96 uses 15 epochs for the ablation suite. The
checkpoint used by the main closed-loop figure came from the separate
30-epoch run; use `--train_epochs 30` when retraining that specific setting.
