# Configurations

Each JSON file contains shared settings in `common` and horizon-specific
settings in `horizons`. The default seed is 2021.

| Files | Experiment | Forecast horizons |
| --- | --- | --- |
| `etth1.json`, `etth2.json`, `ettm1.json`, `ettm2.json`, `weather.json`, `electricity.json`, `traffic.json` | LTSF | 96, 192, 336, 720 |
| `edm/*.json` | DeepEDM protocol, lookback `T=2H` | 48, 96, 144, 192 |
| `lorenz63.json` | Lorenz63, lookback 192 | 96, 192, 336, 720 |
| `vanderpol.json` | Van der Pol, lookback 1024 | 336 |

```bash
python run.py --config configs/etth1.json --horizon 96 --seed 2021
```

- `data_subdir` is relative to `--data-root`.
- `dim_conv`, `kernel_conv` and `dial_conv` specify the coordinate encoders. The MidBlock uses dilation 1.
- `koopman_stride` specifies the transition lag in each block.
- `encoder_norm` selects channel LayerNorm or window GroupNorm.
- Lorenz63 at H=96 uses 15 epochs for the ablations and 30 epochs for the closed-loop figure (`--train_epochs 30`).
