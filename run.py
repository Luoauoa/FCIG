"""Run one FCIG configuration, with separate training and evaluation artifacts."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile


DEFAULTS = {
    'model': 'FCIG', 'features': 'M', 'target': 'OT', 'freq': 'h',
    'seq_len': 96, 'label_len': 0, 'pred_len': 96, 'forecast_form': 'absolute',
    'exv_use': 0, 'alpha_freq': 0.0, 'revin': 0, 'level_dim': 1,
    'd_layers': 1, 'd_ff': 1024, 'dropout': 0.05, 'embed': 'timeF',
    'pe': 0, 'r_ema': 0.998, 'dim_conv': [16, 16],
    'kernel_conv': [3, 12], 'dial_conv': [2, 1], 'layer_conv': 4,
    'beta_jacob': 0.7, 'koopman_loss_weight': 0.05, 'curr_epoch': 0,
    'compress': 0, 'alter': 0, 'fixed_optimization_phase': None,
    'num_workers': 8, 'gamma': 0.7, 'train_epochs': 100,
    'batch_size': 128, 'patience': 10, 'learning_rate': 1e-4,
    'snapshot_epochs': [], 'stop_after_epoch': 0,
    'use_gpu': True, 'gpu': 0, 'use_multi_gpu': False, 'compile': True,
    'use_amp': False, 'eval_geometry': 0, 'save_test_arrays': 0, 'plot': False,
    'geometry_k': 10, 'geometry_exclusion_window': -1,
    'geometry_max_samples': 5000, 'geometry_proj_dim': 256,
    'geometry_ltc_mode': 'midblock_koopman_last', 'geometry_ltc_proj_dim': 0,
    'geometry_seed': 2021,
}


SCRIPT_PARAMETERS = (
    'seq_len', 'd_layers', 'd_ff', 'dim_conv', 'kernel_conv', 'dial_conv', 'layer_conv',
    'revin', 'exv_use', 'pe', 'compress', 'alter', 'r_ema',
    'alpha_freq', 'beta_jacob', 'koopman_loss_weight', 'curr_epoch',
    'dropout', 'train_epochs', 'patience', 'gamma', 'batch_size', 'learning_rate',
)


def load_config(config, horizon, seed=2021, data_root='../dataset', output_dir=None, overrides=None):
    """Merge the dataset profile, horizon settings, and explicit CLI parameters."""
    config = Path(config)
    with config.open() as handle:
        payload = json.load(handle)
    horizon_key = str(horizon)
    if horizon_key not in payload['horizons']:
        raise ValueError(f'{config} has no H={horizon}; available: {list(payload["horizons"])}')
    values = dict(DEFAULTS)
    values.update(payload['common'])
    values.update(payload['horizons'][horizon_key])
    if overrides:
        values.update(overrides)
    if int(values['pred_len']) != int(horizon):
        raise ValueError('The configured pred_len disagrees with --horizon.')
    values['random_seed'] = int(seed)
    values['root_path'] = str((Path(data_root).expanduser() / values.get('data_subdir', '')).resolve())
    values['config'] = str(config.resolve())
    values['model_id'] = f'{config.stem}_{values["seq_len"]}_{horizon}'
    # Include T so LTSF and EDM runs with the same dataset/H cannot collide.
    run_name = f'T{values["seq_len"]}_H{horizon}_seed{seed}'
    values['output_dir'] = str(Path(output_dir or f'outputs/{config.stem}/{run_name}').expanduser().resolve())
    # Analysis is deliberately opt-in even when original scripts enabled it.
    values['eval_geometry'] = 0
    values['save_test_arrays'] = 0
    values['plot'] = False
    if values['label_len'] != 0:
        raise ValueError('The released direct-output training protocol requires label_len=0.')
    return argparse.Namespace(**values)


class Tee:
    def __init__(self, terminal, log):
        self.terminal = terminal
        self.log = log

    def write(self, text):
        self.terminal.write(text)
        self.log.write(text)
        return len(text)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def isatty(self):
        return False


def main():
    parser = argparse.ArgumentParser(description='FCIG time-series forecasting')
    parser.add_argument('--config', required=True, help='Dataset JSON configuration')
    parser.add_argument('--horizon', '--pred_len', type=int, default=96)
    parser.add_argument('--seed', '--random_seed', type=int, default=2021)
    parser.add_argument('--data-root', default='../dataset', help='Parent of ETT-small/, weather/, etc.')
    parser.add_argument('--output-dir', help='Training directory; evaluation writes to an eval subdirectory')
    parser.add_argument('--mode', choices=['train', 'eval'], default='train')
    parser.add_argument('--checkpoint', help='State dict for --mode eval; defaults to output-dir/checkpoint.pth')
    parser.add_argument('--gpu', type=int, default=0, help='CUDA device index within CUDA_VISIBLE_DEVICES')
    parser.add_argument('--cpu', action='store_true', help='CPU debugging; paper training uses CUDA BF16')
    parser.add_argument('--no-compile', action='store_true', help='Disable torch.compile for debugging/parity checks')
    parser.add_argument('--num-workers', type=int)
    parser.add_argument('--save-arrays', action='store_true')
    parser.add_argument('--plot', action='store_true')
    parser.add_argument('--geometry', action='store_true')
    parser.add_argument('--snapshot-epochs', type=int, nargs='+', help='Save EMA states at these epochs (0 = initialization)')
    parser.add_argument('--stop-after-epoch', type=int, help='End a diagnostic run without changing the training schedule')
    parser.add_argument('--fixed-optimization-phase', choices=['koopman', 'representation'],
                        help='Keep one KAR gradient mode for a diagnostic run')
    parser.add_argument('--resolve-only', action='store_true', help='Print resolved settings without loading data or training')
    for name in SCRIPT_PARAMETERS:
        if isinstance(DEFAULTS[name], list):
            parser.add_argument(f'--{name}', type=int, nargs=2)
        else:
            parser.add_argument(f'--{name}', type=type(DEFAULTS[name]))
    cli = parser.parse_args()
    overrides = {name: getattr(cli, name) for name in SCRIPT_PARAMETERS if getattr(cli, name) is not None}
    args = load_config(cli.config, cli.horizon, cli.seed, cli.data_root, cli.output_dir, overrides)
    args.mode = cli.mode
    args.checkpoint = str(Path(cli.checkpoint).expanduser().resolve()) if cli.checkpoint else None
    args.gpu = cli.gpu
    args.use_gpu = not cli.cpu
    args.compile = not cli.no_compile
    args.eval_geometry = int(cli.geometry)
    args.save_test_arrays = int(cli.save_arrays)
    args.plot = cli.plot
    if cli.snapshot_epochs is not None:
        args.snapshot_epochs = cli.snapshot_epochs
    if cli.stop_after_epoch is not None:
        args.stop_after_epoch = cli.stop_after_epoch
    if cli.fixed_optimization_phase is not None:
        args.fixed_optimization_phase = cli.fixed_optimization_phase
    if cli.num_workers is not None:
        args.num_workers = cli.num_workers
    if args.mode == 'train' and args.checkpoint:
        parser.error('--checkpoint is for --mode eval; training always starts from initialization.')
    if args.mode == 'eval':
        training_dir = Path(args.output_dir)
        args.checkpoint = args.checkpoint or str(training_dir / 'checkpoint.pth')
        args.output_dir = str(training_dir / 'eval')
    if cli.resolve_only:
        print(json.dumps(vars(args), indent=2))
        return

    import numpy as np
    import torch
    from exp.exp_main import Exp_Main

    args.use_gpu = bool(torch.cuda.is_available() and args.use_gpu)
    if not args.use_gpu and not cli.cpu:
        parser.error('CUDA is unavailable; use --cpu for debugging.')
    os.environ['PYTHONHASHSEED'] = str(args.random_seed)
    random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.cuda.manual_seed(args.random_seed)
    torch.cuda.manual_seed_all(args.random_seed)

    output = Path(args.output_dir)
    if args.mode == 'eval':
        try:
            output.mkdir(parents=True)
        except FileExistsError:
            # Keep previous evaluations when the same training directory is reused.
            output = Path(tempfile.mkdtemp(prefix='eval-', dir=output.parent))
            args.output_dir = str(output)
    else:
        output.mkdir(parents=True, exist_ok=True)
    config_name = 'resolved_config.json' if args.mode == 'train' else 'evaluation_config.json'
    with (output / config_name).open('w') as handle:
        json.dump(vars(args), handle, indent=2)
    with (output / 'run.log').open('a', buffering=1) as log:
        with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
            print('Resolved configuration:')
            print(json.dumps(vars(args), indent=2))
            exp = Exp_Main(args)
            if args.mode == 'train':
                exp.train(args.model_id)
                exp.test(args.model_id)
            else:
                exp.test(args.model_id, checkpoint=args.checkpoint)
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
