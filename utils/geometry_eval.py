import numpy as np
import torch

from utils.metrics import (
    knn_future_consistency,
    latent_transition_consistency,
)


PREDICTIVE_KNN_MODES = (
    'midblock_coord_summary',
    'midblock_forecast_summary',
)


def _resolve_ltc_mode(d_layers, ltc_mode=None):
    modes = ['foreblock_koopman_last']
    if d_layers > 1:
        modes.append('midblock_koopman_last')
    if ltc_mode in modes:
        return ltc_mode
    return modes[-1]


def get_geometry_modes(d_layers, ltc_mode=None):
    modes = ['midblock_coord_summary', 'midblock_forecast_summary']

    ltc_mode = _resolve_ltc_mode(d_layers, ltc_mode)
    if ltc_mode not in modes:
        modes.append(ltc_mode)
    return modes


def get_geometry_mode_source(mode, num_latents=None):
    if mode.startswith('foreblock_'):
        return 0
    if mode.startswith('midblock_'):
        if num_latents == 1:
            return 0
        return -1
    raise ValueError(f'Unknown geometry representation mode: {mode}')


def _flatten_rep(rep):
    rep = rep.detach().cpu().numpy()
    return rep.reshape(rep.shape[0], -1)


def _coord_summary(latent):
    # Reduce along time on the model's device before transferring summaries.
    z = latent['koopman_state'].detach().float()
    z_last = z[:, :, :, -1]
    z_first = z[:, :, :, 0]
    z_mean = z.mean(dim=-1)
    z_std = z.std(dim=-1, unbiased=False)
    z_delta = z_last - z_first
    return _flatten_rep(torch.cat((z_last, z_mean, z_std, z_delta), dim=2))


def _forecast_summary(latent):
    rep = latent['forecast_rep'].detach().float()
    rep_mean = rep.mean(dim=-1)
    rep_std = rep.std(dim=-1, unbiased=False)
    rep_abs_mean = rep.abs().mean(dim=-1)
    return _flatten_rep(torch.cat((rep_mean, rep_std, rep_abs_mean), dim=2))


def get_metric_representation(latent, mode='forecast_rep'):
    if mode.endswith('_coord_summary'):
        return _coord_summary(latent)
    if mode.endswith('_forecast_summary'):
        return _forecast_summary(latent)

    z = latent['koopman_state'].detach().float()
    if mode in ('midblock_koopman_last', 'foreblock_koopman_last'):
        rep = z[:, :, :, -1]
    else:
        raise ValueError(f'Unknown geometry representation mode: {mode}')
    return _flatten_rep(rep)


def select_geometry_samples(n, max_samples):
    max_samples = int(max_samples)
    if max_samples <= 0 or n <= max_samples:
        return np.arange(n), 1.0
    idx = np.linspace(0, n - 1, max_samples, dtype=np.int64)
    stride = float(n - 1) / float(max_samples - 1) if max_samples > 1 else float(n)
    return idx, max(stride, 1.0)


def select_contiguous_geometry_block(n, max_samples, seed=0):
    max_samples = int(max_samples)
    if max_samples <= 0 or n <= max_samples:
        return np.arange(n), 0, n
    rng = np.random.default_rng(seed)
    start = int(rng.integers(0, n - max_samples + 1))
    end = start + max_samples
    return np.arange(start, end), start, end


def standardize_geometry_rep(rep):
    rep = rep.astype(np.float32, copy=False)
    return (rep - rep.mean(axis=0, keepdims=True)) / (rep.std(axis=0, keepdims=True) + 1e-6)


def project_geometry_rep(rep, proj_dim, seed, mode):
    proj_dim = int(proj_dim)
    if proj_dim <= 0 or rep.shape[1] <= proj_dim:
        return rep
    seed = int(seed) + sum(ord(c) for c in mode)
    rng = np.random.default_rng(seed)
    proj = rng.standard_normal((rep.shape[1], proj_dim)).astype(np.float32)
    proj /= np.sqrt(float(proj_dim))
    return rep.astype(np.float32, copy=False) @ proj


def compute_geometry_metrics(preds, trues, reps_by_mode, args):
    device = torch.device(f'cuda:{args.gpu}') if args.use_gpu and torch.cuda.is_available() else None
    exclusion_window = args.geometry_exclusion_window
    if exclusion_window < 0:
        exclusion_window = max(args.pred_len, args.geometry_k + 1)

    sample_idx, sample_stride = select_geometry_samples(trues.shape[0], args.geometry_max_samples)
    metric_exclusion_window = int(np.ceil(float(exclusion_window) / sample_stride))
    metric_exclusion_window = max(metric_exclusion_window, args.geometry_k + 1)
    trues_metric = trues[sample_idx]
    knn_modes = [mode for mode in reps_by_mode if mode in PREDICTIVE_KNN_MODES]
    reps_metric = {
        mode: project_geometry_rep(
            standardize_geometry_rep(rep[sample_idx]),
            args.geometry_proj_dim,
            args.geometry_seed,
            mode,
        )
        for mode, rep in reps_by_mode.items()
        if mode in knn_modes
    }

    knn_results = {}
    for mode, rep in reps_metric.items():
        knn_results[mode] = knn_future_consistency(
            rep,
            trues_metric,
            k=args.geometry_k,
            exclusion_window=metric_exclusion_window,
            random_baseline=True,
            random_seed=args.geometry_seed,
            device=device,
        )
    ltc_mode = _resolve_ltc_mode(args.d_layers, args.geometry_ltc_mode)
    if ltc_mode not in reps_by_mode:
        raise ValueError(f'geometry_ltc_mode {ltc_mode} not found in reps_by_mode: {list(reps_by_mode.keys())}')
    ltc_idx, ltc_start, ltc_end = select_contiguous_geometry_block(
        reps_by_mode[ltc_mode].shape[0],
        args.geometry_max_samples,
        args.geometry_seed,
    )
    ltc_rep = standardize_geometry_rep(reps_by_mode[ltc_mode][ltc_idx])
    ltc_rep = project_geometry_rep(
        ltc_rep,
        args.geometry_ltc_proj_dim,
        args.geometry_seed,
        ltc_mode,
    )
    ltc = latent_transition_consistency(
        ltc_rep,
        k=args.geometry_k,
        exclusion_window=exclusion_window,
        device=device,
    )

    return {
        'exclusion_window': exclusion_window,
        'effective_exclusion_window': metric_exclusion_window,
        'k': args.geometry_k,
        'max_samples': args.geometry_max_samples,
        'proj_dim': args.geometry_proj_dim,
        'knn_samples': len(sample_idx),
        'ltc_mode': ltc_mode,
        'ltc_block_start': ltc_start,
        'ltc_block_end': ltc_end,
        'ltc_proj_dim': args.geometry_ltc_proj_dim,
        'knn_results': knn_results,
        'ltc': ltc,
        'num_samples_total': trues.shape[0],
    }


def print_geometry_metrics(results):
    print(f"Geometry config | k={results['k']} knn_n={results['knn_samples']} "
          f"knn_excl={results['effective_exclusion_window']} proj_dim={results['proj_dim']} "
          f"ltc_mode={results['ltc_mode']} ltc_block={results['ltc_block_start']}:{results['ltc_block_end']} "
          f"ltc_proj_dim={results['ltc_proj_dim']}")

    knn_results = results['knn_results']
    for mode in knn_results:
        knn = knn_results[mode]
        print('KNN-FC {} | knn={} random={} ratio={} valid={}'.format(
            mode, knn['knn_fc'], knn['random_fc'], knn['knn_fc_ratio'], knn['num_valid_queries']))
    print('LTC | value={} valid={}'.format(results['ltc']['ltc'], results['ltc']['num_valid_queries']))
