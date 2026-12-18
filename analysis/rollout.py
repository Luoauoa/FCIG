"""Closed-loop Lorenz63 forecasting and re-encoding of the true/predicted trajectories."""
import argparse
import json
from pathlib import Path

import numpy as np

from coordinates import (load_data, checkpoint_model, sample_windows, moving_average,
                         fit_pca, phase_axis, plot_limits, plot_style, save_figure,
                         variable_index)


def rollout(model, initial, steps, block):
    import torch
    device = next(model.parameters()).device
    values = torch.as_tensor(initial, dtype=torch.float32, device=device)
    marks = torch.zeros((*values.shape[:2], 4), dtype=torch.float32, device=device)
    chunks = []
    with torch.inference_mode():
        for _ in range(0, steps, block):
            forecast = model(values, marks)[-1]
            if forecast.shape[1] != block or not torch.isfinite(forecast).all():
                raise ValueError('Invalid closed-loop forecast')
            chunks.append(forecast.cpu().numpy())
            values = torch.cat([values, forecast], dim=1)[:, -initial.shape[1]:]
    return np.concatenate(chunks, axis=1)[:, :steps]


def reencode(model, initial, future, block):
    import torch
    device = next(model.parameters()).device
    chunks = []
    with torch.inference_mode():
        for start in range(0, future.shape[1], block):
            end = min(start + block, future.shape[1])
            history = np.concatenate([initial, future[:, :end]], axis=1)[:, -initial.shape[1]:]
            values = torch.as_tensor(history, dtype=torch.float32, device=device)
            marks = torch.zeros((*values.shape[:2], 4), dtype=torch.float32, device=device)
            _, _, _, latents = model(values, marks, return_rep=True, return_latents=True)
            chunks.append(latents[0]['koopman_state'][..., -(end-start):].cpu().numpy().transpose(0, 3, 1, 2))
    return np.concatenate(chunks, axis=1)  # [window, time, variate, coordinate]


def compute_rollout(model, dataset, seq_len, steps, block, variate, smooth=5, rollout_steps=None):
    if block > seq_len:
        raise ValueError('The re-encoding block must not exceed the history window')
    rollout_steps = steps if rollout_steps is None else rollout_steps
    if rollout_steps < steps or steps < smooth:
        raise ValueError('Require rollout_steps >= steps >= smooth')
    indices, rep = sample_windows(len(dataset.data_x) - seq_len - rollout_steps + 1)
    initial = np.stack([dataset.data_x[i:i+seq_len] for i in indices]).astype(np.float32)
    true = np.stack([dataset.data_x[i+seq_len:i+seq_len+rollout_steps] for i in indices]).astype(np.float32)
    pred = rollout(model, initial, rollout_steps, block)
    coords = []
    for future in (true, pred):
        z = reencode(model, initial, future, block)
        z = z.mean(axis=2) if variate is None else z[:, :, variate]
        coords.append(np.stack([moving_average(window, smooth) for window in z]))
    mu, basis, ratio = fit_pca(coords[0].reshape(-1, coords[0].shape[-1]))
    # The paper shows the first 336 steps of the longer diagnostic rollout;
    # both curves use the basis fitted on its complete ground-truth trajectories.
    projected = [((z - mu) @ basis.T)[:, :steps-smooth+1] for z in coords]
    true, pred = true[:, :steps], pred[:, :steps]
    metrics = dict(mse=float(np.mean((pred-true)**2)), mae=float(np.mean(np.abs(pred-true))))
    return true, pred, projected, ratio, indices, rep, metrics


def draw_rollout(dataset, true, pred, projected, ratio, rep, output, steps, variate):
    plt = plot_style()
    output.mkdir(parents=True, exist_ok=True)
    for values, info, name in (([true, pred], None, f'rollout_phase_h{steps}.pdf'),
                               (projected, ratio, f'latent_phase_{variate}_h{steps}.pdf')):
        fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.5), subplot_kw={'projection': '3d'})
        points = [v[rep] for v in values]
        if info is None:
            points = [dataset.inverse_transform(p) for p in points]
        limits = plot_limits(np.concatenate(points))
        for ax, p, label in zip(axes, points, ('Ground truth', 'Prediction')):
            line = phase_axis(ax, p, info, label, limits,
                              axis_names=('x', 'y', 'z') if info is None else None)
        fig.subplots_adjust(left=.04, right=.90, bottom=.24, top=.91, wspace=.16)
        colorbar = fig.colorbar(line, cax=fig.add_axes([.35, .105, .30, .025]), orientation='horizontal')
        colorbar.set_label('Relative time within rollout horizon')
        save_figure(plt, fig, output / name, tight=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--data-root', default='../dataset')
    parser.add_argument('--steps', type=int, default=336)
    parser.add_argument('--rollout-steps', type=int, default=4096,
                        help='Full diagnostic length used to select windows and fit shared PCA (paper: 4096)')
    parser.add_argument('--variate', default='z')
    parser.add_argument('--smooth', type=int, default=5)
    parser.add_argument('--output', type=Path, default=Path('outputs/coordinates/lorenz_rollout'))
    parser.add_argument('--cpu', action='store_true')
    cli = parser.parse_args()
    if cli.steps <= 0:
        parser.error('--steps must be positive')
    import torch
    device = torch.device('cuda:0' if torch.cuda.is_available() and not cli.cpu else 'cpu')
    config = Path(__file__).resolve().parents[1] / 'configs/lorenz63.json'
    args, dataset, names = load_data(config, 96, 2021, cli.data_root)
    model = checkpoint_model(args, dataset, cli.checkpoint, device)
    true, pred, projected, ratio, indices, rep, metrics = compute_rollout(
        model, dataset, args.seq_len, cli.steps, args.pred_len, variable_index(cli.variate, names),
        cli.smooth, cli.rollout_steps)
    draw_rollout(dataset, true, pred, projected, ratio, rep, cli.output, cli.steps, cli.variate)
    (cli.output / 'rollout_metrics.json').write_text(json.dumps(dict(**metrics, window_indices=indices.tolist()), indent=2)+'\n')
    print(f'Saved {cli.output}: {metrics}')


if __name__ == '__main__':
    main()
