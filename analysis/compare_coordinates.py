"""Compare checkpoints on the same test windows, using one PCA basis per block."""
import argparse
from pathlib import Path

import numpy as np

from coordinates import (load_data, checkpoint_model, variable_index, extract_coordinates,
                         sample_windows, moving_average, fit_pca, spectral_energy,
                         phase_axis, plot_limits, plot_style, save_figure)


LABELS = {'full': 'FCIG', 'no_kar': 'w/o KAR', 'no_dyn': 'w/o Dyn'}
COLORS = ('#58758F', '#A86D72', '#738B72', '#9A8465')


def derive_comparison(states, reference, smooth=5, align=False):
    """Fit PCA to the reference, optionally align independent coordinate bases."""
    result = {}
    for layer in states[reference]:
        smoothed = {label: np.stack([moving_average(z.astype(np.float64), smooth)
                                     for z in blocks[layer]]) for label, blocks in states.items()}
        shape = smoothed[reference].shape
        ref = smoothed[reference].reshape(-1, shape[-1])
        mu, basis, ratio = fit_pca(ref)
        projected, spectra = {}, {}
        for label, values in smoothed.items():
            if values.shape != shape:
                raise ValueError(f'Coordinate shape differs in {label}: {values.shape} != {shape}')
            flat = values.reshape(-1, shape[-1])
            if align and label != reference:
                # Orthogonal Procrustes; rotation/reflection and translation, no rescaling.
                centered = flat - flat.mean(axis=0)
                u, _, vt = np.linalg.svd(centered.T @ (ref - ref.mean(axis=0)), full_matrices=False)
                flat = centered @ (u @ vt) + ref.mean(axis=0)
            projected[label] = ((flat - mu) @ basis.T).reshape(*shape[:2], 3)
            spectra[label] = spectral_energy(states[label][layer].astype(np.float64))
        result[layer] = dict(projected=projected, spectra=spectra, ratio=ratio)
    return result


def draw_comparison(result, rep, output):
    plt = plot_style()
    from matplotlib.colors import LinearSegmentedColormap
    time_cmap = LinearSegmentedColormap.from_list('muted_time', ('#476A82', '#85817B', '#A86D72'))
    output.mkdir(parents=True, exist_ok=True)
    layers = list(result)
    labels = list(result[layers[0]]['projected'])
    fig, axes = plt.subplots(len(layers), len(labels), figsize=(2.8 * len(labels), 2.7 * len(layers)),
                             squeeze=False, subplot_kw={'projection': '3d'})
    for row, layer in enumerate(layers):
        values = result[layer]['projected']
        limits = plot_limits(np.concatenate([z.reshape(-1, 3) for z in values.values()]))
        for col, label in enumerate(labels):
            line = phase_axis(axes[row, col], values[label][rep], result[layer]['ratio'],
                              LABELS.get(label, label) if row == 0 else '', limits, cmap=time_cmap)
        fig.text(.018, 1 - (row + .5) / len(layers), layer, rotation=90, va='center')
    fig.subplots_adjust(left=.06, right=.92, bottom=.19, top=.92, wspace=.10, hspace=.20)
    cbar = fig.colorbar(line, cax=fig.add_axes([.35, .085, .30, .02]), orientation='horizontal')
    cbar.set_label('Relative time within input window')
    save_figure(plt, fig, output / 'latent_pca.pdf', tight=False)

    fig, axes = plt.subplots(1, len(layers), figsize=(3.6 * len(layers), 2.8), squeeze=False)
    for ax, layer in zip(axes[0], layers):
        for i, label in enumerate(labels):
            period, energy = result[layer]['spectra'][label]
            q1, q3 = np.quantile(energy, [.25, .75], axis=0)
            color = COLORS[i % len(COLORS)]
            ax.plot(period, np.median(energy, axis=0), label=LABELS.get(label, label), color=color)
            ax.fill_between(period, q1, q3, color=color, alpha=.12)
        ax.set(xscale='log', title=layer, xlabel='Period (time steps)', ylabel='Normalized spectral energy')
        ax.grid(alpha=.2)
    axes[0, 0].legend(frameon=False)
    fig.tight_layout()
    save_figure(plt, fig, output / 'latent_spectrum.pdf')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--horizon', type=int, default=96)
    parser.add_argument('--seed', type=int, default=2021)
    parser.add_argument('--data-root', default='../dataset')
    parser.add_argument('--checkpoints', required=True, nargs='+', metavar='LABEL=PATH',
                        help='Use label no_dyn for the 1x1-convolution variant')
    parser.add_argument('--reference', required=True)
    parser.add_argument('--variate', default='mean')
    parser.add_argument('--smooth', type=int, default=5)
    parser.add_argument('--align', action='store_true', help='Align independent runs, not snapshots from a common initialization')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--cpu', action='store_true')
    cli = parser.parse_args()
    paths = dict(item.split('=', 1) for item in cli.checkpoints)
    if cli.reference not in paths or len(paths) < 2 or len(paths) != len(cli.checkpoints):
        parser.error('Provide distinct checkpoint labels including --reference')
    import torch
    device = torch.device(f'cuda:{cli.gpu}' if torch.cuda.is_available() and not cli.cpu else 'cpu')
    states = {}
    for label, checkpoint in paths.items():
        overrides = {'kernel_conv': [1, 1], 'dial_conv': [1, 1], 'koopman_loss_weight': 0.} if label == 'no_dyn' else None
        args, dataset, names = load_data(cli.config, cli.horizon, cli.seed, cli.data_root, overrides)
        indices, rep = sample_windows(len(dataset))
        model = checkpoint_model(args, dataset, checkpoint, device)
        states[label] = extract_coordinates(model, dataset, indices, variable_index(cli.variate, names))
        del model
    draw_comparison(derive_comparison(states, cli.reference, cli.smooth, cli.align), rep, cli.output)
    print(f'Saved {cli.output}; reference={cli.reference}, aligned={cli.align}, windows={indices.tolist()}')


if __name__ == '__main__':
    main()
