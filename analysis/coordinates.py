"""Plot the learned ForeBlock and last MidBlock coordinates of a checkpoint."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import load_config


LAYERS = ('ForeBlock', 'Last MidBlock')


def sample_windows(n, count=8):
    if not 1 <= count <= n:
        raise ValueError(f'Need {count} windows, but only {n} are available')
    indices = np.rint(np.linspace(0, n - 1, count)).astype(int)
    center = int(np.argmin(np.abs(indices - indices[-1] / 2)))
    return indices, center


def moving_average(x, width=5):
    if not 1 <= width <= len(x):
        raise ValueError(f'Invalid moving-average width {width} for {x.shape}')
    cs = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0)])
    return (cs[width:] - cs[:-width]) / width


def fit_pca(x):
    if min(x.shape) < 3:
        raise ValueError('Three-dimensional PCA needs at least three time points and coordinates')
    center = x.mean(axis=0)
    _, singular, vt = np.linalg.svd(x - center, full_matrices=False)
    basis = vt[:3].copy()
    for row in basis:
        if row[np.argmax(np.abs(row))] < 0:
            row *= -1
    total = np.square(singular).sum()
    ratio = np.square(singular[:3]) / total if total else np.zeros(3)
    return center, basis, ratio


def spectral_energy(x):
    """Detrend each window; sum rFFT power over coordinates and normalize it."""
    t = np.arange(x.shape[1], dtype=np.float64)
    t -= t.mean()
    centered = x - x.mean(axis=1, keepdims=True)
    slope = (centered * t[None, :, None]).sum(axis=1) / (t @ t)
    detrended = centered - t[None, :, None] * slope[:, None, :]
    power = np.square(np.abs(np.fft.rfft(detrended, axis=1))).sum(axis=-1)[:, 1:]
    total = power.sum(axis=1, keepdims=True)
    energy = np.divide(power, total, out=np.zeros_like(power), where=total > 0)
    return (1 / np.fft.rfftfreq(x.shape[1])[1:])[::-1], energy[:, ::-1]


def load_data(config, horizon, seed, data_root, overrides=None):
    from data_provider.data_factory import data_provider

    args = load_config(config, horizon, seed, data_root, overrides=overrides)
    args.num_workers = 0
    dataset, _ = data_provider(args, 'test', seed=seed)
    if args.data == 'Lorenz63':
        names = ['x', 'y', 'z']
    elif args.data == 'Vander':
        names = ['x', 'y']
    else:
        with (Path(args.root_path) / args.data_path).open(newline='', encoding='utf-8') as handle:
            names = [name for name in next(csv.reader(handle)) if name != 'date']
        if args.data == 'custom' and args.target in names:
            names.remove(args.target)
            names.append(args.target)
    if args.features == 'S':
        names = [args.target]
    if len(names) != dataset[0][0].shape[-1]:
        raise ValueError('Variable names do not match the loaded data')
    return args, dataset, names


def checkpoint_model(args, dataset, checkpoint, device):
    import torch
    from models.FCIG import Model

    model = Model(args, d_inputs=[args.seq_len, 1, dataset[0][0].shape[-1]]).float()
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    state = {k: v for k, v in state.items() if k.rsplit('.', 1)[-1] not in ('total_ops', 'total_params')}
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def variable_index(variate, names):
    if variate == 'mean':
        return None
    try:
        index = int(variate)
    except ValueError:
        if variate not in names:
            raise ValueError(f'Unknown variable {variate!r}; choose one of {names}')
        index = names.index(variate)
    if not -len(names) <= index < len(names):
        raise ValueError(f'Variable index {index} outside [0, {len(names)-1}]')
    return index


def extract_coordinates(model, dataset, indices, variate=None):
    """Return one [window, time, coordinate] array per displayed block."""
    import torch

    device = next(model.parameters()).device
    values = {}
    with torch.inference_mode():
        for index in indices:
            x, _, marks, _ = dataset[int(index)]
            x = torch.as_tensor(x, dtype=torch.float32, device=device)[None]
            marks = torch.as_tensor(marks, dtype=torch.float32, device=device)[None]
            _, _, _, latents = model(x, marks, return_rep=True, return_latents=True)
            selected = [(LAYERS[0], latents[0])]
            if len(latents) > 1:
                selected.append((LAYERS[1], latents[-1]))
            for label, latent in selected:
                z = latent['koopman_state'][0].cpu().numpy()  # [V, D, time]
                raw = (z.mean(axis=0) if variate is None else z[variate]).T
                if not np.isfinite(raw).all():
                    raise ValueError(f'Non-finite coordinates at window {index}')
                values.setdefault(label, []).append(raw.astype(np.float32))
    return {label: np.stack(windows) for label, windows in values.items()}


def plot_style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    fonts = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams.update({'font.family': 'Times New Roman' if 'Times New Roman' in fonts else 'STIXGeneral',
                         'mathtext.fontset': 'stix', 'font.size': 8.5, 'axes.titlesize': 9.5,
                         'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                         'pdf.fonttype': 42, 'axes.linewidth': .7})
    return plt


def plot_limits(points):
    low, high = points.min(axis=0), points.max(axis=0)
    pad = .05 * np.where(high > low, high - low, 1.)
    return list(zip(low - pad, high + pad))


def phase_axis(ax, points, ratio, title, limits=None, axis_names=None, cmap='cividis'):
    from matplotlib.colors import Normalize
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    segments = np.stack([points[:-1], points[1:]], axis=1)
    line = Line3DCollection(segments, cmap=cmap, norm=Normalize(0, 1), linewidth=1.3)
    line.set_array(np.linspace(0, 1, len(segments)))
    ax.add_collection3d(line)
    ax.scatter(*points[0], s=18, color='#17324D', edgecolor='white', linewidth=.4)
    ax.scatter(*points[-1], s=23, marker='X', color='#D9C76C', edgecolor='white', linewidth=.4)
    limits = limits or plot_limits(points)
    ax.set(xlim=limits[0], ylim=limits[1], zlim=limits[2], title=title)
    if axis_names is None:
        axis_names = [f'PC {i+1} ({ratio[i]:.1%})' for i in range(3)]
    ax.set_xlabel(axis_names[0], labelpad=-3)
    ax.set_ylabel(axis_names[1], labelpad=-3)
    ax.set_zlabel(axis_names[2], labelpad=-4)
    ax.tick_params(pad=-1, labelsize=7)
    ax.set_box_aspect((1, 1, .82))
    ax.view_init(elev=24, azim=-58)
    ax.grid(True, alpha=.3)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis._axinfo['grid'].update(color=(.82, .82, .82, 1), linewidth=.5)
    return line


def save_figure(plt, fig, path, tight=True):
    # Matplotlib's tight bbox can crop 3-D axis labels. Give those figures a fixed canvas.
    fig.savefig(path, bbox_inches='tight' if tight else None, pad_inches=.04)
    plt.close(fig)


def draw_coordinates(states, representative, output, smooth=5, traces=8):
    plt = plot_style()
    output.mkdir(parents=True, exist_ok=True)
    n = len(states)
    width = 7.6 if n > 1 else 4.1
    fig, axes = plt.subplots(1, n, figsize=(width, 3.5), squeeze=False, subplot_kw={'projection': '3d'})
    for ax, (label, raw) in zip(axes[0], representative.items()):
        z = moving_average(raw, smooth)
        mu, basis, ratio = fit_pca(z)
        line = phase_axis(ax, (z - mu) @ basis.T, ratio, label)
    fig.subplots_adjust(left=.04, right=.90, bottom=.24, top=.91, wspace=.16)
    cbar = fig.colorbar(line, cax=fig.add_axes([.35, .105, .30, .025]), orientation='horizontal')
    cbar.set_label('Relative time within input window')
    save_figure(plt, fig, output / 'representation_coordinate.pdf', tight=False)

    fig, axes = plt.subplots(1, n, figsize=(width, 2.7), squeeze=False)
    from matplotlib.colors import LinearSegmentedColormap
    palette = LinearSegmentedColormap.from_list('muted_traces', ('#58758F', '#CBC7BF', '#A86D72'))
    for ax, (label, raw) in zip(axes[0], representative.items()):
        z = moving_average(raw, smooth)
        count = min(traces, z.shape[1])
        for c, color in enumerate(palette(np.linspace(0, 1, count))):
            ax.plot(np.arange(smooth-1, len(raw)), z[:, c], color=color, lw=.85, alpha=.85)
        ax.set(title=label, xlabel='Position within input window', ylabel='Coordinate value')
        ax.grid(alpha=.2)
    fig.tight_layout()
    save_figure(plt, fig, output / 'raw_coordinate_traces.pdf')

    fig, axes = plt.subplots(1, n, figsize=(width, 2.7), squeeze=False)
    for ax, (label, z) in zip(axes[0], states.items()):
        period, energy = spectral_energy(z)
        low, high = np.quantile(energy, [.25, .75], axis=0)
        ax.plot(period, np.median(energy, axis=0), color='#526F7A', lw=1.35)
        ax.fill_between(period, low, high, color='#A8BAC0', alpha=.42, linewidth=0)
        ax.set(xscale='log', title=label, xlabel='Period (time steps)', ylabel='Normalized spectral energy')
        ax.grid(alpha=.2)
    fig.tight_layout()
    save_figure(plt, fig, output / 'frequency_space.pdf')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--horizon', type=int, default=96)
    parser.add_argument('--seed', type=int, default=2021)
    parser.add_argument('--data-root', default='../dataset')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--window', type=int, help='Representative test index; default: closest of eight uniform windows to the center')
    parser.add_argument('--windows', type=int, default=8)
    parser.add_argument('--variate', default='mean', help='mean, column name, or zero-based index')
    parser.add_argument('--smooth', type=int, default=5)
    parser.add_argument('--traces', type=int, default=8)
    parser.add_argument('--output', type=Path, default=Path('outputs/coordinates'))
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--cpu', action='store_true')
    cli = parser.parse_args()
    if cli.traces < 1:
        parser.error('--traces must be positive')
    import torch
    device = torch.device(f'cuda:{cli.gpu}' if torch.cuda.is_available() and not cli.cpu else 'cpu')
    args, dataset, names = load_data(cli.config, cli.horizon, cli.seed, cli.data_root)
    model = checkpoint_model(args, dataset, cli.checkpoint, device)
    indices, rep = sample_windows(len(dataset), cli.windows)
    variable = variable_index(cli.variate, names)
    states = extract_coordinates(model, dataset, indices, variable)
    index = int(indices[rep]) if cli.window is None else cli.window
    if not 0 <= index < len(dataset):
        parser.error(f'--window must be in [0, {len(dataset)-1}]')
    if index in indices:
        representative = {k: z[int(np.where(indices == index)[0][0])] for k, z in states.items()}
    else:
        representative = {k: z[0] for k, z in extract_coordinates(model, dataset, [index], variable).items()}
    draw_coordinates(states, representative, cli.output, cli.smooth, cli.traces)
    print(f'Saved {cli.output}; {cli.variate}, window={index}, spectral windows={indices.tolist()}')


if __name__ == '__main__':
    main()
