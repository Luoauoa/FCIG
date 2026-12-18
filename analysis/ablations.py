"""Summarize the three main ablation variants and reproduce the paper's comparisons."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
import math


DATASETS = ('etth1', 'etth2', 'ettm1', 'ettm2', 'electricity', 'weather', 'traffic', 'lorenz63')
NAMES = dict(zip(DATASETS, ('ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'Electricity', 'Weather', 'Traffic', 'Lorenz63')))
VARIANTS = ('full', 'no_kar', 'no_dyn')
LABELS = ('FCIG', 'w/o KAR', 'w/o Dyn')
METRICS = ('mse', 'mae', 'knn_fc', 'ltc')


def read_runs(root, mode):
    rows = []
    for dataset in DATASETS:
        for variant in VARIANTS:
            for folder in (root / dataset / variant).glob('*/*'):
                if not folder.is_dir():
                    continue
                path = folder / 'metrics.json'
                if mode == 'eval':
                    choices = sorted(folder.glob('eval*/metrics.json'), key=lambda p: p.stat().st_mtime)
                    if not choices:
                        continue
                    path = choices[-1]
                if not path.is_file():
                    continue
                data = json.loads(path.read_text())
                geom = data.get('geometry')
                if geom is None:
                    raise ValueError(f'{path} was not evaluated with --geometry')
                rows.append(dict(dataset=dataset, variant=variant, seed=int(folder.parent.name),
                                 horizon=int(folder.name), mse=data['mse'], mae=data['mae'],
                                 knn_fc=geom['knn_results']['midblock_coord_summary']['knn_fc_ratio'],
                                 ltc=geom['ltc']['ltc']))
    return rows


def normalize(rows):
    result = []
    keys = set()
    for row in rows:
        row = dict(row)
        row['horizon'], row['seed'] = int(row['horizon']), int(row['seed'])
        if row['dataset'] not in DATASETS or row['variant'] not in VARIANTS:
            raise ValueError(f'Unknown dataset/variant: {row}')
        key = tuple(row[k] for k in ('dataset', 'variant', 'horizon', 'seed'))
        if key in keys:
            raise ValueError(f'Duplicate run: {key}')
        keys.add(key)
        for metric in METRICS:
            row[metric] = float(row[metric])
            if not math.isfinite(row[metric]):
                raise ValueError(f'Non-finite {metric} in {key}')
        result.append(row)
    if not result:
        raise ValueError('No completed runs found')
    return result


def summarize(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    output = []
    for key, group in groups.items():
        out = dict(zip(keys, key), n=len(group))
        for metric in METRICS:
            vals = [row[metric] for row in group]
            out[metric + '_mean'] = mean(vals)
            out[metric + '_std'] = stdev(vals) if len(vals) > 1 else 0.0
        output.append(out)
    return sorted(output, key=lambda r: (DATASETS.index(r['dataset']), r.get('horizon', 0),
                                         VARIANTS.index(r['variant'])))


def aggregate(rows):
    # Do not mix incomplete or differently sampled variants in a comparison.
    for dataset in [d for d in DATASETS if any(row['dataset'] == d for row in rows)]:
        settings = [{(r['seed'], r['horizon']) for r in rows
                     if r['dataset'] == dataset and r['variant'] == v} for v in VARIANTS]
        seeds = {s for s, _ in settings[0]}
        horizons = {h for _, h in settings[0]}
        expected = {(s, h) for s in seeds for h in horizons}
        if not expected or any(s != expected for s in settings):
            raise ValueError(f'{dataset}: the three variants must cover the same seeds and horizons')
        print(f'{NAMES[dataset]}: seeds {sorted(seeds)}, horizons {sorted(horizons)}')
    by_horizon = summarize(rows, ('dataset', 'horizon', 'variant'))
    groups = defaultdict(list)
    for row in rows:
        groups[row['dataset'], row['variant'], row['seed']].append(row)
    # Average horizons within each seed, then calculate the sample SD across seeds.
    per_seed = [dict(dataset=d, variant=v, seed=s, **{m: mean(r[m] for r in group) for m in METRICS})
                for (d, v, s), group in groups.items()]
    return by_horizon, summarize(per_seed, ('dataset', 'variant'))


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(rows, metrics, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib import font_manager

    fonts = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams.update({'font.family': 'Times New Roman' if 'Times New Roman' in fonts else 'STIXGeneral',
                         'font.size': 10, 'pdf.fonttype': 42, 'axes.spines.top': False,
                         'axes.spines.right': False})
    values = {(r['dataset'], r['variant']): r for r in rows}
    datasets = [d for d in DATASETS if (d, 'full') in values]
    x = np.arange(len(datasets))
    fig, axes = plt.subplots(1, len(metrics), figsize=(max(7, 1.1 * len(datasets) * len(metrics)), 3.8), squeeze=False)
    colors = ('#355C7D', '#F67280', '#2A9D8F')
    for ax, metric in zip(axes[0], metrics):
        baseline = [values[d, 'full'][metric + '_mean'] for d in datasets]
        tops, bottoms = [], []
        for i, (variant, label, color) in enumerate(zip(VARIANTS, LABELS, colors)):
            means = [values[d, variant][metric + '_mean'] for d in datasets]
            errors = [values[d, variant][metric + '_std'] for d in datasets]
            centers = x + (i - 1) * 0.24
            ax.bar(centers, means, .22, yerr=errors, label=label,
                   color=color, edgecolor='0.2', linewidth=.45, capsize=2)
            tops.extend(a+b for a,b in zip(means, errors))
            bottoms.extend(a-b for a,b in zip(means, errors))
            if metric in ('mse', 'mae') and i:
                for pos, value, error, base in zip(centers, means, errors, baseline):
                    if base != 0:
                        ax.annotate(f'{100*(value/base-1):+.1f}%', (pos, value+error),
                                    xytext=(0, 3 if i == 1 else 11), textcoords='offset points',
                                    ha='center', va='bottom', fontsize=8,
                                    color=('#A63346' if i == 1 else '#146B60'))
        if metric in ('mse', 'mae'):
            low, high = min(bottoms), max(tops)
            pad = max(high-low, 1e-6)
            ax.set_ylim(max(0, low-.12*pad), high+.23*pad)
        ax.set_title({'mse': 'MSE', 'mae': 'MAE', 'knn_fc': 'KNN-FC (ratio)', 'ltc': 'LTC'}[metric])
        ax.set_xticks(x, [NAMES[d] for d in datasets], rotation=28, ha='right')
        ax.set_ylabel('Mean over horizons')
        ax.grid(axis='y', alpha=.18)
        ax.set_axisbelow(True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .90))
    fig.savefig(output, bbox_inches='tight', pad_inches=.04)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--csv', type=Path, help='Per-seed CSV; by default use paper/ablation_runs.csv')
    source.add_argument('--results', type=Path, help='Output root from scripts/ablation.sh')
    parser.add_argument('--mode', choices=('train', 'eval'), default='train')
    parser.add_argument('--output', type=Path, default=Path('outputs/ablation/summary'))
    args = parser.parse_args()
    if args.results:
        rows = read_runs(args.results, args.mode)
    else:
        path = args.csv or Path(__file__).resolve().parents[1] / 'paper/ablation_runs.csv'
        with path.open(newline='') as handle:
            rows = list(csv.DictReader(handle))
    by_horizon, average = aggregate(normalize(rows))
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / 'summary_by_horizon.csv', by_horizon)
    write_csv(args.output / 'summary_avg_horizon.csv', average)
    plot(average, ('mse', 'mae'), args.output / 'forecast_comparison.pdf')
    plot(average, ('knn_fc', 'ltc'), args.output / 'geometry_comparison.pdf')
    print(f'Saved {args.output}')


if __name__ == '__main__':
    main()
