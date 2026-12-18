"""Plot changes in forecasting and geometry relative to zero KAR weight."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from coordinates import plot_style, save_figure


METRICS = ('mse', 'knn_fc', 'ltc')
DATASETS = ('etth1', 'weather', 'lorenz63')
WEIGHTS = (0., .005, .01, .025, .05, .1)


def read_runs(root):
    groups = defaultdict(list)
    for path in root.glob('*/*/*/*/metrics.json'):
        dataset, weight, seed, horizon = path.relative_to(root).parts[:4]
        data = json.loads(path.read_text())
        geom = data['geometry']
        record = dict(seed=int(seed), mse=data['mse'],
                      knn_fc=geom['knn_results']['midblock_coord_summary']['knn_fc_ratio'],
                      ltc=geom['ltc']['ltc'])
        groups[dataset, float(weight), int(horizon)].append(record)
    for (dataset, weight, horizon), group in groups.items():
        baseline = groups.get((dataset, 0., horizon), [])
        if len({r['seed'] for r in group}) != len(group):
            raise ValueError(f'Duplicate seed for {dataset}, {weight}, H={horizon}')
        if sorted(r['seed'] for r in group) != sorted(r['seed'] for r in baseline):
            raise ValueError(f'Seed mismatch against zero KAR: {dataset}, {weight}, H={horizon}')
    return [dict(dataset=d, weight=w, horizon=h, n=len(group),
                 **{m: mean(r[m] for r in group) for m in METRICS})
            for (d, w, h), group in groups.items()]


def draw(rows, output):
    plt = plot_style()
    data = {(r['dataset'], float(r['weight']), int(r['horizon'])): r for r in rows}
    datasets = [d for d in DATASETS if any(k[0] == d for k in data)]
    if not datasets:
        raise ValueError('No completed sweep results')
    fig, axes = plt.subplots(len(datasets), len(METRICS), figsize=(8.2, 2.3*len(datasets)), squeeze=False)
    for row, d in enumerate(datasets):
        horizons = sorted({h for ds, w, h in data if ds == d})
        weights = sorted({w for ds, w, h in data if ds == d})
        if 0. not in weights or any((d,w,h) not in data for w in weights for h in horizons):
            raise ValueError(f'Incomplete sweep for {d}; expected the same horizons at each weight, including zero')
        ticks = np.arange(len(weights))
        for col, metric in enumerate(METRICS):
            ax = axes[row, col]
            traces = []
            for h in horizons:
                baseline = float(data[d, 0., h][metric])
                trace = [100*(float(data[d,w,h][metric])/baseline-1) for w in weights]
                traces.append(trace)
                ax.plot(ticks, trace, marker='o', markersize=2, lw=.85, alpha=.7, label=f'H={h}')
            ax.plot(ticks, np.mean(traces, axis=0), color='#202735', marker='o', markersize=3, lw=1.6, label='Mean')
            ax.axhline(0, color='.62', lw=.6, ls='--')
            ax.grid(alpha=.16)
            ax.set_xticks(ticks, [f'{w:g}' for w in weights])
            if row == 0: ax.set_title({'mse':'MSE','knn_fc':'KNN-FC','ltc':'LTC'}[metric])
            if col == 0: ax.set_ylabel({'etth1':'ETTh1','weather':'Weather','lorenz63':'Lorenz63'}[d]+'\nChange (%)')
            if row == len(datasets)-1: ax.set_xlabel('KAR weight')
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=len(labels), frameon=False)
    fig.tight_layout(rect=(0,0,1,.94))
    output.parent.mkdir(parents=True, exist_ok=True)
    save_figure(plt,fig,output)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, help='Fresh outputs from scripts/kar_sweep.sh; default: archival reference')
    parser.add_argument('--output', type=Path, default=Path('outputs/kar_sweep/kar_sensitivity.pdf'))
    args=parser.parse_args()
    if args.results:
        rows=read_runs(args.results)
    else:
        with (Path(__file__).resolve().parents[1]/'paper/kar_sweep.csv').open() as f:
            rows=list(csv.DictReader(f))
    draw(rows,args.output)
    print(f'Saved {args.output}')

if __name__ == '__main__':
    main()
