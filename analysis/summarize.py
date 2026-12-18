"""Collect saved run metrics into a compact CSV; no runs are selected by error."""
import argparse
import csv
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', help='Parent directory of completed runs')
    parser.add_argument('--output', default='summary.csv')
    cli = parser.parse_args()
    rows = []
    for path in sorted(Path(cli.runs).rglob('metrics.json')):
        train_config = path.parent / 'resolved_config.json'
        eval_config = path.parent / 'evaluation_config.json'
        if train_config.exists() and eval_config.exists():
            print(f'Skipping ambiguous legacy output: {path.parent}', file=sys.stderr)
            continue
        config_path = train_config if train_config.exists() else eval_config
        if not config_path.exists():
            continue
        mode = 'train' if config_path == train_config else 'eval'
        config = json.loads(config_path.read_text())
        metrics = json.loads(path.read_text())
        rows.append({
            'dataset': Path(config['data_path']).stem,
            'history': config['seq_len'], 'horizon': config['pred_len'],
            'seed': config['random_seed'], 'mse': metrics['mse'],
            'mae': metrics['mae'], 'best_epoch': metrics.get('best_epoch'),
            'run': str(path.parent),
            'mode': mode,
            'checkpoint': config.get('checkpoint') or str(path.parent / 'checkpoint.pth'),
        })
    if not rows:
        parser.error('No metrics with matching run configurations were found.')
    output = Path(cli.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Saved {len(rows)} runs to {output}')


if __name__ == '__main__':
    main()
