"""Prepare the inputs and check the outputs of scripts/reproduce.sh."""
import csv
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path
from statistics import mean
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
HORIZONS = (96, 192, 336, 720)
DATA_URL = (
    'https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/'
    '2b66e59ee19dac8f6f19fb5d4997f289fdfea357'
)


def check_file(path, expected_sha):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != expected_sha:
        raise SystemExit(f'Wrong version of {path}. See the data and checkpoint instructions in README.md.')


def prepare_data(data_root, entry):
    path = data_root / entry['file']
    if path.is_file():
        check_file(path, entry['sha256'])
        return
    print(f'Downloading {entry["file"]}', flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        temporary = Path(folder) / path.name
        with urlopen(f'{DATA_URL}/{entry["file"]}', timeout=60) as source, temporary.open('wb') as output:
            shutil.copyfileobj(source, output)
        check_file(temporary, entry['sha256'])
        temporary.replace(path)


def prepare(datasets, data_root, references):
    data = {x['dataset']: x for x in json.loads((ROOT / 'paper/data_fingerprints.json').read_text())}
    for dataset in datasets:
        for horizon in HORIZONS:
            path = ROOT / 'checkpoints' / 'paper' / dataset / f'{horizon}.pth'
            if not path.is_file():
                raise SystemExit(f'Missing {path}. Extract FCIG_paper_checkpoints.zip into the repository.')
            check_file(path, references[dataset, horizon]['checkpoint_sha256'])
    for dataset in datasets:
        prepare_data(data_root, data[dataset])


def summarize(datasets, output, table, references):
    rows, differences = [], []
    for dataset in datasets:
        metrics = []
        for horizon in HORIZONS:
            run_dir = output / dataset / str(horizon)
            path = run_dir / 'eval' / 'metrics.json'
            # Accept evaluation-only output folders from the earlier layout.
            legacy_eval = ((run_dir / 'evaluation_config.json').is_file()
                           and not (run_dir / 'resolved_config.json').exists())
            if not path.exists() and legacy_eval:
                path = run_dir / 'metrics.json'
            measured = json.loads(path.read_text())
            metrics.append(measured)
            for key in ('mse', 'mae'):
                expected = references[dataset, horizon][f'reference_{key}']
                if not abs(measured[key] - expected) < 1e-5:
                    differences.append(f'{dataset} H={horizon} {key}')
        row = {'dataset': table[dataset]['dataset']}
        for key in ('mse', 'mae'):
            row[key] = f'{mean(x[key] for x in metrics):.3f}'
            if row[key] != table[dataset][key]:
                differences.append(f'{dataset} average {key} ({row[key]} vs {table[dataset][key]})')
        rows.append(row)

    report = output / 'table1.csv'
    with report.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['dataset', 'mse', 'mae'])
        writer.writeheader()
        writer.writerows(rows)
    print('\nFCIG Table 1')
    print(f'{"Dataset":<12} {"MSE":>7} {"MAE":>7}')
    for row in rows:
        print(f'{row["dataset"]:<12} {row["mse"]:>7} {row["mae"]:>7}')
    print(f'Results saved to {report}')
    if differences:
        raise SystemExit('Differences from paper: ' + ', '.join(differences))


if __name__ == '__main__':
    action, name, target = sys.argv[1:]
    with (ROOT / 'paper/table1.csv').open(newline='') as handle:
        table = {row['dataset'].lower(): row for row in csv.DictReader(handle)}
    datasets = list(table) if name == 'all' else [name]
    references = {(x['dataset'].lower(), x['horizon']): x for x in
                  json.loads((ROOT / 'paper/checkpoint_verification.json').read_text())}
    if action == 'prepare':
        prepare(datasets, Path(target), references)
    elif action == 'summarize':
        summarize(datasets, Path(target), table, references)
