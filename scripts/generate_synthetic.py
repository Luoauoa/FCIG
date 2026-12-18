"""Generate the exact Lorenz63 and Van der Pol trajectories used in the paper."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.lorenz63 import simulate_lorenz63
from utils.van_der_pol import simulate_van_der_pol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', default='../dataset')
    args = parser.parse_args()
    datasets = {
        'lorenz/lorenz63.npz': simulate_lorenz63(50000, burn_in=2000),
        'vander/vander.npz': simulate_van_der_pol(10000),
    }
    for filename, series in datasets.items():
        path = Path(args.data_root) / filename
        if path.exists():
            with np.load(path, allow_pickle=False) as existing:
                if not np.array_equal(existing['series'], series):
                    raise ValueError(f'{path} exists with a different trajectory')
            print(f'Already matches: {path}')
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, series=series)
            print(f'Saved {path}: {series.shape}')


if __name__ == '__main__':
    main()
