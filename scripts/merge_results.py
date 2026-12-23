"""
Combine per-participant result files (e.g. results/sub-01/cmp_*linearResults.npy, each with a leading participant
axis of length 1) into group files (participants x ...) in participant order, for stats_contrasts.py.

    python scripts/merge_results.py --in results --out results/all
"""

import argparse
from pathlib import Path

import numpy as np

from ssr_decoding import config

SUFFIXES = ('linearResults.npy', 'randomResults.npy', 'nComp.npy')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--in', dest='inp', type=Path, default=config.PROJECT_ROOT / 'results')
    parser.add_argument('--out', type=Path, default=config.PROJECT_ROOT / 'results/all')
    parser.add_argument('--pts', nargs='+', default=config.PARTICIPANTS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    files = {}
    for pt in args.pts:
        for path in (args.inp / pt).glob('cmp_*'):
            if path.name.endswith(SUFFIXES):
                files.setdefault(path.name, {})[pt] = path
    for name, per_pt in sorted(files.items()):
        missing = [pt for pt in args.pts if pt not in per_pt]
        if missing:
            print(f'{name}: missing {missing} -> not merged')
            continue
        merged = np.concatenate([np.load(per_pt[pt]) for pt in args.pts], axis=0)
        np.save(args.out / name, merged)
        if name.endswith('linearResults.npy'):
            print(f'{name}: {merged.shape}, mean r = {merged.mean():.4f}')


if __name__ == '__main__':
    main()
