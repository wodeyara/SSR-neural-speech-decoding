"""
Inputs for the paper figures that need more than the committed result files (see paper_figures.py):

* SSR amplitude features of every participant (oscillator-level figures), and
* the reconstructed spectrograms of the main analysis, recomputed with the number of PLS components that the nested
  cross-validation chose in every outer fold (results/sub-XX/cmp_<set>_causal_nestednComp.npy). This reproduces the
  predictions of the main analysis exactly without repeating the inner selection; the script checks that the
  reconstruction correlations match the committed linearResults.

    export SSR_PATH_BIDS=/path/to/SingleWordProductionDutch-iBIDS
    python scripts/figure_inputs.py --pts sub-01 ... --out <folder for the predicted spectrograms>

Predicted spectrograms (~5 MB each) are written to --out as {pt}_fig_<set>_causal_predicted_spec.npy.
"""

import argparse
import os
from pathlib import Path

import numpy as np

from ssr_decoding import config
from ssr_decoding.experiments import FEATURE_SETS, ensure_features, result_prefix
from ssr_decoding.reconstruction_minimal import reconstruct

DEFAULT_SETS = ['SSR_pac', 'HG_LP_PAC_buf']


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--pts', nargs='+', default=config.PARTICIPANTS)
    parser.add_argument('--sets', nargs='+', default=DEFAULT_SETS)
    parser.add_argument(
        '--results',
        type=Path,
        default=config.PROJECT_ROOT / 'results',
        help='folder with sub-XX/cmp_* files of the main analysis',
    )
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--n-jobs', type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ['SSR_PATH_RESULT'] = str(args.out)  # where reconstruct() writes
    for pt in args.pts:
        ensure_features(pt, ['SSR_amp', *args.sets], n_jobs=args.n_jobs)
        for name in args.sets:
            prefix = f'fig_{name}_causal'
            if (args.out / f'{pt}_{prefix}_predicted_spec.npy').exists():
                print(f'[{pt}] {prefix} exists, skipping')
                continue
            committed = args.results / pt / result_prefix(name, causal_stack=True)
            result, _ = reconstruct(
                [pt],
                fold_n_comp=np.load(f'{committed}nComp.npy'),
                feat_suffix=f'{FEATURE_SETS[name].suffix}.npy',
                unstacked=True,
                saveAs=prefix,
                causal_stack=True,
            )
            diff = np.max(np.abs(result - np.load(f'{committed}linearResults.npy')))
            print(f'[{pt}] {name}: mean r {result.mean():.6f}, max |r - committed| = {diff:.2e}', flush=True)


if __name__ == '__main__':
    main()
