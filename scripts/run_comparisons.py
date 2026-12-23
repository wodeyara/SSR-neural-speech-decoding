"""
Extract feature sets and reconstruct speech spectrograms from them (matched SSR-versus-bandpass comparisons).

The feature sets, what each of them isolates and the plan of the main analysis are defined in ssr_decoding.experiments.

    export SSR_PATH_BIDS=/path/to/SingleWordProductionDutch-iBIDS
    # main analysis of the paper, one participant (21 configurations, nested selection of the PLS components)
    SSR_PATH_RESULT=results/sub-01 python scripts/run_comparisons.py --pts sub-01 --plan main
    # single comparisons
    python scripts/run_comparisons.py --pts sub-01 sub-02 --sets HG HG_dc SSR_pac BPm_pac --n-comp 8
    python scripts/run_comparisons.py --sets HG SSR_pac --n-comp 8 --causal-stack

Features are cached in SSR_PATH_FEATURES as {pt}{suffix}.npy (existing feature files are reused). Results are written to
SSR_PATH_RESULT with prefix cmp_{set}[_causal]_{ncomp}; existing results are skipped. Combine participants with
merge_results.py and test contrasts with stats_contrasts.py, e.g.

    python scripts/stats_contrasts.py --model HG=cmp_HG_n8 --model SSR=cmp_SSR_pac_n8 --contrast SSR:HG
"""

import argparse

from ssr_decoding import config
from ssr_decoding.experiments import FEATURE_SETS, MAIN_PLAN, ensure_features, result_prefix
from ssr_decoding.reconstruction_minimal import reconstruct


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--pts', nargs='+', default=config.PARTICIPANTS)
    parser.add_argument('--sets', nargs='+', default=['all'], help=f"any of {list(FEATURE_SETS)} or 'all'")
    parser.add_argument(
        '--plan',
        choices=['main'],
        help='run the main analysis (experiments.MAIN_PLAN: feature sets x context); overrides --sets/--causal-stack',
    )
    parser.add_argument(
        '--part', default='1/1', help='i/n: run only every n-th plan item starting at i (to split across machines)'
    )
    parser.add_argument(
        '--reverse',
        action='store_true',
        help='run the plan from the end (a helper machine can work towards a machine running it forwards)',
    )
    parser.add_argument(
        '--n-comp',
        default='nested',
        help="'nested' (inner-CV selection, used in the paper), 'paper' (fixed values of the draft; 8 for new sets), "
        'or an integer used for every set',
    )
    parser.add_argument('--nested-grid', nargs='+', type=int, default=[4, 6, 8, 10, 12])
    parser.add_argument('--inner-folds', type=int, default=3)
    parser.add_argument('--causal-stack', action='store_true', help='stack only past context (no look-ahead)')
    parser.add_argument('--ssr-engine', default='steady_state', choices=['steady_state', 'kalman'])
    parser.add_argument('--n-jobs', type=int, default=4)
    parser.add_argument('--extract-only', action='store_true')
    parser.add_argument('--overwrite-features', action='store_true')
    args = parser.parse_args()

    if args.plan == 'main':
        items = MAIN_PLAN
    else:
        names = list(FEATURE_SETS) if args.sets == ['all'] else args.sets
        items = [(name, args.causal_stack) for name in names]
    i, n_parts = (int(x) for x in args.part.split('/'))
    items = items[i - 1 :: n_parts]
    if args.reverse:
        items = items[::-1]

    names = list(dict.fromkeys(name for name, _ in items))
    for pt in args.pts:
        ensure_features(pt, names, args.ssr_engine, args.n_jobs, args.overwrite_features)
    if args.extract_only:
        return

    for name, causal in items:
        if args.n_comp == 'nested':
            n_comp, selection = list(args.nested_grid), 'nested'
        else:
            n_comp = (FEATURE_SETS[name].n_comp_draft or 8) if args.n_comp == 'paper' else int(args.n_comp)
            selection = f'n{n_comp}'
        prefix = result_prefix(name, causal, selection)
        if (config.results_dir() / f'{prefix}linearResults.npy').exists():
            print(f'=== {prefix} exists, skipping')
            continue
        print(f'=== reconstruct {name} ({"past-only" if causal else "+-200 ms"}) -> {prefix}', flush=True)
        reconstruct(
            args.pts,
            model='PLS',
            n_comp=n_comp,
            feat_suffix=f'{FEATURE_SETS[name].suffix}.npy',
            unstacked=True,
            saveAs=prefix,
            causal_stack=causal,
            inner_folds=args.inner_folds,
        )
    print(f'PLAN_DONE ({len(items)} items, part {args.part})', flush=True)


if __name__ == '__main__':
    main()
