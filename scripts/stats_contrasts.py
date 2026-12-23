"""
Planned-contrast statistics for the speech-reconstruction results, as described in the paper:

* For every participant, fold and Mel bin the reconstruction correlation r is Fisher
  z-transformed and averaged over the 23 Mel bins -> one value per fold.
* Configurations are evaluated on identical folds, so each contrast uses paired fold-level
  differences, averaged within participant.
* Group level (participants are the unit of analysis, n = 10): one-sample t-test of the
  participant-mean differences (= paired t-test), Benjamini-Hochberg FDR over the contrasts.
* Within participant: corrected resampled t-test (Nadeau & Bengio, 2003) over the k = 10 folds,
  variance inflated by (1/k + n_test/n_train); BH-FDR over participants for every contrast.

Usage
-----
    # contrast families of the main analysis, with the table of the paper
    python scripts/stats_contrasts.py --results results/all --preset main --latex paper/tables/main_contrasts.tex
    # the six contrasts of the draft (--preset paper) or any others
    python scripts/stats_contrasts.py
    python scripts/stats_contrasts.py --results ./results \
        --model HG=res_final_bandpass_hg --model SSR=res_PCA_SSPEfeat --contrast SSR:HG

Each --model maps a short name to the prefix of a {prefix}linearResults.npy file written by
reconstruction_minimal.reconstruct (shape participants x folds x mel bins).
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests

from ssr_decoding import config
from ssr_decoding.experiments import result_prefix

PAPER_MODELS = {
    'HG': 'res_final_bandpass_hg',
    'HG_LP': 'res_final_bandpass_hg_lp',
    'SSR_amp': 'res_onlyAMP_SSPEfeat',
    'SSR_phase': 'res_PHASE_SSPEfeat',
    'SSR_pac': 'res_PCA_SSPEfeat',
}
PAPER_CONTRASTS = [
    ('HG_LP', 'HG'),
    ('SSR_amp', 'HG'),
    ('SSR_phase', 'SSR_amp'),
    ('SSR_phase', 'HG_LP'),
    ('SSR_pac', 'SSR_phase'),
    ('SSR_pac', 'HG_LP'),
]


# Main analysis (run_comparisons.py --plan main). Keys: 'SET@past' (past-only context) or 'SET@sym' (+-200 ms).
# Contrasts are grouped into families; BH-FDR is applied within each family.
# fmt: off
MAIN_FAMILIES = {
    'A. causal pipeline (past-only context): SSR vs buffered bandpass': [
        ('HG_LP_buf@past', 'HG_buf@past'), ('SSR_amp@past', 'HG_buf@past'), ('SSR_amp@past', 'HG_LPamp_buf@past'),
        ('SSR_phase@past', 'SSR_amp@past'), ('SSR_phase@past', 'HG_LP_buf@past'), ('SSR_pac@past', 'SSR_phase@past'),
        ('SSR_pac@past', 'HG_LP_PAC_buf@past'), ('HG_LP_PAC_buf@past', 'HG_LP_buf@past')],
    'B. estimator at matched frequencies (past-only)': [
        ('SSR_amp@past', 'BPm_amp_buf@past'), ('SSR_phase@past', 'BPm_phase_buf@past'),
        ('SSR_pac@past', 'BPm_pac_buf@past')],
    'C. causal SSR vs offline Verwoert bandpass (past-only) and cost of causal bandpass': [
        ('SSR_amp@past', 'HG_vw@past'), ('SSR_phase@past', 'HG_LP_vw@past'), ('SSR_pac@past', 'HG_LP_PAC_vw@past'),
        ('HG_buf@past', 'HG_vw@past'), ('HG_LP_buf@past', 'HG_LP_vw@past')],
    # The +-200 ms context is evaluated for the offline pipeline only, as the link to the original
    # framework of Verwoert et al.; the causal pipelines use past-only context throughout.
    'D. temporal context, offline bandpass (past-only minus +-200 ms)': [
        ('HG_vw@past', 'HG_vw@sym'), ('HG_LP_vw@past', 'HG_LP_vw@sym')],
    'E. phase-resolved PAC': [
        ('SSR_pacc@past', 'SSR_pac@past'), ('HG_LP_PACc_buf@past', 'HG_LP_PAC_buf@past')],
}
# fmt: on


# fmt: off
_SET_LABELS = {
    'HG_buf': 'BP: HG', 'HG_LPamp_buf': 'BP: HG + LP amp.', 'HG_LP_buf': 'BP: HG + LP',
    'HG_LP_PAC_buf': 'BP: HG + LP + PAC', 'HG_LP_PACc_buf': 'BP: HG + LP + PAC (phase-resolved)',
    'SSR_amp': 'SSR: amp.', 'SSR_phase': 'SSR: amp. + phase', 'SSR_pac': 'SSR: amp. + phase + PAC',
    'SSR_pacc': 'SSR: amp. + phase + PAC (phase-resolved)',
    'BPm_amp_buf': 'matched BP: amp.', 'BPm_phase_buf': 'matched BP: amp. + phase',
    'BPm_pac_buf': 'matched BP: amp. + phase + PAC',
    'HG_vw': 'offline BP: HG', 'HG_LP_vw': 'offline BP: HG + LP', 'HG_LP_PAC_vw': 'offline BP: HG + LP + PAC',
}
# fmt: on


def label(key):
    """Row label of a 'SET@context' key in the LaTeX table."""
    name, _, ctx = key.partition('@')
    return _SET_LABELS.get(name, name) + (' ($\\pm$200\\,ms)' if ctx == 'sym' else '')


def latex_rows(fam, rows):
    """LaTeX table rows of one contrast family, headed by the name of the family."""
    fam_tex = fam.replace('+-', '$\\pm$')
    out = [f'\\multicolumn{{6}}{{l}}{{\\textit{{{fam_tex}}}}} \\\\']
    for r in rows:
        p = f'{r["p"]:.3f}' if r['p'] >= 0.001 else '$<$0.001'
        pf = f'{r["p_fdr"]:.3f}' if r['p_fdr'] >= 0.001 else '$<$0.001'
        out.append(
            f'\\quad {label(r["a"])} $-$ {label(r["b"])} & ${r["delta_r"]:+.3f}$ & '
            f'$[{r["delta_r_ci_low"]:+.3f}, {r["delta_r_ci_high"]:+.3f}]$ & '
            f'${r["t"]:+.2f}$ & {p} / {pf} & {r["n_better"]}/{r["n_participants"]} \\\\'
        )
    return out


def write_latex(path, rows):
    """Write the contrast table of the paper; `rows` are the lines returned by latex_rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        '% generated by stats_contrasts.py --preset main\n\\begin{tabular}{lccccc}\n\\toprule\n'
        '\\textbf{Contrast} & $\\boldsymbol{\\Delta r}$ & \\textbf{95\\% CI} & $\\boldsymbol{t(9)}$ & '
        '$\\boldsymbol{p}$ / $\\boldsymbol{p_{\\mathrm{FDR}}}$ & \\textbf{Better} \\\\\n\\midrule\n'
        + '\n'.join(rows)
        + '\n\\bottomrule\n\\end{tabular}\n'
    )


def write_csv(path, rows):
    """Write all statistics except the participant-level differences."""
    fields = [k for k in rows[0] if k != 'delta_r_participants']
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def fold_z(all_res):
    """(participants, folds, bins) r -> (participants, folds) bin-averaged Fisher z."""
    r = np.clip(np.asarray(all_res, float), -0.999999, 0.999999)
    return np.arctanh(r).mean(axis=2)


def corrected_resampled_ttest(d, test_train_ratio=1 / 9):
    """Nadeau & Bengio (2003) corrected resampled t-test on k fold-wise differences d."""
    d = np.asarray(d, float)
    k = len(d)
    var = np.var(d, ddof=1)
    if var == 0:
        return np.nan, 1.0
    t = d.mean() / np.sqrt((1.0 / k + test_train_ratio) * var)
    p = 2 * stats.t.sf(np.abs(t), df=k - 1)
    return t, p


def run_contrasts(results, contrasts, alpha=0.05, test_train_ratio=1 / 9):
    """
    Test paired differences between feature sets.

    Parameters
    ----------
    results : dict
        Reconstruction correlations (participants, folds, bins) of every feature set.
    contrasts : list of (a, b)
        Every contrast tests a - b.
    alpha : float
        Significance level of the within-participant tests.
    test_train_ratio : float
        n_test / n_train of the cross-validation, for corrected_resampled_ttest.

    Returns
    -------
    list of dict, one per contrast
    """
    rows = []
    for a, b in contrasts:
        za, zb = fold_z(results[a]), fold_z(results[b])
        d = za - zb  # (participants, folds)
        d_part = d.mean(axis=1)
        t, p = stats.ttest_1samp(d_part, 0.0)
        dr = np.mean(results[a], axis=(1, 2)) - np.mean(results[b], axis=(1, 2))
        within = [corrected_resampled_ttest(d[i], test_train_ratio) for i in range(d.shape[0])]
        p_within = np.array([w[1] for w in within])
        p_within_fdr = multipletests(np.nan_to_num(p_within, nan=1.0), method='fdr_bh')[1]
        half = stats.t.ppf(0.975, len(dr) - 1) * np.std(dr, ddof=1) / np.sqrt(len(dr))
        rows.append(
            dict(
                contrast=f'{a} - {b}',
                a=a,
                b=b,
                mean_r_a=float(np.mean(results[a])),
                mean_r_b=float(np.mean(results[b])),
                delta_r=float(dr.mean()),
                delta_r_ci_low=float(dr.mean() - half),
                delta_r_ci_high=float(dr.mean() + half),
                delta_z=float(d_part.mean()),
                t=float(t),
                df=len(d_part) - 1,
                p=float(p),
                n_better=int(np.sum(d_part > 0)),
                n_participants=len(d_part),
                n_sig_better=int(np.sum((p_within_fdr < alpha) & (d_part > 0))),
                n_sig_worse=int(np.sum((p_within_fdr < alpha) & (d_part < 0))),
                delta_r_participants=dr.tolist(),
            )
        )
    p_fdr = multipletests([r['p'] for r in rows], method='fdr_bh')[1]
    for r, pf in zip(rows, p_fdr):
        r['p_fdr'] = float(pf)
    return rows


def format_table(rows):
    """Plain-text table of the results of run_contrasts."""
    head = (
        f'{"contrast":34s} {"mean r (a)":>10s} {"mean r (b)":>10s} {"dr":>8s} {"95% CI of dr":>18s} '
        f'{"t(df)":>10s} {"p":>8s} {"p_FDR":>8s}  better (sig+/sig-)'
    )
    lines = [head, '-' * len(head)]
    for r in rows:
        lines.append(
            f'{r["contrast"]:34s} {r["mean_r_a"]:10.4f} {r["mean_r_b"]:10.4f} {r["delta_r"]:+8.4f} '
            f'[{r["delta_r_ci_low"]:+.4f}, {r["delta_r_ci_high"]:+.4f}] '
            f'{r["t"]:+6.2f}({r["df"]})  {r["p"]:8.4f} {r["p_fdr"]:8.4f}  '
            f'{r["n_better"]}/{r["n_participants"]} ({r["n_sig_better"]}/{r["n_sig_worse"]})'
        )
    return '\n'.join(lines)


def run_main_preset(args):
    """Contrast families of the main analysis; BH-FDR within every family."""
    all_rows, tex = [], []
    for family, contrasts in MAIN_FAMILIES.items():
        files = {}
        for key in sorted({key for contrast in contrasts for key in contrast}):
            name, _, context = key.partition('@')
            files[key] = args.results / f'{result_prefix(name, causal_stack=context == "past")}linearResults.npy'
        missing = [key for key, path in files.items() if not path.exists()]
        if missing:
            print(f'\n{family}: missing results for {missing}, skipped')
            continue
        rows = run_contrasts({key: np.load(path) for key, path in files.items()}, contrasts)
        print(f'\n{family}  (BH-FDR within family)')
        print(format_table(rows))
        all_rows += [dict(row, family=family) for row in rows]
        tex += latex_rows(family, rows)
    if args.latex:
        write_latex(args.latex, tex)
    if args.csv and all_rows:
        write_csv(args.csv, all_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--results', type=Path, default=config.results_dir())
    parser.add_argument('--model', action='append', default=[], help='NAME=prefix')
    parser.add_argument('--contrast', action='append', default=[], help='A:B (tests A - B)')
    parser.add_argument('--csv', type=Path, help='optional path to write the table as CSV')
    parser.add_argument('--latex', type=Path, help='optional path for the LaTeX table (--preset main)')
    parser.add_argument(
        '--preset',
        choices=['paper', 'main'],
        default='paper',
        help="'paper': the six contrasts of the draft; 'main': contrast families of the main analysis",
    )
    args = parser.parse_args()

    if args.preset == 'main' and not args.model:
        run_main_preset(args)
        return
    models = dict(m.split('=', 1) for m in args.model) if args.model else PAPER_MODELS
    contrasts = [tuple(c.split(':', 1)) for c in args.contrast] if args.contrast else PAPER_CONTRASTS
    needed = sorted({name for contrast in contrasts for name in contrast})
    rows = run_contrasts({m: np.load(args.results / f'{models[m]}linearResults.npy') for m in needed}, contrasts)
    print(format_table(rows))
    if args.csv:
        write_csv(args.csv, rows)


if __name__ == '__main__':
    main()
