"""
SOMATA initialisation of one example channel (paper figure on parameter initialisation).

    export SSR_PATH_BIDS=/path/to/SingleWordProductionDutch-iBIDS   # only needed for --fit
    python scripts/plot_somata_example.py --fit                     # rerun the SOMATA search (needs somata)
    python scripts/plot_somata_example.py --plot                    # figure from the saved fit

--fit runs the iterative SOMATA search (notebookfunctions.run_somata_single_channel: first 10 s, detrended, all 50 Hz
harmonics notched, up to 7 oscillators) for one channel, applies the same model-selection rule
(notebookfunctions.select_somata_model), checks that the selected model reproduces the committed
somata_results/{pt}_somata_results.json, and saves the multitaper spectrum of the segment, the theoretical spectra of
the selected oscillators and the log-likelihood of every iteration to results/somata_example_{pt}_ch{ch:03d}.npz.

--plot draws
  A  spectrum of the 10 s segment with the theoretical spectra of the selected oscillators;
  B  log-likelihood of the model after each iteration, with the oscillator added at that iteration, the knee
     point and the selected model.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ssr_decoding import config
from ssr_decoding import extract_features as ef
from ssr_decoding import figstyle as fs
from ssr_decoding import notebookfunctions as nf

PT, CH = 'sub-01', 29  # also the example channel of the filter figure


def fit_file(pt, ch):
    """File with the saved SOMATA search of a channel."""
    return config.PROJECT_ROOT / 'results' / f'somata_example_{pt}_ch{ch:03d}.npz'


def fit(pt, ch):
    """Run the SOMATA search for one channel, compare it with the committed result and save it (--fit)."""
    from somata.multitaper import fast_psd_multitaper
    from somata.oscillator_search import IterativeOscillatorModel
    from somata.oscillator_search.helper_functions import get_knee

    y = nf.get_eeg(pt)[:, ch]
    search = IterativeOscillatorModel(y, ef.sr, noise_start=None, osc_range=7)
    search.iterate(freq_res=1, plot_fit=False, verbose=False)
    knee = int(get_knee(search.ll))
    sel, model = nf.select_somata_model(search)
    psd, f_psd = fast_psd_multitaper(y, ef.sr, 0, ef.sr / 2, 1)
    h, f_osc = model.oscillator_spectra('theoretical')
    ref = nf.load_somata_results(pt)[ch]
    same = len(ref['freqs']) == len(model.freq) and np.allclose(ref['freqs'], model.freq, atol=1e-6)
    print(
        f'{pt} ch {ch}: knee at {knee + 1} oscillators, selected {sel + 1}; frequencies '
        f'{np.round(model.freq, 1).tolist()} Hz; committed SOMATA result reproduced: {same}'
    )
    added = [float(np.atleast_1d(m.freq)[-1]) for m in search.fitted_osc]
    np.savez(
        fit_file(pt, ch),
        f_psd=np.asarray(f_psd).ravel(),
        psd=np.asarray(psd).ravel(),
        f_osc=np.asarray(f_osc).ravel(),
        h_osc=np.array([np.asarray(x).ravel() for x in h]),
        freqs=np.asarray(model.freq, float),
        damping=np.asarray(model.a, float).ravel(),
        sigma2=np.asarray(model.sigma2, float).ravel(),
        R=float(np.asarray(model.R).ravel()[0]),
        ll=np.asarray(search.ll, float),
        added=np.array(added),
        knee=knee,
        selected=sel,
        reproduced=same,
    )


def plot(pt, ch, out):
    """Figure from the saved search (--plot)."""
    fs.apply()
    d = np.load(fit_file(pt, ch))
    fig, (axA, axB) = plt.subplots(
        1,
        2,
        figsize=(fs.W, 4.6),
        gridspec_kw=dict(width_ratios=[1.65, 1], wspace=0.3, left=0.075, right=0.985, top=0.88, bottom=0.14),
    )
    fmax = 250
    m = d['f_psd'] <= fmax
    axA.axvspan(70, 170, color=fs.BLUE, alpha=0.06, lw=0)
    axA.plot(d['f_psd'][m], 10 * np.log10(d['psd'][m]), color=fs.INK, lw=1.1, label='Recorded signal')
    mo = d['f_osc'] <= fmax
    for j, (f, h) in enumerate(sorted(zip(d['freqs'], d['h_osc']), key=lambda t: t[0])):
        db = 10 * np.log10(h[mo])
        axA.plot(d['f_osc'][mo], db, color=fs.BLUE, lw=2, label='SSR oscillators' if j == 0 else None)
        k = np.argmin(np.abs(d['f_osc'][mo] - f))
        axA.annotate(
            f'{f:.1f} Hz',
            (f, db[k]),
            xytext=(7, -2) if j == 0 else (0, 7),
            textcoords='offset points',
            ha='left' if j == 0 else 'center',
            va='bottom',
            fontsize=fs.ANNOT,
            color=fs.BLUE,
        )
    axA.axhline(10 * np.log10(2 * d['R']), color=fs.INK2, ls='--', lw=1.4, label='Observation noise')
    axA.set_xlim(0, fmax)
    y0, y1 = axA.get_ylim()
    axA.set_ylim(y0, y1 + 0.08 * (y1 - y0))
    axA.text(
        120, axA.get_ylim()[1] - 0.02 * (y1 - y0), 'High gamma', ha='center', va='top', fontsize=fs.ANNOT, color=fs.INK2
    )
    axA.set_xlabel('Frequency (Hz)')
    axA.set_ylabel('Power (dB)')
    axA.legend(loc='upper right', bbox_to_anchor=(1.0, 0.93))

    n = np.arange(1, len(d['ll']) + 1)
    ll = d['ll'] / 1000
    axB.plot(n, ll, '-o', color=fs.INK2, ms=6, lw=1.6, mec=fs.SURF, mew=1, zorder=2)
    for i, (x, f) in enumerate(zip(n, d['added'])):
        last = i == len(n) - 1
        axB.annotate(
            f'{f:.1f}',
            (x, ll[i]),
            xytext=(-8, 4) if last else (9, -12),
            textcoords='offset points',
            ha='right' if last else 'left',
            va='bottom' if last else 'center',
            fontsize=fs.ANNOT,
            color=fs.INK2,
        )
    s = int(d['selected'])
    axB.plot(n[s], ll[s], 'o', ms=12, color=fs.BLUE, mec=fs.SURF, mew=1.2, zorder=3, label='Selected model')
    k = int(d['knee'])
    if k != s:
        axB.plot(n[k], ll[k], 'o', ms=12, mfc='none', mec=fs.INK, mew=1.6, zorder=3, label='Knee point')
    lo, hi = ll.min(), ll.max()
    axB.set_ylim(lo - 0.12 * (hi - lo), hi + 0.08 * (hi - lo))
    axB.set_xticks(n)
    axB.set_xlabel('Number of oscillators')
    axB.set_ylabel(r'Log-likelihood ($\times 10^3$)')
    axB.legend(loc='lower right')
    fs.panel(axA, 'A', 'Spectrum and fitted oscillators', dx=-52)
    fs.panel(axB, 'B', 'Model selection', dx=-62)
    fs.save(fig, out)
    plt.close(fig)
    print(f'wrote {out}.svg/.pdf/.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--fit', action='store_true', help='run and save the SOMATA search')
    parser.add_argument('--plot', action='store_true', help='figure from the saved search')
    parser.add_argument('--pt', default=PT)
    parser.add_argument('--ch', type=int, default=CH)
    parser.add_argument(
        '--out',
        type=Path,
        default=config.PROJECT_ROOT / 'paper/images/somata_example',
        help='output file without extension; .svg, .pdf and .png are written',
    )
    args = parser.parse_args()
    if args.fit:
        fit(args.pt, args.ch)
    if args.plot:
        plot(args.pt, args.ch, args.out)


if __name__ == '__main__':
    main()
