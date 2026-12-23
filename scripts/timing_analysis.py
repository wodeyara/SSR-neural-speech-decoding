"""
Timing of the feature pipelines and of the speech information in the neural signal.

Three analyses (results in results/timing or --out, figure in paper/images/timing_overview.svg/.pdf/.png):

--kernels   Temporal footprint of every high-gamma pipeline, measured with the actual feature code: a synthetic
            signal with short (30 ms) high-gamma bursts on white noise is passed through extractHG (buffered
            causal, offline; the saved kernels also contain the causal FIR of an earlier version of the analysis,
            which the figure does not show) and through the steady-state SSR filters of all channels of one
            participant. The burst-triggered average of the feature, as a function of (window centre - burst
            centre), shows when a feature responds to neural activity. Summed over the stacked context windows this
            gives the stretch of neural activity that the decoder sees for one audio frame.

--lag       Where the information is (per participant). Features are computed offline with zero-phase filters,
            so that they have no delay: window-mean low-passed voltage (LMP) and band amplitudes from 1 to 170 Hz.
            (a) A linear decoder using ONE 50 ms window per channel at lag L relative to the audio frame
                reconstructs the spectrogram (10 contiguous folds); r as a function of band and lag.
            (b) The usual 9-window, 400 ms context (PLS, 8 components) is slid along the lag axis; r as a function
                of the centre of the context window. Centre -200 ms is the past-only context, 0 the +-200 ms one.
            (c) Autocorrelation of the log-mel spectrogram (how slowly the target changes).

--speed     Cost per 10 ms frame of the causal estimators for one participant (all channels): buffered zero-phase
            bandpass (filter + Hilbert on the last 400 ms) and steady-state SSR update.

--plot      Figure from the saved results.

    export SSR_PATH_BIDS=/path/to/SingleWordProductionDutch-iBIDS
    python scripts/timing_analysis.py --kernels --speed
    python scripts/timing_analysis.py --lag --pts sub-01 sub-02 ...
    python scripts/timing_analysis.py --plot      # from the saved results, without the dataset
"""

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.signal
from joblib import Parallel, delayed
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold

from compare_filters import streaming_benchmark
from ssr_decoding import config
from ssr_decoding import extract_features as ef
from ssr_decoding import figstyle as fs
from ssr_decoding import notebookfunctions as nf

FS = ef.sr
DROP = 1000  # 10 s initialisation segment (frames)
HALF = ef.modelOrder * ef.stepSize  # 20 frames: trim of the stacked features / spectrogram
MAX_LAG = 100  # frames (1 s)
LAGS = np.arange(-MAX_LAG, MAX_LAG + 1, 5)  # single-window lags, frames (50 ms steps)
CENTRES = np.arange(-60, 41, 10)  # centre of the 9-window context, frames
STACK = np.arange(-HALF, HALF + 1, ef.stepSize)
BANDS = [
    ('1-4', (1, 4)),
    ('4-8', (4, 8)),
    ('8-13', (8, 13)),
    ('13-30', (13, 30)),
    ('30-70', (30, 70)),
    ('70-170', (70, 170)),
]


# ----------------------------------------------------------------------------------------------------------------
# Footprint of the pipelines
# ----------------------------------------------------------------------------------------------------------------


def burst_signal(seconds=300, seed=0):
    """White noise with 30 ms Hann-windowed bursts of 70-170 Hz noise every 1.5-1.8 s."""
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    x = rng.standard_normal(n)
    carrier = scipy.signal.sosfiltfilt(ef.iir_sos('hg'), rng.standard_normal(n))
    carrier /= carrier.std()
    L = int(0.03 * FS)
    win = scipy.signal.windows.hann(L)
    centres, t = [], 12.0
    while t < seconds - 2:
        c = int(round(t * FS))
        x[c - L // 2 : c - L // 2 + L] += 30 * win * carrier[c - L // 2 : c - L // 2 + L]
        centres.append(c)
        t += 1.5 + rng.uniform(0, 0.3)
    return x, np.array(centres)


def triggered(feat, centres, n_samples, max_ms=700, bin_ms=5):
    """Burst-triggered average of the features versus (window centre - burst centre) in ms."""
    starts, stops = ef.window_bounds(n_samples)
    wc = (starts + stops) / 2 / FS * 1000
    edges = np.arange(-max_ms, max_ms + bin_ms, bin_ms)
    feat = feat - np.median(feat, axis=0)
    acc = np.zeros((len(edges) - 1, feat.shape[1]))
    cnt = np.zeros(len(edges) - 1)
    for c in centres:
        lag = wc[: len(feat)] - c / FS * 1000
        m = (lag > -max_ms) & (lag < max_ms)
        b = np.digitize(lag[m], edges) - 1
        np.add.at(acc, b, feat[m])
        np.add.at(cnt, b, 1)
    return (edges[:-1] + edges[1:]) / 2, acc / cnt[:, None]


def kernels(out, pt='sub-01', n_jobs=4):
    """Burst-triggered response of every high-gamma pipeline (--kernels); writes kernels.npz."""
    x, centres = burst_signal()
    kernel = {}
    for timing in ('causal', 'buffered', 'verwoert'):
        f = ef.extractHG(x[:, None], timing=timing)
        kernel['lag_ms'], kernel[timing] = triggered(f, centres, len(x))
    params = nf.get_initParams(pt)
    ssr = ef.extractSSPE(
        np.repeat(x[:, None], len(params), axis=1),
        params,
        include_phase=False,
        include_pac=False,
        engine='steady_state',
        n_jobs=n_jobs,
    )
    freqs = np.concatenate([np.asarray(p['freqs'], float) for p in params])
    hg = ef.is_high_gamma(freqs)
    _, kernel['ssr'] = triggered(ssr[:, hg], centres, len(x))
    kernel['ssr_freqs'] = freqs[hg]
    for k in ('causal', 'buffered', 'verwoert', 'ssr'):
        r = kernel[k] / kernel[k].max(axis=0)
        peak = kernel['lag_ms'][np.argmax(r, axis=0)]
        com = (kernel['lag_ms'][:, None] * np.clip(r, 0, None)).sum(0) / np.clip(r, 0, None).sum(0)
        print(
            f'{k:9s} peak at {np.median(peak):6.1f} ms, centre of mass {np.median(com):6.1f} ms '
            f'(range {com.min():.1f} to {com.max():.1f})'
        )
    np.savez(out / 'kernels.npz', **kernel)


# ----------------------------------------------------------------------------------------------------------------
# Where the information is
# ----------------------------------------------------------------------------------------------------------------


def band_features(pt):
    """Delay-free (offline, zero-phase) window features per channel: LMP and band amplitudes."""
    eeg = ef.load_participant(pt)[0].astype(float)
    x = ef.ssr_preprocess(eeg)
    del eeg
    starts, stops = ef.window_bounds(x.shape[0])
    feats = {'LMP': ef.window_mean(scipy.signal.sosfiltfilt(ef.iir_sos('lp'), x, axis=0), starts, stops)}
    for name, (lo, hi) in BANDS:
        sos = scipy.signal.butter(4, [lo, hi], btype='bandpass', fs=FS, output='sos')
        amp = np.abs(ef.hilbert3(scipy.signal.sosfiltfilt(sos, x, axis=0)))
        feats[name] = ef.window_mean(amp, starts, stops)
    return feats


def _colcorr(a, b):
    """Pearson correlation of the corresponding columns of a and b."""
    a = a - a.mean(0)
    b = b - b.mean(0)
    return (a * b).sum(0) / np.sqrt((a**2).sum(0) * (b**2).sum(0))


def cv_ridge(X, Y, folds=10, lam=1.0):
    """Mean test correlation over Mel bins and contiguous folds of a (lightly regularised) linear decoder."""
    rs = []
    for tr, te in KFold(folds, shuffle=False).split(X):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
        A = (X[tr] - mu) / sd
        ym = Y[tr].mean(0)
        W = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (Y[tr] - ym))
        rs.append(_colcorr(((X[te] - mu) / sd) @ W + ym, Y[te]).mean())
    return float(np.mean(rs))


def cv_pls(X, Y, folds=10, n_comp=8):
    """Mean test correlation over Mel bins and contiguous folds of a PLS decoder."""
    rs = []
    for tr, te in KFold(folds, shuffle=False).split(X):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
        est = PLSRegression(n_components=n_comp, max_iter=1000, scale=False).fit((X[tr] - mu) / sd, Y[tr])
        rs.append(_colcorr(est.predict((X[te] - mu) / sd), Y[te]).mean())
    return float(np.mean(rs))


def lag_analysis(pt, out, n_jobs=4):
    """Where the speech information is, by band and lag, for one participant (--lag); writes lag_{pt}.npz."""
    feats = band_features(pt)
    spec_file = config.features_dir() / f'{pt}_spec.npy'
    spec = np.load(spec_file) if spec_file.exists() else ef.extract_spectrogram(pt)
    n_win = len(feats['LMP'])
    w = np.arange(DROP + HALF + MAX_LAG, min(n_win, len(spec) + HALF) - HALF - MAX_LAG)  # audio frames used
    Y = spec[w - HALF]
    names = list(feats)
    single = np.array(
        Parallel(n_jobs=n_jobs)(delayed(cv_ridge)(feats[b][w + lag], Y) for b in names for lag in LAGS)
    ).reshape(len(names), len(LAGS))
    sets = {'HG': ['70-170'], 'HG+LMP': ['70-170', 'LMP']}

    def window(cols, c):
        return cv_pls(np.hstack([feats[b][w + c + o] for b in cols for o in STACK]), Y)

    slide = np.array(
        Parallel(n_jobs=n_jobs)(delayed(window)(cols, c) for cols in sets.values() for c in CENTRES)
    ).reshape(len(sets), len(CENTRES))
    Yz = (Y - Y.mean(0)) / Y.std(0)
    full = (spec - Y.mean(0)) / Y.std(0)
    acorr = np.array([np.mean(Yz * full[w - HALF + lag]) for lag in range(-MAX_LAG, MAX_LAG + 1)])
    np.savez(
        out / f'lag_{pt}.npz',
        bands=names,
        lags_ms=LAGS * 10,
        single=single,
        sets=list(sets),
        centres_ms=CENTRES * 10,
        slide=slide,
        acorr=acorr,
        acorr_lags_ms=np.arange(-MAX_LAG, MAX_LAG + 1) * 10,
    )
    print(
        pt,
        'single-window peak r per band:',
        ' '.join(f'{b}={single[i].max():.2f}@{LAGS[single[i].argmax()] * 10:+d}' for i, b in enumerate(names)),
    )
    print(pt, 'sliding context:', {s: ' '.join(f'{v:.3f}' for v in slide[i]) for i, s in enumerate(sets)}, flush=True)


# ----------------------------------------------------------------------------------------------------------------
# Cost per frame
# ----------------------------------------------------------------------------------------------------------------


def speed(out, pt='sub-01', frames=300):
    """Computing time per 10 ms frame of the causal estimators (--speed); writes speed_{pt}.npy."""
    eeg = ef.load_participant(pt)[0].astype(float)
    params = nf.get_initParams(pt)
    x = scipy.signal.detrend(eeg[: int(30 * FS)], axis=0)
    n_buf = int(round(0.4 * FS))
    hg_sos = np.vstack([ef.iir_sos('hg'), ef.iir_sos('notch')])
    lp_sos = ef.iir_sos('lp')
    t_hg, t_all = [], []
    for i in range(frames):
        seg = x[1000 + 10 * i : 1000 + 10 * i + n_buf]
        t0 = time.perf_counter()
        _ = np.abs(scipy.signal.hilbert(scipy.signal.sosfiltfilt(hg_sos, seg, axis=0), axis=0))[-51:].mean(0)
        t1 = time.perf_counter()
        z = scipy.signal.hilbert(scipy.signal.sosfiltfilt(lp_sos, seg, axis=0), axis=0)[-51:]
        _ = np.abs(z).mean(0), np.exp(1j * np.angle(z)).mean(0)
        t2 = time.perf_counter()
        t_hg.append((t1 - t0) * 1000)
        t_all.append((t2 - t0) * 1000)
    ssr = streaming_benchmark(params, eeg)
    res = dict(
        pt=pt,
        n_channels=x.shape[1],
        buffered_hg_ms=np.mean(t_hg[20:]),
        buffered_hg_lp_ms=np.mean(t_all[20:]),
        buffered_hg_lp_p95_ms=np.percentile(t_all[20:], 95),
        ssr_ms=ssr['mean_ms'],
        ssr_p95_ms=ssr['p95_ms'],
        ssr_modes=ssr['n_modes'],
    )
    print(res)
    np.save(out / f'speed_{pt}.npy', res, allow_pickle=True)


# ----------------------------------------------------------------------------------------------------------------
# Figure (style: ssr_decoding.figstyle; analysis details are in the caption)
# ----------------------------------------------------------------------------------------------------------------


def decoder_footprint(lag_ms, resp, offsets_ms, tau):
    """Sensitivity of the stacked feature vector of one audio frame to neural activity at time tau (ms)."""
    resp = np.clip(resp, 0, None)
    k = sum(np.interp(o - tau, lag_ms, resp, left=0, right=0) for o in offsets_ms)
    return k / k.max()


def plot(out, figure):
    """Figure of all timing analyses from the saved results (--plot); prints the numbers quoted in the paper."""
    fs.apply()
    k = np.load(out / 'kernels.npz')
    L = [np.load(f, allow_pickle=True) for f in sorted(out.glob('lag_sub-*.npz'))]
    n = len(L)
    single = np.mean([d['single'] for d in L], axis=0)
    slide = np.array([d['slide'] for d in L])  # (pt, set, centre)
    acorr = np.mean([d['acorr'] for d in L], axis=0)
    bands, lags, centres = list(L[0]['bands']), L[0]['lags_ms'], L[0]['centres_ms']
    xlim = (-800, 600)
    tau = np.arange(xlim[0], xlim[1] + 1, 2.0)
    past, sym = np.arange(-400, 1, 50), np.arange(-200, 201, 50)
    ssr_resp = np.median(k['ssr'] / k['ssr'].max(axis=0), axis=1)
    # the feature sets and temporal contexts of the main analysis (+-200 ms context: offline pipeline only)
    rows = [
        ('Buffered bandpass,\npast-only context', k['buffered'][:, 0], past, fs.ORANGE, 25),
        ('SSR,\npast-only context', ssr_resp, past, fs.BLUE, 25),
        ('Offline bandpass,\npast-only context', k['verwoert'][:, 0], past, fs.OFFLINE, None),
        ('Offline bandpass,\n±200 ms context', k['verwoert'][:, 0], sym, fs.OFFLINE, None),
    ]

    fig = plt.figure(figsize=(fs.W, 12.5))
    gs = fig.add_gridspec(
        4,
        2,
        height_ratios=[2.85, 1.5, 2.9, 2.4],
        width_ratios=[1, 0.022],
        hspace=0.36,
        wspace=0.03,
        left=0.25,
        right=0.91,
        top=0.96,
        bottom=0.06,
    )
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[1, 0], sharex=axA)
    axC = fig.add_subplot(gs[2, 0], sharex=axA)
    cax = fig.add_subplot(gs[2, 1])
    axD = fig.add_subplot(gs[3, 0], sharex=axA)
    rowlab = dict(ha='right', va='center', fontsize=fs.TICK, color=fs.INK)

    # A: stretch of neural activity that enters the decoder for one audio frame
    for i, (label, resp, offs, col, need) in enumerate(rows):
        y0 = len(rows) - 1 - i
        f = decoder_footprint(k['lag_ms'], resp, offs, tau)
        axA.fill_between(tau, y0, y0 + 0.78 * f, color=col, lw=0)
        axA.plot(xlim, [y0, y0], color=fs.INK2, lw=0.6)
        axA.text(-0.02, y0 + 0.36, label, transform=axA.get_yaxis_transform(), **rowlab)
        axA.plot([(tau * f).sum() / f.sum()], [y0 + 0.9], marker='v', ms=7, color=fs.INK, clip_on=False)
        if need is None:
            axA.text(xlim[1], y0 + 0.4, 'Whole recording', ha='right', va='center', fontsize=fs.ANNOT, color=fs.INK2)
        else:
            axA.plot([need, need], [y0, y0 + 0.78], color=fs.INK, lw=2)
            axA.text(need + 14, y0 + 0.4, f'+{need} ms', ha='left', va='center', fontsize=fs.ANNOT)
    axA.axvspan(-25, 25, color=fs.INK, alpha=0.10, lw=0)
    axA.text(0, len(rows) + 0.06, 'Audio frame', ha='center', va='bottom', fontsize=fs.ANNOT)
    axA.set_ylim(-0.08, len(rows) + 0.4)
    axA.set_yticks([])
    axA.spines['left'].set_visible(False)

    # B: autocorrelation of the target
    al = L[0]['acorr_lags_ms']
    axB.plot(al, acorr, color=fs.INK, lw=2)
    axB.axhline(0, color=fs.GRID, lw=0.9, zorder=0)
    zero = dict(color=fs.INK2, lw=0.9)  # time of the audio frame, in B-D
    axB.axvline(0, zorder=0, **zero)
    axB.set_ylabel('Correlation')
    axB.set_ylim(-0.1, 1.02)
    axB.set_yticks([0, 0.5, 1])

    # C: information by frequency and lag
    order = ['70-170', '30-70', '13-30', '8-13', '4-8', '1-4', 'LMP']
    lab = {
        'LMP': 'LMP (< 20 Hz)',
        '1-4': '1–4 Hz',
        '4-8': '4–8 Hz',
        '8-13': '8–13 Hz',
        '13-30': '13–30 Hz',
        '30-70': '30–70 Hz',
        '70-170': 'High gamma (70–170 Hz)',
    }
    M = np.array([single[bands.index(b)] for b in order])
    step = lags[1] - lags[0]
    im = axC.imshow(
        M,
        aspect='auto',
        cmap='Blues',
        vmin=0,
        vmax=np.ceil(M.max() * 10) / 10,
        extent=(lags[0] - step / 2, lags[-1] + step / 2, len(order) - 0.5, -0.5),
    )
    for i, b in enumerate(order):
        if i:
            axC.axhline(i - 0.5, color=fs.SURF, lw=2.5)
        axC.plot([lags[M[i].argmax()]], [i], 'o', ms=8, mfc=fs.SURF, mec=fs.INK, mew=1.2)
        axC.text(-0.02, i, lab[b], transform=axC.get_yaxis_transform(), **rowlab)
    axC.axvline(0, **zero)
    axC.set_yticks([])
    axC.spines['left'].set_visible(False)
    cb = fig.colorbar(im, cax=cax)
    cb.set_label('Reconstruction correlation')
    cb.outline.set_visible(False)

    # D: position of the 400 ms context window (both curves: offline, delay-free features)
    sets = list(L[0]['sets'])
    for s, col, name in (('HG+LMP', fs.INK, 'High gamma\n+ LMP'), ('HG', fs.OFFLINE, 'High gamma')):
        v = slide[:, sets.index(s)]
        m = v.mean(0)
        sem = (v - v.mean(1, keepdims=True) + v.mean()).std(0, ddof=1) / np.sqrt(n)
        axD.fill_between(centres, m - sem, m + sem, color=col, alpha=0.2, lw=0)
        axD.plot(centres, m, '-o', color=col, lw=2, ms=6, mec=fs.SURF, mew=1)
        axD.text(centres[-1] + 18, m[-1], name, va='center', fontsize=fs.ANNOT)
    axD.set_ylim(0.3, 0.82)
    for c, txt, y0, ha in ((-200, 'Past-only context', 0.0, 'right'), (0, '±200 ms context', 0.07, 'left')):
        axD.axvline(c, zorder=0, **(zero if c == 0 else dict(zero, ls=':')))
        axD.axvspan(c - 200, c + 200, ymin=y0, ymax=y0 + 0.045, color=fs.INK2, lw=0)
        axD.annotate(
            txt,
            (c - 200 if ha == 'right' else c + 200, y0 + 0.022),
            xycoords=('data', 'axes fraction'),
            xytext=(-6 if ha == 'right' else 6, 0),
            textcoords='offset points',
            ha=ha,
            va='center',
            fontsize=fs.ANNOT,
        )
    axD.set_ylabel('Reconstruction correlation')
    axD.set_xlabel('Time of neural activity relative to the audio frame (ms)')
    axA.set_xlim(xlim)
    for ax in (axB, axC):
        plt.setp(ax.get_xticklabels(), visible=False)
    for ax, letter, title in (
        (axA, 'A', 'Neural activity that enters the decoder for one audio frame'),
        (axB, 'B', 'Autocorrelation of the speech spectrogram'),
        (axC, 'C', 'Decoding from a single window, by frequency and lag'),
        (axD, 'D', 'Position of the 400 ms context window'),
    ):
        fs.panel(ax, letter, title, x_fig=0.03, dy=10)
    fs.save(fig, figure)
    plt.close(fig)
    print('wrote', figure)
    # numbers
    print(
        'autocorr at 0, +-100, +-200, +-400 ms:', [round(float(np.interp(v, al, acorr)), 3) for v in (0, 100, 200, 400)]
    )
    for i, b in enumerate(order):
        half = lags[M[i] >= M[i].max() - 0.5 * (M[i].max() - M[i].min())]
        print(
            f'{b:7s} peak r {M[i].max():.3f} at {lags[M[i].argmax()]:+d} ms; '
            f'half-height {half.min():+d}..{half.max():+d} ms; '
            f'r at -400/-200/0/+200: ' + ' '.join(f'{np.interp(v, lags, M[i]):.3f}' for v in (-400, -200, 0, 200))
        )
    for s in sets:
        print(s, 'context centre', dict(zip(centres.tolist(), slide[:, sets.index(s)].mean(0).round(3).tolist())))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--kernels', action='store_true', help='temporal footprint of the high-gamma pipelines')
    parser.add_argument('--lag', action='store_true', help='speech information by band and lag')
    parser.add_argument('--speed', action='store_true', help='computing time per frame')
    parser.add_argument('--plot', action='store_true', help='figure from the saved results')
    parser.add_argument('--pts', nargs='+', default=config.PARTICIPANTS)
    parser.add_argument('--n-jobs', type=int, default=4)
    parser.add_argument(
        '--out', type=Path, default=config.PROJECT_ROOT / 'results/timing', help='folder of the results'
    )
    parser.add_argument(
        '--figure',
        type=Path,
        default=config.PROJECT_ROOT / 'paper/images/timing_overview',
        help='output file without extension; .svg, .pdf and .png are written',
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.kernels:
        kernels(args.out, n_jobs=args.n_jobs)
    if args.speed:
        speed(args.out)
    if args.lag:
        for pt in args.pts:
            if (args.out / f'lag_{pt}.npz').exists():
                print(pt, 'exists, skipping')
                continue
            lag_analysis(pt, args.out, args.n_jobs)
    if args.plot:
        plot(args.out, args.figure)


if __name__ == '__main__':
    main()
