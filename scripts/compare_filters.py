"""
What happens between the bandpass filter and the SSR model?

For one or more participants this script characterises the SSR oscillators as the causal,
complex (quadrature) LTI filters they become once the Kalman gain has converged
(see ssr_decoding.ssr_filter), and compares them with the filters of the bandpass baseline:

  A. magnitude responses of the SSR oscillators of an example channel, with the 70-170 Hz
     4th-order Butterworth band-pass and the <20 Hz low-pass (Verwoert et al. 2022; zero-phase |H|^2)
     overlaid;
  B. group delay and -3 dB bandwidth of every SSR oscillator versus its centre frequency,
     compared with the group delay of the causal Butterworth band-pass (streaming IIR) and of
     the 409-tap FIR of the original draft (199 ms);
  C. lagged correlation between the SSR high-gamma amplitude features and the bandpass
     high-gamma envelope for the offline Verwoert pipeline (zero-phase, non-causal), the buffered
     causal pipeline and the causal FIR of the draft: the lag at the peak shows the relative
     delay of the feature sets;
  D. (printed) cost of a streaming (sample-by-sample) steady-state SSR update for the full montage.

Outputs (in --out): filter_summary_{pt}.csv, pac_redundancy_{pt}.npy, lag_xcorr_{pt}.npz,
ssr_vs_bandpass_filters_{pt}.png/.pdf, and a printed summary.

    export SSR_PATH_BIDS=/path/to/SingleWordProductionDutch-iBIDS
    python scripts/compare_filters.py --pts sub-01 --out results/filters
    # from existing outputs, without the dataset:
    python scripts/compare_filters.py --aggregate --pts sub-01 sub-02 ... --out results/filters   # group summary
    python scripts/compare_filters.py --plot-only --pts sub-01 --out results/filters              # redraw the figure
"""

import argparse
import csv
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.signal

from ssr_decoding import config
from ssr_decoding import extract_features as ef
from ssr_decoding import notebookfunctions as nf
from ssr_decoding import ssr_filter as sf
from ssr_decoding.plotting import COLOR_BUFFERED, COLOR_DRAFT, COLOR_OFFLINE, INK, MUTED, style_axes

FS = ef.sr
F_AXIS = np.arange(0.1, 200, 0.1)  # Hz, for the filter responses
DROP = int(10 / ef.frameshift)  # the 10 s initialisation segment (frames), as in decoding
LAG_TIMINGS = ('verwoert', 'buffered', 'causal')


def filter_table(params_list):
    """Centre frequency, bandwidth, group delay and model parameters of every oscillator of every channel."""
    rows = []
    for ch, p in enumerate(params_list):
        f_max = min(FS / 2 - 1, 1.5 * max(p['freqs']) + 40)
        for j, summary in enumerate(sf.summarize_oscillator_filters(p, f_max=f_max, df=0.05)):
            summary.update(
                channel=ch,
                osc=j,
                n_osc=len(p['freqs']),
                damping=float(p['ampVec'][j]),
                sigma2=float(p['sigmaFreqs'][j]),
            )
            rows.append(summary)
    return rows


def columns(rows, *names):
    """Columns of a list of dicts as arrays."""
    return [np.array([row[name] for row in rows]) for name in names]


def frequency_groups(freqs):
    """(label, mask) of the high-gamma, low-frequency and remaining oscillators."""
    hg, lf = ef.is_high_gamma(freqs), freqs < ef.LOW_FREQ_THRESHOLD
    return ('HG (70-170 Hz)', hg), ('LF (<20 Hz)', lf), ('other', ~hg & ~lf)


def iir_response(f_axis):
    """Butterworth filters of the Verwoert pipeline: complex causal responses and group delay (ms) of the band-pass."""
    H = {kind: scipy.signal.sosfreqz(ef.iir_sos(kind), worN=f_axis, fs=FS)[1] for kind in ('hg', 'lp')}
    gd = sf.group_delay(H['hg'], f_axis, FS)
    in_band = gd[ef.is_high_gamma(f_axis)]
    return H, dict(
        median=np.median(in_band), min=in_band.min(), max=in_band.max(), at_120_hz=np.interp(120, f_axis, gd)
    )


def lagged_corr(a, b, max_lag):
    """corr(a[t], b[t+lag]) for lag in -max_lag..max_lag (frames). Positive lag: b lags a."""
    a = (a - a.mean()) / a.std()
    b = (b - b.mean()) / b.std()
    out = np.zeros(2 * max_lag + 1)
    for i, lag in enumerate(range(-max_lag, max_lag + 1)):
        if lag >= 0:
            out[i] = np.mean(a[: len(a) - lag] * b[lag:])
        else:
            out[i] = np.mean(a[-lag:] * b[: len(b) + lag])
    return out


def hg_lag_analysis(params_list, eeg, max_lag_ms=400):
    """Lagged correlation between SSR HG-oscillator amplitudes and HG bandpass envelopes."""
    ssr = ef.extractSSPE(eeg, params_list, include_phase=False, include_pac=False, engine='steady_state')
    hg = {t: ef.extractHG(eeg, timing=t) for t in LAG_TIMINGS}
    max_lag = int(max_lag_ms / (ef.frameshift * 1000))
    curves = {t: [] for t in LAG_TIMINGS}
    col = 0
    for ch, p in enumerate(params_list):
        for j in np.flatnonzero(ef.is_high_gamma(p['freqs'])):
            for t in LAG_TIMINGS:
                curves[t].append(lagged_corr(ssr[DROP:, col + j], hg[t][DROP:, ch], max_lag))
        col += len(p['freqs'])
    lags_ms = np.arange(-max_lag, max_lag + 1) * ef.frameshift * 1000
    return lags_ms, {t: np.array(c) for t, c in curves.items()}


def pac_redundancy(params_list, eeg):
    """
    How much does the windowed PAC feature, |mean_W(A_HG exp(i phi_low))|, differ from the
    window-mean HG amplitude it is built from? For a slow oscillator the phase hardly changes
    within a 50 ms window, so |mean(A e^{i phi})| ~ mean(A) * |mean(e^{i phi})| ~ mean(A).
    Returns, per low-frequency oscillator, its frequency and corr(PAC feature, HG amplitude feature).
    """
    feat = ef.extractSSPE(eeg, params_list, include_phase=True, include_pac=True, engine='steady_state')
    out, col = [], 0
    for p in params_list:
        freqs = np.asarray(p['freqs'])
        low = freqs < ef.LOW_FREQ_THRESHOLD
        starts = col + np.concatenate([[0], np.cumsum(1 + 3 * low)])  # amplitude, sin, cos and PAC; others amplitude
        a_hg = feat[DROP:, starts[np.flatnonzero(ef.is_high_gamma(freqs))[0]]]
        for j in np.flatnonzero(low):
            out.append((freqs[j], np.corrcoef(feat[DROP:, starts[j] + 3], a_hg)[0, 1]))
        col = starts[-1]
    return np.array(out)


def streaming_benchmark(params_list, eeg, seconds=20, frame=10):
    """
    Per-frame cost of updating the steady-state SSR states of ALL channels sample by sample
    (frame = 10 samples ~ 10 ms) with the diagonalised form s_t = lam*s_{t-1} + b*y_t.
    """
    lam, b, idx = [], [], []
    for ch, p in enumerate(params_list):
        A, K = sf.ssr_lti(p)
        eigenvalues, V = np.linalg.eig(A)
        lam.append(eigenvalues)
        b.append(np.linalg.solve(V, K).ravel())
        idx.append(np.full(len(eigenvalues), ch))
    lam, b, idx = np.concatenate(lam), np.concatenate(b), np.concatenate(idx)
    x = ef.ssr_preprocess(eeg[: int(seconds * FS)].astype(float))
    s = np.zeros(len(lam), complex)
    times = []
    for start in range(0, x.shape[0] - frame, frame):
        t0 = time.perf_counter()
        for t in range(start, start + frame):
            s = lam * s + b * x[t, idx]
        times.append((time.perf_counter() - t0) * 1000)
    times = np.array(times[50:])
    return dict(n_modes=len(lam), mean_ms=times.mean(), p95_ms=np.percentile(times, 95), max_ms=times.max())


# ----------------------------------------------------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------------------------------------------------


def example_channel(params_list):
    """Channel with the most oscillators (at most six) that has an own (non-template) high-gamma oscillator."""

    def rank(ch):
        freqs = params_list[ch]['freqs']
        return len(freqs) <= 6, np.any(ef.is_high_gamma(freqs[:4])), len(freqs)

    return max(range(len(params_list)), key=rank)


def plot_responses(ax, pt, params_list):
    """A: magnitude responses of the oscillators of an example channel and of the Butterworth filters."""
    ch = example_channel(params_list)
    freqs = np.asarray(params_list[ch]['freqs'])
    H = np.abs(sf.frequency_response(params_list[ch], F_AXIS))
    H_iir, _ = iir_response(F_AXIS)
    shades = plt.get_cmap('Blues')(np.linspace(0.45, 0.95, len(freqs)))  # light to dark with frequency
    for color, j in zip(shades, np.argsort(freqs)):
        peak = np.argmax(H[j])
        ax.plot(F_AXIS, H[j] / H[j, peak], lw=1.6, color=color)
        ax.text(F_AXIS[peak], 1.02, f'{freqs[j]:.0f}', ha='center', va='bottom', fontsize=8, color=INK)
    for kind, ls, label in (('hg', '--', '70–170 Hz bandpass'), ('lp', ':', '< 20 Hz low-pass')):
        ax.plot(F_AXIS, np.abs(H_iir[kind]) ** 2, ls, color=COLOR_OFFLINE, lw=1.8, label=f'Butterworth {label}')
    ax.plot([], [], color=shades[-2], lw=1.6, label='SSR oscillators (frequency in Hz)')
    ax.set(xlim=(0, 200), ylim=(-0.02, 1.12), xlabel='Frequency (Hz)', ylabel='Normalized magnitude')
    ax.set_title(f'A  Filters of {pt}, channel {ch}', loc='left', fontsize=10)


def plot_delays(fig, ax, rows):
    """B: group delay versus centre frequency of all oscillators."""
    freq, delay, bandwidth = columns(rows, 'freq', 'group_delay_ms', 'bandwidth')
    order = np.argsort(bandwidth)
    points = ax.scatter(
        freq[order], delay[order], c=bandwidth[order], s=12, cmap='Blues', vmin=-40, vmax=200, ec=MUTED, lw=0.2
    )
    fir_delay = sf.fir_bandpass_group_delay_ms(ef.fir_taps(), FS)
    iir_delay = iir_response(F_AXIS)[1]['at_120_hz']
    for y, ls, label in (
        (fir_delay, ':', f'409-tap FIR: {fir_delay:.0f} ms'),
        (iir_delay, '--', f'Butterworth: {iir_delay:.1f} ms'),
    ):
        ax.axhline(y, color=INK, ls=ls, lw=1.2)
        ax.annotate(label, (1, y), xycoords=('axes fraction', 'data'), xytext=(0, 3), textcoords='offset points',
                    ha='right', va='bottom', fontsize=8, color=INK)  # fmt: skip
    ax.set(yscale='log', xlabel='SSR oscillator frequency (Hz)', ylabel='Group delay at the peak (ms)')
    ax.set_title('B  Delay of all SSR oscillators', loc='left', fontsize=10)
    bar = fig.colorbar(points, ax=ax, label='−3 dB bandwidth (Hz)', extend='max', boundaries=np.arange(0, 201))
    bar.set_ticks([0, 50, 100, 150, 200])
    bar.outline.set_visible(False)


def plot_lags(ax, lags_ms, curves):
    """C: lagged correlation between SSR high-gamma amplitudes and the bandpass envelopes."""
    for timing, label, color, ls in (
        ('verwoert', 'offline (zero-phase)', COLOR_OFFLINE, '-'),
        ('buffered', 'buffered (causal)', COLOR_BUFFERED, '--'),
        ('causal', 'causal FIR (earlier pipeline)', COLOR_DRAFT, ':'),
    ):
        mean = curves[timing].mean(0)
        sem = curves[timing].std(0) / np.sqrt(len(curves[timing]))
        peak = lags_ms[np.argmax(mean)]
        ax.plot(lags_ms, mean, ls, color=color, lw=1.8, label=f'{label}: peak {peak:+.0f} ms'.replace('-1', '−1'))
        ax.fill_between(lags_ms, mean - sem, mean + sem, color=color, alpha=0.25, lw=0)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set(xlabel='Lag of bandpass relative to SSR (ms)', ylabel='Correlation (mean over oscillators)')
    ax.set_title('C  SSR versus bandpass amplitude', loc='left', fontsize=10)


def plot(pt, rows, params_list, lags_ms, curves, out):
    """Figure of one participant (panels A-C of the module docstring)."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
    plot_responses(axes[0], pt, params_list)
    plot_delays(fig, axes[1], rows)
    plot_lags(axes[2], lags_ms, curves)
    for ax in axes:
        style_axes(ax)
    for ax in (axes[0], axes[2]):  # below the axes, so that the legend never covers data
        ax.legend(fontsize=8, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=1)
    fig.tight_layout()
    for extension in ('png', 'pdf'):
        fig.savefig(out / f'ssr_vs_bandpass_filters_{pt}.{extension}', dpi=300)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------------------
# Summaries
# ----------------------------------------------------------------------------------------------------------------


def iqr(x, digits=1):
    """Median and interquartile range as text."""
    q25, q50, q75 = np.percentile(x, [25, 50, 75])
    return f'{q50:.{digits}f} [IQR {q25:.{digits}f}-{q75:.{digits}f}]'


def read_filter_summary(path):
    """Rows of a filter_summary_{pt}.csv with numeric values."""
    with open(path) as f:
        return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(f)]


def aggregate(out, pts):
    """Group-level summary of the per-participant outputs written by main() (no data needed)."""
    rows = []
    for pt in pts:
        path = out / f'filter_summary_{pt}.csv'
        if path.exists():
            rows += read_filter_summary(path)
        else:
            print(f'{pt}: no filter summary, skipped')
    if rows:
        freq, bandwidth, delay = columns(rows, 'freq', 'bandwidth', 'group_delay_ms')
        for name, mask in frequency_groups(freq)[:2]:
            print(
                f'all {name:15s} n={mask.sum():5d}  bandwidth {iqr(bandwidth[mask])} Hz  '
                f'group delay {iqr(delay[mask])} ms, 95th pct {np.percentile(delay[mask], 95):.1f}, '
                f'max {delay[mask].max():.1f} ms'
            )

    pac = [np.load(path) for path in (out / f'pac_redundancy_{pt}.npy' for pt in pts) if path.exists()]
    if pac:
        medians = [np.median(x[:, 1]) for x in pac]
        pooled = np.concatenate(pac)
        print(
            f'PAC vs HG amplitude: participant medians {np.min(medians):.2f}-{np.max(medians):.2f}; pooled median '
            f'{np.median(pooled[:, 1]):.3f} (n={len(pooled)}), <8 Hz {np.median(pooled[pooled[:, 0] < 8, 1]):.3f}'
        )

    peaks = {t: [] for t in LAG_TIMINGS}
    for path in (out / f'lag_xcorr_{pt}.npz' for pt in pts):
        if not path.exists():
            continue
        saved = np.load(path)
        for t in LAG_TIMINGS:
            mean = saved[t].mean(0)
            peaks[t].append((mean[len(mean) // 2], mean.max(), saved['lags_ms'][np.argmax(mean)]))
    for t, values in peaks.items():
        if values:
            r0, peak, lag = np.array(values).T
            print(
                f'SSR-HG vs {t:9s}: r(0) {r0.mean():.3f} (range {r0.min():.3f}-{r0.max():.3f}), '
                f'peak r {peak.mean():.3f} (range {peak.min():.3f}-{peak.max():.3f}) '
                f'at lags {sorted(set(lag.astype(int).tolist()))} ms (n={len(values)} participants)'
            )


def analyse(pt, out, lag=True):
    """All analyses of one participant; writes the outputs listed in the module docstring."""
    params_list = nf.get_initParams(pt)
    rows = filter_table(params_list)
    with open(out / f'filter_summary_{pt}.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    freq, bandwidth, delay = columns(rows, 'freq', 'bandwidth', 'group_delay_ms')
    for name, mask in frequency_groups(freq):
        if mask.any():
            print(
                f'{pt} {name:15s} n={mask.sum():4d}  bandwidth median {iqr(bandwidth[mask])} Hz  '
                f'group delay median {iqr(delay[mask])} ms, max {delay[mask].max():.1f}'
            )
    _, iir = iir_response(F_AXIS)
    print(
        f'{pt} causal 4th-order Butterworth 70-170 Hz: group delay {iir["min"]:.1f}-{iir["max"]:.1f} ms in the pass '
        f'band (median {iir["median"]:.1f}, at 120 Hz {iir["at_120_hz"]:.1f}); '
        f'409-tap FIR {sf.fir_bandpass_group_delay_ms(ef.fir_taps(), FS):.1f} ms'
    )

    eeg = ef.load_participant(pt)[0]
    bench = streaming_benchmark(params_list, eeg)
    print(
        f'{pt} streaming steady-state SSR update, all {len(params_list)} channels ({bench["n_modes"]} complex modes): '
        f'{bench["mean_ms"]:.3f} ms per 10 ms frame (p95 {bench["p95_ms"]:.3f}, max {bench["max_ms"]:.3f})'
    )
    if not lag:
        return

    pac = pac_redundancy(params_list, eeg)
    np.save(out / f'pac_redundancy_{pt}.npy', pac)
    print(
        f'{pt} corr(SSR PAC feature, HG amplitude feature): median {iqr(pac[:, 1], 3)}, min {pac[:, 1].min():.3f} '
        f'over {len(pac)} low-frequency oscillators; median for <8 Hz: {np.median(pac[pac[:, 0] < 8, 1]):.3f}'
    )
    lags_ms, curves = hg_lag_analysis(params_list, eeg)
    np.savez(out / f'lag_xcorr_{pt}.npz', lags_ms=lags_ms, **curves)
    for t, c in curves.items():
        mean = c.mean(0)
        print(
            f'{pt} SSR-HG vs {t:9s} HG envelope: r(0) = {mean[len(mean) // 2]:.3f}, peak r = {mean.max():.3f} at '
            f'{lags_ms[np.argmax(mean)]:+.0f} ms (n = {len(c)} HG oscillators)'
        )
    plot(pt, rows, params_list, lags_ms, curves, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--pts', nargs='+', default=['sub-01'])
    parser.add_argument('--out', type=Path, default=config.results_dir() / 'filters')
    parser.add_argument('--no-lag', action='store_true', help='skip the lagged-correlation analysis and the figure')
    parser.add_argument('--aggregate', action='store_true', help='only summarise existing outputs in --out over --pts')
    parser.add_argument('--plot-only', action='store_true', help='only redraw the figures from existing outputs')
    args = parser.parse_args()
    plt.switch_backend('Agg')
    args.out.mkdir(parents=True, exist_ok=True)
    if args.aggregate:
        aggregate(args.out, args.pts)
        return
    for pt in args.pts:
        if args.plot_only:
            saved = np.load(args.out / f'lag_xcorr_{pt}.npz')
            rows = read_filter_summary(args.out / f'filter_summary_{pt}.csv')
            plot(pt, rows, nf.get_initParams(pt), saved['lags_ms'], saved, args.out)
        else:
            analyse(pt, args.out, lag=not args.no_lag)


if __name__ == '__main__':
    main()
