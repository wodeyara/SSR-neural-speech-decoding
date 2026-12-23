"""
Per-frame cost of the causal feature pipelines of the paper in a streaming setting, on a single core.

    python scripts/benchmark_runtime.py            # all participants -> results/timing/runtime_streaming.csv
    export SSR_PATH_BIDS=/path/to/SingleWordProductionDutch-iBIDS
    python scripts/benchmark_runtime.py --check    # streaming SSR features == extract_features (sub-01)

For every 50 ms window (10 ms step), i.e. for every new frame of 10-11 samples:

SSR       update  steady-state filter of all oscillators of all channels, sample by sample in its diagonalised form,
                  with the state carried over from frame to frame, and the oscillator states of the new samples;
          features amplitude, sine and cosine of the phase of the oscillators < 20 Hz and PAC (|mean(A_HG e^{i phi})|),
                  as means over the current 50 ms window (the definitions of extract_features);
buffered  features zero-phase Butterworth filtering (high gamma with the 100/150 Hz notches, and 20 Hz low pass) and
bandpass          Hilbert transform of the last 400 ms of all channels, and the same window features (high-gamma
                  amplitude, low-pass amplitude, sine and cosine of the phase, PAC);
both      decoder stacking of the current and eight preceding windows (past-only context), z-scoring and the linear
                  read-out of a PLS model onto 23 Mel bins.

Linear detrending and line-noise removal are not included. The cost does not depend on the signal values, so white
noise with the participant's number of channels is used, together with the participant's SSR models
(somata_results). BLAS and OpenMP are limited to one thread.
"""

# ruff: noqa: E402  (the thread limits have to be set before NumPy is imported)
import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import argparse
import csv
import platform
import time
from pathlib import Path

import numpy as np
import scipy.linalg
import scipy.signal
import scipy.sparse

from ssr_decoding import config
from ssr_decoding import extract_features as ef
from ssr_decoding import notebookfunctions as nf
from ssr_decoding import ssr_filter as sf

FS = ef.sr
N_BUF = int(round(0.4 * FS))  # 400 ms buffer of the buffered bandpass features
CONTEXT = np.arange(0, 41, 5)  # current and eight preceding windows (50 ms apart), in frames
N_MEL = 23


class StreamingSSR:
    """Steady-state SSR filter bank of one participant, updated sample by sample, with window features."""

    def __init__(self, params_list):
        lam, b, ch_of_mode, V_blocks, freqs, chan = [], [], [], [], [], []
        for c, p in enumerate(params_list):
            A, K = sf.ssr_lti(p)
            eigenvalues, V = np.linalg.eig(A)
            lam.append(eigenvalues)
            b.append(np.linalg.solve(V, K).ravel())
            ch_of_mode.append(np.full(len(eigenvalues), c))
            V_blocks.append(V)
            freqs += list(np.asarray(p['freqs'], float))
            chan += [c] * len(p['freqs'])
        self.lam, self.b = np.concatenate(lam), np.concatenate(b)
        self.ch_of_mode = np.concatenate(ch_of_mode)
        self.V = scipy.sparse.csr_array(scipy.linalg.block_diag(*V_blocks))  # states (2 per oscillator) from modes
        self.s = np.zeros(len(self.lam), complex)
        self.start = int(params_list[0]['windowSize'])
        freqs, chan = np.array(freqs), np.array(chan)
        self.n_osc = len(freqs)
        self.lf = np.where(freqs < ef.LOW_FREQ_THRESHOLD)[0]
        first_hg = {}  # first high-gamma oscillator of every channel
        for j, (f, c) in enumerate(zip(freqs, chan)):
            if ef.is_high_gamma(f) and c not in first_hg:
                first_hg[c] = j
        self.hg_of_lf = np.array([first_hg[c] for c in chan[self.lf]])
        # feature order of extract_features: per channel, per oscillator: amplitude, [sin, cos, PAC] if < 20 Hz
        pos = {('amp', j): j for j in range(self.n_osc)}
        for k, j in enumerate(self.lf):
            pos[('sin', j)] = self.n_osc + k
            pos[('cos', j)] = self.n_osc + len(self.lf) + k
            pos[('pac', j)] = self.n_osc + 2 * len(self.lf) + k
        order = []
        for j in range(self.n_osc):
            order.append(pos[('amp', j)])
            if freqs[j] < ef.LOW_FREQ_THRESHOLD:
                order += [pos[('sin', j)], pos[('cos', j)], pos[('pac', j)]]
        self.order = np.array(order)
        self.n_feat = len(order)

    def update(self, x_new):
        """x_new: (samples, channels) new samples -> complex oscillator states (samples, n_osc)."""
        S = np.empty((x_new.shape[0], len(self.lam)), complex)
        s, lam, b, idx = self.s, self.lam, self.b, self.ch_of_mode
        for t in range(x_new.shape[0]):
            s = lam * s + b * x_new[t, idx]
            S[t] = s
        self.s = s
        X = np.real(self.V @ S.T).T  # (samples, 2 n_osc)
        return X[:, 0::2] + 1j * X[:, 1::2]

    def features(self, z_win):
        """z_win: (window samples, n_osc) -> feature vector in the order of extract_features."""
        amp = np.abs(z_win)
        unit = np.exp(1j * np.angle(z_win[:, self.lf]))
        cm = unit.mean(axis=0)
        pac = np.abs((amp[:, self.hg_of_lf] * unit).mean(axis=0))
        return np.concatenate([amp.mean(axis=0), cm.imag, cm.real, pac])[self.order]


def buffered_features(seg, hg_sos, lp_sos, L=51):
    """Buffered bandpass HG + LP + PAC features of the last L samples of seg (n_buf, channels)."""
    a_hg = np.abs(scipy.signal.hilbert(scipy.signal.sosfiltfilt(hg_sos, seg, axis=0), axis=0)[-L:])
    z_lp = scipy.signal.hilbert(scipy.signal.sosfiltfilt(lp_sos, seg, axis=0), axis=0)[-L:]
    unit = np.exp(1j * np.angle(z_lp))
    cm = unit.mean(axis=0)
    return np.concatenate(
        [a_hg.mean(axis=0), np.abs(z_lp).mean(axis=0), cm.imag, cm.real, np.abs((a_hg * unit).mean(axis=0))]
    )


class Readout:
    """Stacking of the past-only context, z-scoring and linear (PLS) read-out; coefficients are placeholders."""

    def __init__(self, n_feat, n_frames, rng):
        self.hist = np.zeros((n_frames + CONTEXT[-1] + 1, n_feat))
        self.mu, self.sd = rng.standard_normal(n_feat * len(CONTEXT)), 1 + rng.random(n_feat * len(CONTEXT))
        self.coef = rng.standard_normal((n_feat * len(CONTEXT), N_MEL)) / np.sqrt(n_feat)
        self.icpt = rng.standard_normal(N_MEL)

    def __call__(self, i, f):
        """Predicted Mel bins of frame i with features f."""
        self.hist[i + CONTEXT[-1]] = f
        x = self.hist[i + CONTEXT[-1] - CONTEXT].ravel()
        return ((x - self.mu) / self.sd) @ self.coef + self.icpt


def bench_participant(pt, n_frames=1000, warmup=50, seed=0):
    """Time per frame (ms) of both pipelines for the montage and SSR models of one participant."""
    rng = np.random.default_rng(seed)
    params = nf.get_initParams(pt)
    n_ch = len(params)
    starts, stops = ef.window_bounds(int((n_frames + 200) * 0.01 * FS) + N_BUF)
    x = rng.standard_normal((stops[-1] + 1, n_ch))
    w0 = int(np.searchsorted(stops, max(N_BUF, 0) + 64))
    frames = range(w0, w0 + n_frames)
    # SSR
    ssr = StreamingSSR(params)
    ro = Readout(ssr.n_feat, n_frames, rng)
    zbuf = np.zeros((stops[frames[-1]] + 1, ssr.n_osc), complex)
    zbuf[: stops[w0 - 1]] = ssr.update(x[: stops[w0 - 1]])
    t_up, t_ft, t_ro = [], [], []
    for i, w in enumerate(frames):
        a, e = stops[w - 1], stops[w]
        t0 = time.perf_counter()
        zbuf[a:e] = ssr.update(x[a:e])
        t1 = time.perf_counter()
        f = ssr.features(zbuf[starts[w] : stops[w]])
        t2 = time.perf_counter()
        ro(i, f)
        t3 = time.perf_counter()
        t_up.append(t1 - t0)
        t_ft.append(t2 - t1)
        t_ro.append(t3 - t2)
    # buffered bandpass
    hg_sos = np.vstack([ef.iir_sos('hg'), ef.iir_sos('notch')])
    lp_sos = ef.iir_sos('lp')
    ro_bp = Readout(5 * n_ch, n_frames, rng)
    t_bp, t_bp_ro = [], []
    for i, w in enumerate(frames):
        t0 = time.perf_counter()
        f = buffered_features(x[stops[w] - N_BUF : stops[w]], hg_sos, lp_sos, L=stops[w] - starts[w])
        t1 = time.perf_counter()
        ro_bp(i, f)
        t2 = time.perf_counter()
        t_bp.append(t1 - t0)
        t_bp_ro.append(t2 - t1)
    up, ft, rd, bp, bpr = (1000 * np.asarray(t[warmup:]) for t in (t_up, t_ft, t_ro, t_bp, t_bp_ro))
    tot = up + ft + rd
    btot = bp + bpr
    return dict(
        pt=pt,
        n_channels=n_ch,
        n_oscillators=ssr.n_osc,
        n_ssr_features=ssr.n_feat,
        ssr_update_ms=up.mean(),
        ssr_features_ms=ft.mean(),
        ssr_readout_ms=rd.mean(),
        ssr_total_ms=tot.mean(),
        ssr_total_p95_ms=np.percentile(tot, 95),
        bp_features_ms=bp.mean(),
        bp_readout_ms=bpr.mean(),
        bp_total_ms=btot.mean(),
        bp_total_p95_ms=np.percentile(btot, 95),
    )


def check(pt='sub-01', seconds=20):
    """Streaming SSR features equal the offline extractor (extract_features, steady-state engine) on real data."""
    params = nf.get_initParams(pt)
    eeg = ef.load_participant(pt)[0][: int(seconds * FS)].astype(float)
    x = ef.ssr_preprocess(eeg)
    off = ef.extractSSPE(eeg, params, engine='steady_state')
    ssr = StreamingSSR(params)
    z = np.zeros((x.shape[0], ssr.n_osc), complex)
    z[ssr.start :] = ssr.update(x[ssr.start :])
    starts, stops = ef.window_bounds(x.shape[0])
    ws = np.where(starts >= ssr.start)[0]
    st = np.array([ssr.features(z[starts[w] : stops[w]]) for w in ws])
    err = np.abs(st - off[ws]).max() / np.abs(off[ws]).max()
    print(
        f'{pt}: streaming vs offline SSR features over {len(ws)} windows, {st.shape[1]} features: '
        f'max abs difference / max |feature| = {err:.1e}'
    )
    return err


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--pts', nargs='+', default=config.PARTICIPANTS)
    parser.add_argument('--frames', type=int, default=1000, help='number of timed 10 ms frames')
    parser.add_argument('--check', action='store_true', help='only compare the streaming with the offline features')
    parser.add_argument('--out', type=Path, default=config.PROJECT_ROOT / 'results/timing/runtime_streaming.csv')
    args = parser.parse_args()
    if args.check:
        check()
        return
    print(
        f'{platform.processor() or platform.machine()}, Python {platform.python_version()}, NumPy {np.__version__}, '
        f'SciPy {scipy.__version__}; one thread'
    )
    rows = []
    for pt in args.pts:
        r = bench_participant(pt, args.frames)
        rows.append(r)
        print(
            f'{pt}: {r["n_channels"]} ch, {r["n_oscillators"]} osc | SSR update {r["ssr_update_ms"]:.3f} + features '
            f'{r["ssr_features_ms"]:.3f} + read-out {r["ssr_readout_ms"]:.3f} = {r["ssr_total_ms"]:.3f} ms '
            f'(p95 {r["ssr_total_p95_ms"]:.3f}) | buffered bandpass {r["bp_features_ms"]:.3f} + read-out '
            f'{r["bp_readout_ms"]:.3f} = {r["bp_total_ms"]:.3f} ms (p95 {r["bp_total_p95_ms"]:.3f})',
            flush=True,
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for k in (
        'ssr_update_ms',
        'ssr_features_ms',
        'ssr_readout_ms',
        'ssr_total_ms',
        'ssr_total_p95_ms',
        'bp_features_ms',
        'bp_total_ms',
        'bp_total_p95_ms',
    ):
        v = np.array([r[k] for r in rows])
        print(f'{k:18s} range {v.min():.3f}-{v.max():.3f} ms, median {np.median(v):.3f}')
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
