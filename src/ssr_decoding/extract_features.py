"""
Neural features and target spectrograms.

* `extractSSPE`: amplitude, phase and phase-amplitude coupling (PAC) of state-space rhythms (SSR) oscillators;
* `extractHG`: the fixed-band bandpass counterpart (70-170 Hz envelope and < 20 Hz low-pass), causal or offline;
* `extractBandpassMatched`: bandpass filters matched to the frequency and bandwidth of the SSR oscillators;
* `stackFeatures`: temporal context for the decoder;
* `extract_spectrogram`: log-mel spectrogram of the recorded speech, the target of the reconstruction.

All features are averages over 50 ms windows with a 10 ms shift. The windowing, the mel spectrogram and the offline
high-gamma pipeline follow Verwoert et al. (2022), https://doi.org/10.1038/s41597-022-01542-9.
"""

import os

import numpy as np
import pandas as pd
import scipy.fftpack
import scipy.io.wavfile
import scipy.signal
from joblib import Parallel, delayed
from pynwb import NWBHDF5IO

from . import config, phaseEM, ssr_filter
from .MelFilterBank import MelFilterBank

#: Window length and shift (s), context frames per side and their spacing (windows), sEEG sampling rate (Hz).
winL = 0.05
frameshift = 0.01
modelOrder = 4
stepSize = 5
sr = 1024

#: Oscillators / bands below this frequency (Hz) get phase (and PAC) features.
LOW_FREQ_THRESHOLD = 20.0
#: High-gamma range (Hz), also searched for the high-gamma partner of the PAC features.
HG_RANGE = (70.0, 170.0)
#: Memory of the FIR filters (ms): 409 taps, i.e. 199 ms group delay.
FIR_MEMORY_MS = 400

# Line-noise harmonics removed (zero-phase 4th-order band-stop, +-1 Hz) before SOMATA and before the SSR and
# matched-bandpass features. The published results notched (50, 150, 250, 350) Hz before SSR and
# (50, 150, 250, 350, 450) Hz before SOMATA, i.e. the 100 Hz harmonic (inside the high-gamma range) was NOT removed.
# Set the environment variable SSR_LEGACY_NOTCH=1 to reproduce the published features.
LEGACY_NOTCH = os.environ.get('SSR_LEGACY_NOTCH', '0') == '1'
LINE_NOISE_HZ = (50, 150, 250, 350) if LEGACY_NOTCH else (50, 100, 150, 200, 250, 300, 350, 400, 450)
SOMATA_LINE_NOISE_HZ = (50, 150, 250, 350, 450) if LEGACY_NOTCH else LINE_NOISE_HZ


# ---------------------------------------------------------------------------------------
# Shared helpers: windowing and per-oscillator feature definitions
# ---------------------------------------------------------------------------------------


def hilbert3(x):
    """Analytic signal along axis 0, zero-padded to a length for which the FFT is fast."""
    return scipy.signal.hilbert(x, scipy.fftpack.next_fast_len(len(x)), axis=0)[: len(x)]


def is_high_gamma(freqs):
    """Boolean mask of the frequencies inside the high-gamma range (70-170 Hz)."""
    freqs = np.asarray(freqs, dtype=float)
    return (freqs >= HG_RANGE[0]) & (freqs <= HG_RANGE[1])


def window_bounds(n_samples):
    """First and last (exclusive) sample of every 50 ms window with a 10 ms shift."""
    numWindows = int(np.floor((n_samples - winL * sr) / (frameshift * sr)))
    starts = np.floor(np.arange(numWindows) * frameshift * sr).astype(int)
    stops = np.floor(starts + winL * sr).astype(int)
    return starts, stops


def window_mean(x, starts, stops):
    """Mean of x[start:stop] along axis 0 for every window (vectorised with a cumulative sum)."""
    x = np.asarray(x)
    cs = np.cumsum(x, axis=0)
    cs = np.concatenate([np.zeros((1,) + x.shape[1:], dtype=cs.dtype), cs], axis=0)
    n = (stops - starts).reshape((-1,) + (1,) * (x.ndim - 1))
    return (cs[stops] - cs[starts]) / n


def _pac_partner(freqs):
    """Index of the first high-gamma oscillator: the most prominent one found by SOMATA (or the template)."""
    candidates = np.flatnonzero(is_high_gamma(freqs))
    if len(candidates) == 0:
        raise ValueError('PAC features need a high-gamma oscillator, but this channel has none')
    return candidates[0]


def _channel_oscillator_features(z, freqs, include_phase=True, include_pac=True, pac_mode='mvl'):
    """
    Windowed features for the oscillators of ONE channel, given their complex (analytic)
    signals. This single definition is used for both the SSR states and the matched
    bandpass analytic signals so the two feature sets are computed identically.

    Parameters
    ----------
    z : complex array (samples, n_osc)
        Analytic signal of every oscillator (real part = signal, imaginary = quadrature).
    freqs : array (n_osc,)
        Centre frequency of every oscillator, in the same order as the columns of z.
    include_phase : bool
        Add sin and cos of the window-mean phase for oscillators < LOW_FREQ_THRESHOLD.
    include_pac : bool
        Add phase-amplitude coupling with the first high-gamma oscillator of the channel.
    pac_mode : {'mvl', 'complex'}
        'mvl'     : |mean(A_HG * exp(i*phi_low))| (as in the paper; 1 column).
        'complex' : real and imaginary part of mean(A_HG * exp(i*phi_low)) (2 columns).
                    These keep the phase at which high gamma is strong, i.e. the
                    amplitude-phase interaction that a linear decoder cannot build itself
                    from separate amplitude and phase features.

    Returns
    -------
    feat : array (windows, n_features)
        Column order per oscillator: amplitude, [sin phase, cos phase], [PAC ...].
    """
    freqs = np.asarray(freqs, dtype=float)
    if z.shape[1] != len(freqs):
        raise ValueError(f'{z.shape[1]} signals but {len(freqs)} oscillator frequencies')
    starts, stops = window_bounds(z.shape[0])
    amp = np.abs(z)
    unit = np.exp(1j * np.angle(z))  # angle(0) = 0
    amp_w = window_mean(amp, starts, stops)

    high_osc_idx = _pac_partner(freqs) if include_pac else None

    cols = []
    for k, f in enumerate(freqs):
        cols.append(amp_w[:, k])
        if f < LOW_FREQ_THRESHOLD:
            if include_phase:
                cm = window_mean(unit[:, k], starts, stops)
                cols.append(np.imag(cm))  # sin
                cols.append(np.real(cm))  # cos
            if include_pac:
                pz = window_mean(amp[:, high_osc_idx] * unit[:, k], starts, stops)
                if pac_mode == 'mvl':
                    cols.append(np.abs(pz))
                elif pac_mode == 'complex':
                    cols.append(np.real(pz))
                    cols.append(np.imag(pz))
                else:
                    raise ValueError(f'unknown pac_mode {pac_mode}')
    return np.column_stack(cols)


def notch_line_noise(data, freqs=None, fs=None):
    """Zero-phase 4th-order band-stop filters (f-1, f+1 Hz) at every frequency in freqs (default LINE_NOISE_HZ)."""
    freqs = LINE_NOISE_HZ if freqs is None else freqs
    fs = sr if fs is None else fs
    for f in freqs:
        sos = scipy.signal.iirfilter(4, [(f - 1) / (fs / 2), (f + 1) / (fs / 2)], btype='bandstop', output='sos')
        data = scipy.signal.sosfiltfilt(sos, data, axis=0)
    return data


def ssr_preprocess(data):
    """Linear detrend and notch filtering used before SSR (and matched-bandpass) features."""
    return notch_line_noise(scipy.signal.detrend(data, axis=0))


def _apply_fir(b, x, timing='causal'):
    """
    Apply an FIR filter along axis 0.

    timing='causal'            : y[t] = sum_k b[k] x[t-k]  (identical to scipy.signal.lfilter);
                                 a linear-phase FIR then delays the signal by (len(b)-1)/2 samples.
    timing='delay_compensated' : the same filter, shifted back by its group delay (a centred,
                                 non-causal, zero-phase FIR). Same magnitude response, no delay.
    """
    x = np.asarray(x, dtype=float)
    bb = np.asarray(b, dtype=float).reshape((-1,) + (1,) * (x.ndim - 1))
    full = scipy.signal.oaconvolve(x, bb, mode='full', axes=0)
    T = x.shape[0]
    if timing == 'causal':
        return full[:T]
    if timing == 'delay_compensated':
        D = (len(b) - 1) // 2
        return full[D : D + T]
    raise ValueError(f'unknown timing {timing}')


def fir_taps():
    """Number of taps (odd) of all FIR filters."""
    n_taps = int((FIR_MEMORY_MS / 1000.0) * sr)
    if n_taps % 2 == 0:
        n_taps += 1
    return n_taps


# ---------------------------------------------------------------------------------------
# SSR features
# ---------------------------------------------------------------------------------------


def _ssr_channel_features(y, params, include_phase, include_pac, pac_mode, engine):
    """SSR features of one channel; see extractSSPE."""
    if engine == 'kalman':
        _, allX_full, _ = phaseEM.causalPhaseEM_MKmdl_noSeg(y, params, flagNoFit=True)
    elif engine == 'steady_state':
        allX_full = ssr_filter.ssr_states_fast(y, params)
    else:
        raise ValueError(f'unknown engine {engine}')
    # allX_full shape is (time, freq, state_dim) where state_dim is 2 (real/imaginary)
    z = allX_full[:, :, 0] + 1j * allX_full[:, :, 1]
    return _channel_oscillator_features(z, params['freqs'], include_phase, include_pac, pac_mode)


def extractSSPE(data, initParams_list, include_phase=True, include_pac=True, pac_mode='mvl', engine='kalman', n_jobs=4):
    """
    Extract state-space rhythms (SSR) features, also called state-space phase estimation (SSPE) in the code.

    Tracks several oscillators per channel and extracts amplitude, phase and phase-amplitude coupling (PAC) features
    in the same windows as extractHG.

    Parameters
    ----------
    data : array (samples, channels)
        EEG time series data
    initParams_list : list of dict
        Oscillator parameters of every channel, as returned by notebookfunctions.get_initParams
        (freqs, Fs, ampVec, sigmaFreqs, sigmaObs, windowSize).
    include_phase : bool, optional
        Whether to include phase features for low-frequency oscillators (<20 Hz).
        Phase features are represented as sine and cosine components. Default is True.
    include_pac : bool, optional
        Whether to include phase-amplitude coupling features between low-frequency
        oscillators and high-gamma oscillators. Default is True.
    pac_mode : {'mvl', 'complex'}
        See _channel_oscillator_features. 'mvl' reproduces the published features.
    engine : {'kalman', 'steady_state'}
        'kalman' runs the per-sample Kalman filter in phaseEM (published results).
        'steady_state' runs the equivalent steady-state LTI filter (ssr_filter.py);
        identical after the ~1 s gain transient (dropped anyway with the first 10 s) and
        orders of magnitude faster.

    Returns
    -------
    feat : array (windows, features)
        Per channel and oscillator: amplitude, then for low-frequency oscillators the sine and cosine of the phase
        (if include_phase=True) and PAC (if include_pac=True).
    """
    data = ssr_preprocess(data)
    n_channels = data.shape[1]
    print(f'Starting parallel SSPE extraction for {n_channels} channels ({engine})...')
    blocks = Parallel(n_jobs=n_jobs)(
        delayed(_ssr_channel_features)(data[:, ch], initParams_list[ch], include_phase, include_pac, pac_mode, engine)
        for ch in range(n_channels)
    )
    return np.hstack(blocks)


# ---------------------------------------------------------------------------------------
# Bandpass features
# ---------------------------------------------------------------------------------------

HG_TIMINGS = ('causal', 'delay_compensated', 'verwoert', 'streaming_iir', 'buffered')


def iir_sos(kind):
    """IIR filters as in Verwoert et al. (2022): 4th-order Butterworth (scipy.signal.iirfilter defaults)."""
    if kind == 'hg':
        return scipy.signal.iirfilter(4, [70 / (sr / 2), 170 / (sr / 2)], btype='bandpass', output='sos')
    if kind == 'lp':
        return scipy.signal.iirfilter(4, 20 / (sr / 2), btype='lowpass', output='sos')
    if kind == 'notch':
        return np.vstack(
            [
                scipy.signal.iirfilter(4, [98 / (sr / 2), 102 / (sr / 2)], btype='bandstop', output='sos'),
                scipy.signal.iirfilter(4, [148 / (sr / 2), 152 / (sr / 2)], btype='bandstop', output='sos'),
            ]
        )
    raise ValueError(kind)


def _window_stats_full(hg_amplitude, lp_filtered, analytic_lp, starts, stops, want_lp):
    """Window means of quantities computed on the whole signal."""
    st = {'hg': window_mean(hg_amplitude, starts, stops)}
    if want_lp:
        lp_unit = np.exp(1j * np.angle(analytic_lp))
        st['lp_amp'] = window_mean(np.abs(analytic_lp), starts, stops)
        st['lp_unit'] = window_mean(lp_unit, starts, stops)
        st['lmp'] = window_mean(lp_filtered, starts, stops)
        st['pac'] = window_mean(hg_amplitude * lp_unit, starts, stops)
    return st


def _window_stats_buffered(data, starts, stops, want_lp, buffer_ms=400, chunk=256):
    """
    Causal, buffer-wise zero-phase estimation: for every 50 ms window, the preceding buffer of
    `buffer_ms` that ENDS at the last sample of the window is filtered forward-backward (IIR, as in
    Verwoert et al.), Hilbert-transformed within the buffer, and the quantities are averaged over the
    window, i.e. the last 50 ms of the buffer. Only data up to the end of the window is used.
    """
    n_buf = int(round(buffer_ms / 1000 * sr))
    hg_sos = np.vstack([iir_sos('hg'), iir_sos('notch')])
    lp_sos = iir_sos('lp')
    n_win, n_ch = len(starts), data.shape[1]
    st = {'hg': np.zeros((n_win, n_ch))}
    if want_lp:
        st.update(
            lp_amp=np.zeros((n_win, n_ch)),
            lp_unit=np.zeros((n_win, n_ch), complex),
            lmp=np.zeros((n_win, n_ch)),
            pac=np.zeros((n_win, n_ch), complex),
        )

    def process(idx, segs):
        """Fill the statistics of the windows idx from segs (n, n_buf, n_ch), whose last samples are the window."""
        L = stops[idx[0]] - starts[idx[0]]
        z_hg = scipy.signal.hilbert(scipy.signal.sosfiltfilt(hg_sos, segs, axis=1), axis=1)[:, -L:, :]
        a_hg = np.abs(z_hg)
        st['hg'][idx] = a_hg.mean(axis=1)
        if want_lp:
            lp = scipy.signal.sosfiltfilt(lp_sos, segs, axis=1)
            z_lp = scipy.signal.hilbert(lp, axis=1)[:, -L:, :]
            unit = np.exp(1j * np.angle(z_lp))
            st['lp_amp'][idx] = np.abs(z_lp).mean(axis=1)
            st['lp_unit'][idx] = unit.mean(axis=1)
            st['lmp'][idx] = lp[:, -L:, :].mean(axis=1)
            st['pac'][idx] = (a_hg * unit).mean(axis=1)

    full = np.where(stops >= n_buf)[0]
    early = np.where(stops < n_buf)[0]
    # first ~0.4 s (inside the discarded 10 s initialisation segment): shorter buffers; windows ending before
    # 128 samples are too short to filter and copy the first computable window
    min_len = 128
    first_ok = None
    for w in early:
        if stops[w] >= min_len:
            process(np.array([w]), data[None, : stops[w], :])
            first_ok = w if first_ok is None else first_ok
    if first_ok is None:
        first_ok = full[0]
        process(full[:1], np.ascontiguousarray(data[None, stops[first_ok] - n_buf : stops[first_ok], :]))
    for w in early[stops[early] < min_len]:
        for k in st:
            st[k][w] = st[k][first_ok]
    win = np.lib.stride_tricks.sliding_window_view(data, n_buf, axis=0)  # (T-n_buf+1, n_ch, n_buf)
    for c in range(0, len(full), chunk):
        idx = full[c : c + chunk]
        process(idx, np.ascontiguousarray(win[stops[idx] - n_buf].transpose(0, 2, 1)))
    return st


def extractHG(
    data,
    low_pass=False,
    lp_phase=True,
    include_pac=False,
    pac_mode='mvl',
    include_lmp=False,
    timing='causal',
    buffer_ms=400,
):
    """
    Extract high-gamma band envelope features and optional low-pass amplitude/phase/PAC.

    With the default arguments this reproduces the published 'HG bandpass' (low_pass=False)
    and 'HG + LP bandpass' (low_pass=True) features exactly.

    Parameters
    ----------
    data : array (samples, channels)
        EEG time series data.
    low_pass : bool, optional
        If True, include low-pass (<20 Hz) amplitude (and by default phase) components.
    lp_phase : bool, optional
        Include sin/cos of the window-mean low-pass phase (only with low_pass=True).
        Set to False for an 'HG + LP amplitude' model that mirrors amplitude-only SSR.
    include_pac : bool, optional
        Add bandpass phase-amplitude coupling between the low-pass phase and the
        high-gamma envelope, computed exactly as the SSR PAC feature
        (|mean(A_HG * exp(i*phi_LP))| per 50 ms window, or its real/imaginary parts
        with pac_mode='complex'). Only with low_pass=True.
    include_lmp : bool, optional
        Add the window mean of the low-pass filtered voltage itself (local motor
        potential). Control for what the low-frequency 'phase' features encode.
    timing : str
        How the band-limited signals and their analytic signal are obtained:
        'causal' (default, published in the draft): 409-tap Hamming FIR applied causally, so features lag
            the signal by 199 ms; notch filters and Hilbert transform on the whole recording (not causal).
        'delay_compensated': the same FIR applied centred (zero phase), i.e. no delay, not causal.
        'verwoert': exactly the original Verwoert et al. (2022) code: 4th-order Butterworth IIR applied
            forward-backward (sosfiltfilt) to the whole recording, Hilbert transform of the whole recording.
            Zero delay, offline, not causal. (Low-pass: 4th-order Butterworth at 20 Hz, same procedure.)
        'streaming_iir': as in the real-time system of Angrick et al. (2021): the same IIR filters applied
            causally with continuous filter state (sosfilt), and the log power of each 50 ms window as the
            feature (no Hilbert transform). Causal, delay of a few ms. HG only (low_pass must be False).
        'buffered': causal buffer-wise estimation: for each window, the preceding `buffer_ms` of data ending
            at the last sample of the window is filtered forward-backward with the 'verwoert' IIR filters,
            Hilbert-transformed within the buffer, and averaged over the last 50 ms. Causal, no nominal
            delay, but the estimate sits at the edge of the buffer.
    buffer_ms : float
        Buffer length for timing='buffered'.

    Returns
    -------
    feat : array (windows, channels) when low_pass=False, otherwise (windows, channels*k)
        with per-channel column order [lp_amp, (lp_sin, lp_cos), (lmp), (pac...), hg_amp].
        The default low_pass=True layout is [lp_amp, lp_sin, lp_cos, hg_amp] (k=4).
    """
    if timing not in HG_TIMINGS:
        raise ValueError(f'unknown timing {timing}; choose from {HG_TIMINGS}')
    data = scipy.signal.detrend(data, axis=0)
    n_channels = data.shape[1]
    starts, stops = window_bounds(data.shape[0])

    if timing == 'streaming_iir':
        if low_pass:
            raise NotImplementedError("timing='streaming_iir' provides high-gamma log power only")
        x = scipy.signal.sosfilt(np.vstack([iir_sos('hg'), iir_sos('notch')]), data, axis=0)
        return np.log(window_mean(x**2, starts, stops) + np.finfo(float).tiny)

    if timing == 'buffered':
        st = _window_stats_buffered(data, starts, stops, low_pass, buffer_ms)
    else:
        if timing == 'verwoert':
            data_hg_filtered = scipy.signal.sosfiltfilt(iir_sos('hg'), data, axis=0)
        else:
            n_taps = fir_taps()
            hg_filter = scipy.signal.firwin(n_taps, [70 / (sr / 2), 170 / (sr / 2)], pass_zero=False, window='hamming')
            data_hg_filtered = _apply_fir(hg_filter, data, timing)

        # Line-noise harmonics inside the band (98-102 Hz and 148-152 Hz), one zero-phase filter after the other
        for edges in ((98, 102), (148, 152)):
            sos = scipy.signal.iirfilter(4, [f / (sr / 2) for f in edges], btype='bandstop', output='sos')
            data_hg_filtered = scipy.signal.sosfiltfilt(sos, data_hg_filtered, axis=0)

        # Envelope
        hg_amplitude = np.abs(scipy.signal.hilbert(data_hg_filtered, axis=0))
        del data_hg_filtered

        data_lp_filtered = analytic_lp = None
        if low_pass:
            if timing == 'verwoert':
                data_lp_filtered = scipy.signal.sosfiltfilt(iir_sos('lp'), data, axis=0)
            else:
                lp_filter = scipy.signal.firwin(fir_taps(), 20 / (sr / 2), pass_zero='lowpass', window='hamming')
                data_lp_filtered = _apply_fir(lp_filter, data, timing)
            analytic_lp = scipy.signal.hilbert(data_lp_filtered, axis=0)
        st = _window_stats_full(hg_amplitude, data_lp_filtered, analytic_lp, starts, stops, low_pass)

    if not low_pass:
        return st['hg']

    # Features of every channel, then interleaved per channel: [ch0 features..., ch1 features..., ...]
    blocks = [st['lp_amp']]  # lp_amp
    if lp_phase:
        blocks += [np.imag(st['lp_unit']), np.real(st['lp_unit'])]  # lp_sin, lp_cos
    if include_lmp:
        blocks.append(st['lmp'])  # lmp
    if include_pac:
        if pac_mode == 'mvl':
            blocks.append(np.abs(st['pac']))
        elif pac_mode == 'complex':
            blocks += [np.real(st['pac']), np.imag(st['pac'])]
        else:
            raise ValueError(f'unknown pac_mode {pac_mode}')
    blocks.append(st['hg'])  # hg_amp
    return np.stack(blocks, axis=2).reshape(len(starts), n_channels * len(blocks))


def _matched_band(params, osc_idx, bandwidth, ssr_summary):
    """Pass band (Hz) of the bandpass filter that replaces one SSR oscillator."""
    f0 = float(params['freqs'][osc_idx])
    if bandwidth == 'ssr':
        lo, hi = ssr_summary[osc_idx]['f_lo'], ssr_summary[osc_idx]['f_hi']
    else:
        lo, hi = f0 - bandwidth / 2.0, f0 + bandwidth / 2.0
    hi = min(hi, sr / 2 - 2.0)
    return lo, hi


def _segment_oscillator_features(zseg, freqs, include_phase=True, include_pac=True, pac_mode='mvl'):
    """
    Same features as _channel_oscillator_features, but from window-wise analytic signals
    zseg (windows, samples_in_window, n_osc), e.g. buffer-wise (causal) estimates.
    """
    freqs = np.asarray(freqs, dtype=float)
    amp = np.abs(zseg)
    unit = np.exp(1j * np.angle(zseg))
    hg = _pac_partner(freqs) if include_pac else None
    cols = []
    for k, f in enumerate(freqs):
        cols.append(amp[:, :, k].mean(axis=1))
        if f < LOW_FREQ_THRESHOLD:
            if include_phase:
                cm = unit[:, :, k].mean(axis=1)
                cols += [np.imag(cm), np.real(cm)]
            if include_pac:
                pz = (amp[:, :, hg] * unit[:, :, k]).mean(axis=1)
                if pac_mode == 'mvl':
                    cols.append(np.abs(pz))
                elif pac_mode == 'complex':
                    cols += [np.real(pz), np.imag(pz)]
                else:
                    raise ValueError(f'unknown pac_mode {pac_mode}')
    return np.column_stack(cols)


def _iir_band_sos(lo, hi, order=4):
    """4th-order Butterworth band-pass (low-pass if the band reaches ~DC), as in Verwoert et al."""
    if lo < 1.0:
        return scipy.signal.iirfilter(order, hi / (sr / 2), btype='lowpass', output='sos')
    return scipy.signal.iirfilter(order, [lo / (sr / 2), hi / (sr / 2)], btype='bandpass', output='sos')


def _buffered_analytic_1d(y, sos, stops, L, n_buf, chunk=2048):
    """Buffer-wise zero-phase filtering + Hilbert of a 1-D signal; returns (windows, L) analytic values."""
    out = np.zeros((len(stops), L), dtype=complex)
    ok = np.where(stops >= n_buf)[0]
    win = np.lib.stride_tricks.sliding_window_view(y, n_buf)
    for c in range(0, len(ok), chunk):
        idx = ok[c : c + chunk]
        seg = scipy.signal.sosfiltfilt(sos, win[stops[idx] - n_buf], axis=1)
        out[idx] = scipy.signal.hilbert(seg, axis=1)[:, -L:]
    out[stops < n_buf] = out[ok[0]]  # first 0.4 s (inside the discarded 10 s): copy first full window
    return out


def _bandpass_matched_channel(y, params, include_phase, include_pac, pac_mode, bandwidth, timing, buffer_ms=400):
    """Analytic signals of bandpass filters centred on the channel's SSR oscillators."""
    ssr_summary = None
    if bandwidth == 'ssr':
        f_max = min(sr / 2 - 1, 1.5 * max(params['freqs']) + 40)
        ssr_summary = ssr_filter.summarize_oscillator_filters(params, f_max=f_max, df=0.1)
    bands = [_matched_band(params, k, bandwidth, ssr_summary) for k in range(len(params['freqs']))]
    if timing == 'buffered':
        starts, stops = window_bounds(len(y))
        L = int(stops[0] - starts[0])
        n_buf = int(round(buffer_ms / 1000 * sr))
        zseg = np.stack([_buffered_analytic_1d(y, _iir_band_sos(lo, hi), stops, L, n_buf) for lo, hi in bands], axis=2)
        return _segment_oscillator_features(zseg, params['freqs'], include_phase, include_pac, pac_mode), bands
    z = np.zeros((len(y), len(params['freqs'])), dtype=complex)
    for k, (lo, hi) in enumerate(bands):
        if timing == 'verwoert':
            z[:, k] = scipy.signal.hilbert(scipy.signal.sosfiltfilt(_iir_band_sos(lo, hi), y))
        else:
            n_taps = fir_taps()
            if lo < 1.0:  # band reaching (close to) DC: low-pass
                b = scipy.signal.firwin(n_taps, hi / (sr / 2), pass_zero='lowpass', window='hamming')
            else:
                b = scipy.signal.firwin(n_taps, [lo / (sr / 2), hi / (sr / 2)], pass_zero=False, window='hamming')
            z[:, k] = scipy.signal.hilbert(_apply_fir(b, y, timing))
    return _channel_oscillator_features(z, params['freqs'], include_phase, include_pac, pac_mode), bands


def extractBandpassMatched(
    data,
    initParams_list,
    include_phase=True,
    include_pac=True,
    pac_mode='mvl',
    bandwidth='ssr',
    timing='causal',
    n_jobs=4,
    return_bands=False,
):
    """
    Bandpass counterpart of extractSSPE: for every SSR oscillator of every channel, a bandpass
    filter + Hilbert transform is used instead of the Kalman filter. Same preprocessing, same oscillator
    frequencies, same feature layout and feature definitions as extractSSPE, so the ONLY difference between the two
    feature sets is how the analytic signal of each oscillator is estimated.

    Parameters
    ----------
    bandwidth : 'ssr' or float
        'ssr': use the -3 dB passband of the steady-state SSR filter of each oscillator
        (ssr_filter.summarize_oscillator_filters), i.e. match centre frequency AND bandwidth.
        float: fixed bandwidth in Hz centred on the oscillator frequency.
    timing : {'buffered', 'verwoert', 'causal', 'delay_compensated'}
        'buffered' / 'verwoert': 4th-order Butterworth IIR at the matched band, applied forward-backward on the
        400 ms buffer ending at each window (causal) or on the whole recording (offline); see extractHG.
        'causal' / 'delay_compensated': 409-tap FIR as in the draft.
    """
    data = ssr_preprocess(data)
    n_channels = data.shape[1]
    print(f'Starting matched-bandpass extraction for {n_channels} channels ({timing}, bw={bandwidth})...')
    out = Parallel(n_jobs=n_jobs)(
        delayed(_bandpass_matched_channel)(
            data[:, ch], initParams_list[ch], include_phase, include_pac, pac_mode, bandwidth, timing
        )
        for ch in range(n_channels)
    )
    feat = np.hstack([f for f, _ in out])
    if return_bands:
        return feat, [b for _, b in out]
    return feat


# ---------------------------------------------------------------------------------------
# Temporal context, labels and target spectrogram
# ---------------------------------------------------------------------------------------


def stackFeatures(features, modelOrder=4, stepSize=5, causal=False):
    """
    Add temporal context to each window by stacking neighbouring feature vectors.

    Parameters
    ----------
    features : array (windows, features)
        Feature time series.
    modelOrder : int
        Number of context frames before and after the current window.
    stepSize : int
        Spacing of the context frames in windows (5 windows = 50 ms, i.e. non-overlapping frames).
    causal : bool
        False (default, published): frames t-modelOrder*stepSize ... t+modelOrder*stepSize,
        i.e. +-200 ms around the current frame (200 ms look-ahead).
        True: the same number of frames, but only from the past,
        t-2*modelOrder*stepSize ... t (0 to -400 ms), so the decoder needs no future data.
        Output rows are aligned with the same frames t as in the non-causal case; the first
        modelOrder*stepSize rows reuse the first frame for unavailable past context.

    Returns
    -------
    featStacked : array (windows - 2*modelOrder*stepSize, features*(2*modelOrder+1))
        Stacked feature matrix.
    """
    half = modelOrder * stepSize
    centres = np.arange(half, features.shape[0] - half)
    offsets = np.arange(-2 * half, 1, stepSize) if causal else np.arange(-half, half + 1, stepSize)
    idx = np.clip(centres[:, None] + offsets[None, :], 0, features.shape[0] - 1)
    return features[idx, :].reshape(len(centres), -1)


def downsampleLabels(labels):
    """Most frequent label (e.g. the prompted word) in every window, for labels sampled like the sEEG."""
    starts, stops = window_bounds(labels.shape[0])
    newLabels = np.empty(len(starts), dtype='S15')
    for w, (start, stop) in enumerate(zip(starts, stops)):
        vals, counts = np.unique(labels[start:stop], return_counts=True)
        newLabels[w] = vals[np.argmax(counts)]
    return newLabels


def extractMelSpecs(audio, sr, numFilter=23):
    """
    Logarithmic mel-scaled spectrogram in the same windows as the neural features.

    Parameters
    ----------
    audio : array (samples,)
        Audio signal.
    sr : int
        Sampling rate of the audio (Hz).
    numFilter : int
        Number of triangular filters in the mel filter bank.

    Returns
    -------
    spectrogram : array (windows, numFilter)
    """
    numWindows = int(np.floor((audio.shape[0] - winL * sr) / (frameshift * sr)))
    win = scipy.signal.windows.hann(int(np.floor(winL * sr + 1)))[:-1]
    spectrogram = np.zeros((numWindows, int(np.floor(winL * sr / 2 + 1))), dtype='complex')
    for w in range(numWindows):
        start_audio = int(np.floor((w * frameshift) * sr))
        stop_audio = int(np.floor(start_audio + winL * sr))
        spectrogram[w, :] = np.fft.rfft(win * audio[start_audio:stop_audio])
    mfb = MelFilterBank(spectrogram.shape[1], numFilter, sr)
    return mfb.toLogMels(np.abs(spectrogram)).astype('float')


def nameVector(elecs, modelOrder=4):
    """Names of the stacked features of all electrodes, e.g. 'LA1T-4' ... 'LA1T4' (context frame after the T)."""
    offsets = range(-modelOrder, modelOrder + 1)
    return np.array([f'{str(e)[:10]}T{off}' for off in offsets for e in np.ravel(elecs)])


def load_participant(pt):
    """Load sEEG, audio, word markers and channel names of one participant from the iBIDS dataset."""
    with NWBHDF5IO(str(config.recording_file(pt, 'ieeg.nwb')), 'r') as io:
        acquisition = io.read().acquisition
        eeg = acquisition['iEEG'].data[:]
        audio = acquisition['Audio'].data[:]
        words = np.array(acquisition['Stimulus'].data[:], dtype=str)
    channels = pd.read_csv(config.recording_file(pt, 'channels.tsv'), delimiter='\t')
    return eeg, audio, words, np.array(channels['name'])


def extract_spectrogram(pt, audio=None, words=None, channels=None, save=True):
    """
    Ground-truth log-mel spectrogram, word labels and feature names, aligned to STACKED features
    (both ends trimmed by modelOrder*stepSize windows, as in the original Verwoert et al. code).
    This is the {pt}_spec.npy that reconstruct() expects.
    """
    if audio is None:
        _, audio, words, channels = load_participant(pt)
    audio_sr, target_sr = 48000, 16000
    audio = scipy.signal.decimate(audio, audio_sr // target_sr)
    scaled = np.int16(audio / np.max(np.abs(audio)) * 32767)
    trim = modelOrder * stepSize
    melSpec = extractMelSpecs(scaled, target_sr)
    melSpec = melSpec[trim : melSpec.shape[0] - trim, :]
    words = downsampleLabels(words)
    words = words[trim : words.shape[0] - trim]
    if save:
        out = config.features_dir()
        out.mkdir(parents=True, exist_ok=True)
        scipy.io.wavfile.write(out / f'{pt}_orig_audio.wav', target_sr, scaled)
        np.save(out / f'{pt}_procWords.npy', words)
        np.save(out / f'{pt}_spec.npy', melSpec)
        np.save(out / f'{pt}_feat_names.npy', nameVector(channels, modelOrder=modelOrder))
    return melSpec


def run_extract_features(
    pt,
    initParams_list=None,
    SSPE=True,
    include_phase=True,
    include_pac=True,
    low_pass=False,
    saveAs=None,
    stack=False,
    **kwargs,
):
    """
    Extract the neural features of one participant and save them.

    The ground-truth spectrogram is produced by extract_spectrogram(pt).

    Parameters
    ----------
    pt : str
        Participant identifier (e.g., 'sub-01').
    initParams_list : list of dict
        Oscillator parameters per channel (notebookfunctions.get_initParams). Required if SSPE=True.
    SSPE : bool, optional
        If True, use SSR features (extractSSPE). If False, use bandpass features (extractHG).
    include_phase, include_pac : bool, optional
        Include phase and phase-amplitude coupling in the SSR features.
    low_pass : bool, optional
        Include low-pass features in the bandpass features.
    saveAs : str, optional
        Suffix of the feature file, {pt}{saveAs}.npy. Default: '_SSPEfeat' or '_causalfeat'.
    stack : bool, optional
        Stack temporal context before saving. Default False: features are saved UNSTACKED,
        which is what reconstruct(..., unstacked=True) expects and how all published
        results were produced (the 10 s initialisation segment is dropped before stacking).
    **kwargs
        Passed on to extractSSPE / extractHG (e.g. pac_mode, engine, timing, lp_phase).

    Returns
    -------
    feat : array (windows, features)
    """
    eeg = load_participant(pt)[0]
    if SSPE:
        feat = extractSSPE(eeg, initParams_list, include_phase=include_phase, include_pac=include_pac, **kwargs)
    else:
        feat = extractHG(eeg, low_pass=low_pass, **kwargs)
    if stack:
        feat = stackFeatures(feat, modelOrder=modelOrder, stepSize=stepSize)

    suffix = saveAs or ('_SSPEfeat' if SSPE else '_causalfeat')
    config.features_dir().mkdir(parents=True, exist_ok=True)
    np.save(config.features_dir() / f'{pt}{suffix}.npy', feat)
    return feat
