"""Feature extraction: windows, SSR features, bandpass features, stacking and target spectrogram."""

import numpy as np
import pytest

import benchmark_runtime
from ssr_decoding import extract_features as ef


@pytest.fixture(scope='module')
def eeg(recording):
    return recording[0][: 25 * ef.sr]


def n_low_frequency(params_list):
    return sum(int(np.sum(params['freqs'] < ef.LOW_FREQ_THRESHOLD)) for params in params_list)


def n_oscillators(params_list):
    return sum(len(params['freqs']) for params in params_list)


def test_windows_are_50_ms_with_a_10_ms_shift():
    starts, stops = ef.window_bounds(10_000)
    assert len(starts) == 971
    assert set(stops - starts) == {51}
    np.testing.assert_allclose(starts / ef.sr, np.arange(971) * 0.01, atol=1 / ef.sr)


def test_window_mean_equals_the_mean_of_every_window():
    x = np.random.default_rng(0).standard_normal((3000, 2))
    starts, stops = ef.window_bounds(len(x))
    expected = np.array([x[a:b].mean(axis=0) for a, b in zip(starts, stops)])
    np.testing.assert_allclose(ef.window_mean(x, starts, stops), expected, atol=1e-12)


def test_high_gamma_range_is_inclusive():
    np.testing.assert_array_equal(ef.is_high_gamma([69.9, 70, 120, 170, 170.1]), [False, True, True, True, False])


@pytest.mark.parametrize(
    ('phase', 'pac', 'mode', 'per_low_frequency'),
    [(False, False, 'mvl', 0), (True, False, 'mvl', 2), (True, True, 'mvl', 3), (True, True, 'complex', 4)],
)
def test_ssr_feature_sets(eeg, oscillators, phase, pac, mode, per_low_frequency):
    features = ef.extractSSPE(
        eeg, oscillators, include_phase=phase, include_pac=pac, pac_mode=mode, engine='steady_state', n_jobs=1
    )
    n_columns = n_oscillators(oscillators) + per_low_frequency * n_low_frequency(oscillators)
    assert features.shape == (len(ef.window_bounds(len(eeg))[0]), n_columns)
    assert np.isfinite(features).all()


def test_both_ssr_engines_give_the_same_features(eeg, oscillators):
    short = eeg[: 8 * ef.sr]
    kalman = ef.extractSSPE(short, oscillators, engine='kalman', n_jobs=1)
    steady = ef.extractSSPE(short, oscillators, engine='steady_state', n_jobs=1)
    np.testing.assert_allclose(steady[500:], kalman[500:], atol=1e-6 * np.abs(kalman).max())


def test_streaming_ssr_gives_the_same_features(eeg, oscillators):
    offline = ef.extractSSPE(eeg, oscillators, engine='steady_state')
    x = ef.ssr_preprocess(eeg)
    ssr = benchmark_runtime.StreamingSSR(oscillators)
    states = np.zeros((len(x), ssr.n_osc), complex)
    for start in range(ssr.start, len(x), 97):  # blocks of new samples; the state is carried over
        states[start : start + 97] = ssr.update(x[start : start + 97])
    starts, stops = ef.window_bounds(len(x))
    windows = np.flatnonzero(starts >= ssr.start)
    streaming = np.array([ssr.features(states[starts[w] : stops[w]]) for w in windows])
    np.testing.assert_allclose(streaming, offline[windows], atol=1e-9 * np.abs(offline).max())


def test_pac_needs_a_high_gamma_oscillator(eeg, oscillators):
    channel = dict(oscillators[0], freqs=np.array([5.0, 30.0]))
    with pytest.raises(ValueError, match='high-gamma'):
        ef.extractSSPE(eeg[:, :1], [channel], engine='steady_state', n_jobs=1)


@pytest.mark.parametrize('timing', ef.HG_TIMINGS)
def test_bandpass_features(eeg, timing):
    n_windows, n_channels = len(ef.window_bounds(len(eeg))[0]), eeg.shape[1]
    high_gamma = ef.extractHG(eeg, low_pass=False, timing=timing)
    assert high_gamma.shape == (n_windows, n_channels)
    assert np.isfinite(high_gamma).all()


@pytest.mark.parametrize('timing', ['causal', 'verwoert', 'buffered'])
def test_bandpass_feature_columns(eeg, timing):
    n_channels = eeg.shape[1]
    columns = {
        (): 4,  # high gamma, low-frequency amplitude, sine and cosine of the phase
        ('include_pac',): 5,
        ('include_lmp',): 5,
    }
    for options, n_columns in columns.items():
        features = ef.extractHG(eeg, low_pass=True, timing=timing, **dict.fromkeys(options, True))
        assert features.shape[1] == n_columns * n_channels


@pytest.mark.parametrize('timing', ['causal', 'streaming_iir', 'buffered'])
def test_causal_bandpass_features_ignore_the_future(eeg, timing):
    changed = eeg.copy()
    changed[12 * ef.sr :] *= 5
    _, stops = ef.window_bounds(len(eeg))
    past = stops <= 12 * ef.sr
    a, b = (ef.extractHG(x, low_pass=False, timing=timing) for x in (eeg, changed))
    # detrending and notch filtering use the whole recording and change past windows only marginally
    assert np.median(np.abs(a[past] / b[past] - 1)) < 0.01
    assert np.median(np.abs(a[~past] / b[~past] - 1)) > 0.5


@pytest.mark.parametrize('timing', ['causal', 'verwoert', 'buffered'])
def test_matched_bandpass_has_the_layout_of_the_ssr_features(eeg, oscillators, timing):
    matched = ef.extractBandpassMatched(eeg, oscillators, timing=timing, n_jobs=1)
    ssr = ef.extractSSPE(eeg, oscillators, engine='steady_state', n_jobs=1)
    assert matched.shape == ssr.shape
    first_high_gamma = 1 + 3  # channel 0: amplitude, sine, cosine and PAC of the 5 Hz oscillator come first
    r = np.corrcoef(matched[1000:, first_high_gamma], ssr[1000:, first_high_gamma])[0, 1]
    assert r > (0.0 if timing == 'causal' else 0.6)  # the causal FIR lags by 199 ms


@pytest.mark.parametrize(
    ('causal', 'lags'), [(False, [-20, -15, -10, -5, 0, 5, 10, 15, 20]), (True, list(range(-40, 1, 5)))]
)
def test_stacking_adds_the_temporal_context(causal, lags):
    features = np.arange(200.0)[:, None] + np.array([[0.0, 1000.0]])  # value = window index, second feature + 1000
    stacked = ef.stackFeatures(features, modelOrder=4, stepSize=5, causal=causal)
    assert stacked.shape[1] == 9 * 2
    contexts = np.sort(stacked[stacked < 1000].reshape(len(stacked), 9), axis=1)[20:]  # first rows: padded context
    decoded_window = contexts[:, 0] - lags[0]
    np.testing.assert_array_equal(contexts - decoded_window[:, None], np.tile(lags, (len(contexts), 1)))


def test_mel_spectrogram_follows_the_loudness():
    rng = np.random.default_rng(0)
    loudness = np.repeat([0.01, 1.0, 0.01], 16000)
    spectrogram = ef.extractMelSpecs(loudness * rng.standard_normal(48000), 16000)
    assert spectrogram.shape == (len(ef.window_bounds(3 * ef.sr)[0]), 23)
    assert spectrogram[120:180].mean() > spectrogram[:80].mean() + 3
