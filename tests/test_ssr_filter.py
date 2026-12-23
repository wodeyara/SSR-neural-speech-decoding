"""The state-space filter: Kalman loop, steady-state form and frequency response."""

import numpy as np
import pytest
import scipy.signal

from ssr_decoding import extract_features as ef
from ssr_decoding import phaseEM, ssr_filter
from ssr_decoding.phaseEM import causalPhaseEM_MKmdl_noSeg


def test_steady_state_filter_equals_kalman_filter(recording, oscillators):
    y = ef.ssr_preprocess(recording[0][:10_000])
    for channel, params in enumerate(oscillators):
        _, kalman, _ = causalPhaseEM_MKmdl_noSeg(y[:, channel], params, flagNoFit=True)
        fast = ssr_filter.ssr_states_fast(y[:, channel], params)
        settled = slice(params['windowSize'] + 3000, None)
        np.testing.assert_allclose(fast[settled], kalman[settled], atol=1e-8 * np.abs(kalman).max())


def test_filter_is_causal(recording, oscillators):
    y = recording[0][:8000, 0].copy()
    before = ssr_filter.ssr_states_fast(y, oscillators[0])
    y[6000:] += 100
    after = ssr_filter.ssr_states_fast(y, oscillators[0])
    np.testing.assert_array_equal(before[:6000], after[:6000])
    assert not np.allclose(before[6000:], after[6000:])


@pytest.mark.parametrize('frequency', [7.0, 80.0])
def test_frequency_response_describes_the_filter(oscillators, frequency):
    params = oscillators[2]
    t = np.arange(20_000) / params['Fs']
    states = ssr_filter.ssr_states_fast(np.cos(2 * np.pi * frequency * t), params, start=0)
    z = states[-4096:, :, 0] + 1j * states[-4096:, :, 1]
    # response of the complex state to the positive- and negative-frequency part of the cosine
    positive, negative = ssr_filter.frequency_response(params, [frequency, -frequency]).T / 2
    carrier = np.exp(2j * np.pi * frequency * t[-4096:, None])
    np.testing.assert_allclose(z, positive * carrier + negative / carrier, atol=1e-9)


def test_oscillator_summary(oscillators):
    for params in oscillators:
        for frequency, summary in zip(params['freqs'], ssr_filter.summarize_oscillator_filters(params, f_max=250)):
            assert summary['f_lo'] <= summary['peak_freq'] <= summary['f_hi']
            assert summary['peak_freq'] == pytest.approx(frequency, abs=5)
            assert 0 < summary['group_delay_ms'] < 200


def test_group_delay_of_a_linear_phase_fir():
    taps = scipy.signal.firwin(101, 100, fs=1024)
    f_axis = np.linspace(1, 80, 200)
    _, response = scipy.signal.freqz(taps, worN=f_axis, fs=1024)
    expected = ssr_filter.fir_bandpass_group_delay_ms(101, 1024)
    np.testing.assert_allclose(ssr_filter.group_delay(response, f_axis, 1024), expected, rtol=1e-6)
    assert ssr_filter.fir_bandpass_group_delay_ms(ef.fir_taps(), ef.sr) == pytest.approx(199.2, abs=0.05)


def test_em_recovers_the_frequency_of_an_oscillation():
    rng = np.random.default_rng(0)
    fs, t = 1000, np.arange(2000) / 1000
    y = 10 * np.cos(2 * np.pi * 6 * t) + rng.standard_normal(len(t))
    result = phaseEM.fit_MKModel_multSines(y, np.array([8.0]), fs, np.array([0.99]), np.array([1.0]), 1.0, max_iter=100)
    assert np.ravel(result[0])[0] == pytest.approx(6, abs=0.5)
