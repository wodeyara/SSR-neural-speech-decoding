"""From the recording to decoding results, with SOMATA parameters written by the test."""

import json
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from ssr_decoding import config, experiments
from ssr_decoding import extract_features as ef
from ssr_decoding import notebookfunctions as nf
from ssr_decoding import reconstruction_minimal as rm


def write_somata_results(folder, participant='sub-01'):
    """Three channels; the second one has no high-gamma oscillator and an oscillator on the line noise."""

    def channel(freqs):
        n = len(freqs)
        return dict(freqs=freqs, damping=[0.95] * n, sigma2=[1.0] * n, obs_noise_R=1.0)

    channels = {'0': channel([5.0, 95.0]), '1': channel([6.0, 30.0, 100.5]), '2': channel([7.0, 90.0, 120.0])}
    path = folder / f'{participant}_somata_results.json'
    path.write_text(json.dumps({'participant': participant, 'channels': channels}))


def test_missing_recording_is_explained(workspace):
    with pytest.raises(FileNotFoundError, match='SSR_PATH_BIDS'):
        config.recording_file('sub-99', 'ieeg.nwb')


@pytest.mark.parametrize(
    'knee, added, selected',
    [
        (3, [5, 90, 20, 30, 40], 3),  # model at the knee
        (0, [5, 90, 20, 30, 40], 2),  # at least three oscillators
        (2, [5, 20, 30, 40, 90], 4),  # first model with a high-gamma oscillator
        (2, [5, 90, 20, 120, 40], 3),  # the next model adds a second high-gamma oscillator
        (2, [5, 90, 20, 93, 40], 2),  # which has to be more than 5 Hz away from the others
        (3, [5, 20, 30, 40, 50], 3),  # none found: the template is added later
    ],
)
def test_selection_of_the_somata_model(knee, added, selected, monkeypatch):
    helpers = ModuleType('helper_functions')
    helpers.get_knee = lambda ll: knee
    for name in ('somata', 'somata.oscillator_search'):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, 'somata.oscillator_search.helper_functions', helpers)
    models = [SimpleNamespace(freq=np.array(added[: i + 1], float)) for i in range(len(added))]
    search = SimpleNamespace(ll=np.arange(len(added)), fitted_osc=models, get_knee_osc=lambda: models[knee])
    index, model = nf.select_somata_model(search)
    assert index == selected
    assert model is models[selected]


def test_every_channel_gets_a_high_gamma_oscillator(workspace):
    write_somata_results(config.somata_dir())
    params = nf.get_initParams('sub-01')
    assert len(params) == 3
    for channel in params:
        assert ef.is_high_gamma(channel['freqs']).any()
        assert len(channel['freqs']) == len(channel['ampVec']) == len(channel['sigmaFreqs'])
        assert not np.any(np.abs(channel['freqs'] - 100) < 2)  # line-noise oscillator removed


def test_decoding_from_recording_to_results(workspace, monkeypatch):
    write_somata_results(config.somata_dir())
    monkeypatch.setattr(rm, 'N_RANDOM', 5)
    names = ['HG_buf', 'SSR_amp', 'SSR_pac']
    experiments.ensure_features('sub-01', names, n_jobs=1)
    for name in names:
        np.random.seed(0)
        prefix = experiments.result_prefix(name, causal_stack=True)
        rm.reconstruct(
            pts=['sub-01'],
            n_comp=[1, 2, 4],
            feat_suffix=f'{experiments.FEATURE_SETS[name].suffix}.npy',
            unstacked=True,
            saveAs=prefix,
            causal_stack=True,
        )
        r = np.load(config.results_dir() / f'{prefix}linearResults.npy')
        assert r.shape == (1, rm.N_FOLDS, rm.N_MEL_BINS)
        assert r.mean() > 0.3  # high gamma follows the audio in the synthetic recording
        assert set(np.ravel(np.load(config.results_dir() / f'{prefix}nComp.npy'))) <= {1, 2, 4}


def test_unknown_model_is_rejected(workspace):
    write_somata_results(config.somata_dir())
    experiments.ensure_features('sub-01', ['HG_buf'], n_jobs=1)
    with pytest.raises(ValueError, match='model'):
        rm.reconstruct(pts=['sub-01'], model='unknown', feat_suffix='_bp_hg_buf.npy', unstacked=True)


def test_audio_synthesis():
    spectrogram = np.random.default_rng(0).standard_normal((100, 23))
    audio = rm.createAudio(spectrogram)
    assert audio.dtype == np.int16
    assert len(audio) == pytest.approx(100 * 0.01 * rm.AUDIO_SR, rel=0.1)
