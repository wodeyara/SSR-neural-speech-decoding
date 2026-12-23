"""Synthetic recordings in the layout of the public dataset, so that the tests need neither the data nor SOMATA."""

import datetime

import matplotlib
import numpy as np
import pytest
import scipy.signal
from pynwb import NWBHDF5IO, NWBFile, TimeSeries

matplotlib.use('Agg')

FS = 1024
AUDIO_FS = 48000
PARTICIPANT = 'sub-01'


def bandpass(x, low, high):
    return scipy.signal.sosfiltfilt(scipy.signal.butter(4, [low, high], btype='band', fs=FS, output='sos'), x)


def make_recording(seconds=60, n_channels=3, seed=0):
    """
    sEEG (samples, channels), audio and stimulus words.

    High gamma follows the envelope of the audio in every channel, on top of 1/f noise, a slow rhythm and line noise.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(seconds * FS) / FS
    lowpass = scipy.signal.butter(2, 1.5, fs=FS, output='sos')
    envelope = np.clip(scipy.signal.sosfiltfilt(lowpass, rng.standard_normal(len(t))) * 12, 0, None)
    eeg = np.zeros((len(t), n_channels))
    for channel in range(n_channels):
        background = scipy.signal.detrend(np.cumsum(rng.standard_normal(len(t))) * 0.6)
        high_gamma = (4 + 30 * envelope) * bandpass(rng.standard_normal(len(t)), 70, 170)
        rhythms = 6 * np.sin(2 * np.pi * (5 + channel) * t) + 3 * np.sin(2 * np.pi * 50 * t)
        eeg[:, channel] = background + high_gamma + rhythms
    t_audio = np.arange(seconds * AUDIO_FS) / AUDIO_FS
    audio = (0.2 * np.interp(t_audio, t, envelope) + 1e-3) * rng.standard_normal(len(t_audio))
    words = np.array(['', 'huis', 'boom', 'fiets'], dtype=object)[(t // 3).astype(int) % 4]
    return eeg, audio, words


@pytest.fixture(scope='session')
def recording():
    return make_recording()


@pytest.fixture(scope='session')
def dataset(tmp_path_factory, recording):
    """Root folder of an iBIDS dataset with one participant."""
    eeg, audio, words = recording
    root = tmp_path_factory.mktemp('bids')
    folder = root / PARTICIPANT / 'ieeg'
    folder.mkdir(parents=True)
    nwb = NWBFile('synthetic', PARTICIPANT, datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc))
    for name, data, rate in (('iEEG', eeg, FS), ('Audio', audio, AUDIO_FS), ('Stimulus', words, FS)):
        nwb.add_acquisition(TimeSeries(name=name, data=data, unit='n/a', rate=float(rate)))
    with NWBHDF5IO(folder / f'{PARTICIPANT}_task-wordProduction_ieeg.nwb', 'w') as io:
        io.write(nwb)
    rows = [f'LA{i + 1}\tregion{i}' for i in range(eeg.shape[1])]
    (folder / f'{PARTICIPANT}_task-wordProduction_channels.tsv').write_text('\n'.join(['name\tdescription', *rows]))
    return root


@pytest.fixture
def workspace(dataset, tmp_path, monkeypatch):
    """Point every folder of the project to the synthetic dataset and to temporary folders."""
    monkeypatch.setenv('SSR_PATH_BIDS', str(dataset))
    for variable in ('SOMATA', 'FEATURES', 'RESULT'):
        folder = tmp_path / variable.lower()
        folder.mkdir()
        monkeypatch.setenv(f'SSR_PATH_{variable}', str(folder))
    return tmp_path


@pytest.fixture
def oscillators():
    """Oscillator parameters of three channels: low-frequency, beta and high-gamma oscillators."""

    def channel(freqs, damping, noise):
        return dict(
            freqs=np.array(freqs, float),
            Fs=FS,
            ampVec=np.array(damping, float),
            sigmaFreqs=np.array(noise, float),
            sigmaObs=1.0,
            windowSize=2000,
        )

    return [
        channel([5, 95], [0.98, 0.93], [2.0, 1.0]),
        channel([6, 25, 85], [0.97, 0.95, 0.92], [2.0, 1.0, 1.0]),
        channel([80, 7, 130], [0.93, 0.98, 0.9], [1.0, 2.0, 0.5]),
    ]
