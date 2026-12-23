"""Waveform synthesis from magnitude spectrograms with the method of Griffin and Lim (1984)."""

import numpy as np
import scipy.signal


def _periodic_hann(n):
    """Hann window of n samples that overlap-adds to a constant (drops the last sample of an n + 1 window)."""
    return scipy.signal.windows.hann(int(n) + 1)[:-1]


def stft(x, fftsize=1024, overlap=4):
    """Short-time Fourier transform of a signal (frames, fftsize / 2 + 1)."""
    hop = int(fftsize / overlap)
    w = _periodic_hann(fftsize)
    return np.array([np.fft.rfft(w * x[i : i + int(fftsize)]) for i in range(0, len(x) - int(fftsize), hop)])


def istft(X, overlap=4):
    """Inverse short-time Fourier transform by windowed overlap-add (not normalised by the window power)."""
    fftsize = (X.shape[1] - 1) * 2
    hop = int(fftsize / overlap)
    w = _periodic_hann(fftsize)
    x = np.zeros(X.shape[0] * hop)
    for n, i in enumerate(range(0, len(x) - fftsize, hop)):
        x[i : i + fftsize] += np.real(np.fft.irfft(X[n])) * w
    return x


def reconstructWavFromSpectrogram(spec, lenWaveFile, fftsize=1024, overlap=4, numIterations=8):
    """
    Estimate a waveform whose magnitude spectrogram is close to `spec`.

    The phase is initialised with random noise (numpy's global generator) and refined iteratively.

    References
    ----------
    Griffin and Lim, "Signal estimation from modified short-time Fourier transform", IEEE Transactions on Acoustics,
    Speech, and Signal Processing, 1984; algorithm as described in Bayram, "An analytic wavelet transform with a
    flexible time-frequency covering", IEEE Transactions on Signal Processing 61(5), 1131-1142, 2013.
    """
    reconstructedWav = np.random.rand(lenWaveFile * 2)
    for _ in range(numIterations):
        x = stft(reconstructedWav, fftsize=fftsize, overlap=overlap)
        z = spec * np.exp(1j * np.angle(x[: spec.shape[0], :]))
        re = istft(z, overlap=overlap)
        reconstructedWav[: len(re)] = re
    return reconstructedWav[: len(re)]
