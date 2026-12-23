"""Triangular mel filter bank to convert between linear-frequency and (log-)mel spectrograms."""

import math

import numpy as np


class MelFilterBank:
    """
    Triangular filters that are equally spaced on the mel scale.

    Parameters
    ----------
    specSize : int
        Number of frequency bins of the linear spectrogram.
    numCoefficients : int
        Number of mel filters.
    sampleRate : float
        Sampling rate of the audio in Hz.
    """

    def __init__(self, specSize, numCoefficients, sampleRate):
        numBands = int(numCoefficients)

        # Filter edges, equally spaced in mel, converted to spectrogram bins
        maxMel = self.freqToMel(sampleRate / 2.0)
        melStep = maxMel / (numBands + 1)
        melFilterEdges = np.arange(0, numBands + 2) * melStep
        centerIndices = [
            self.freqToBin(math.floor(self.melToFreq(edge)), sampleRate, specSize) for edge in melFilterEdges
        ]

        filterMatrix = np.zeros((numBands, specSize))
        for i in range(numBands):
            start, center, end = centerIndices[i : i + 3]
            filterMatrix[i][start:center] = (np.arange(start, center) - start) / float(center - start)
            filterMatrix[i][center:end] = (end - np.arange(center, end)) / float(end - center)

        # Filter matrix and its best-effort inverse, each normalised to unit column sums
        self.melMatrix = filterMatrix.transpose()
        self.melMatrix = self.makeNormal(self.melMatrix / self.normSum(self.melMatrix))
        self.melInvMatrix = self.melMatrix.transpose()
        self.melInvMatrix = self.makeNormal(self.melInvMatrix / self.normSum(self.melInvMatrix))

    @staticmethod
    def normSum(x):
        """Column sums, with 1 in place of 0 so that they can be used as divisors."""
        retSum = np.sum(x, axis=0)
        retSum[retSum == 0] = 1.0
        return retSum

    @staticmethod
    def fuzz(x):
        """Small offset that keeps the logarithm finite."""
        return x + 0.0000001

    @staticmethod
    def makeNormal(x):
        """Replace NaN and infinite values by 0 (in place)."""
        x[np.isnan(x)] = 0
        x[np.isinf(x)] = 0
        return x

    @staticmethod
    def freqToBin(freq, sampleRate, specSize):
        """Spectrogram bin of a frequency in Hz."""
        return int(math.floor((freq / (sampleRate / 2.0)) * specSize))

    @staticmethod
    def freqToMel(freq):
        """Hz to mel."""
        return 2595.0 * math.log10(1.0 + freq / 700.0)

    @staticmethod
    def melToFreq(mel):
        """Mel to Hz."""
        return 700.0 * (math.pow(10.0, mel / 2595.0) - 1.0)

    def toMels(self, spectrogram):
        """Linear spectrogram (windows, specSize) to mel spectrogram (windows, numCoefficients)."""
        return np.dot(spectrogram, self.melMatrix)

    def fromMels(self, melSpectrogram):
        """Approximate linear spectrogram of a mel spectrogram."""
        return np.dot(melSpectrogram, self.melInvMatrix)

    def toLogMels(self, spectrogram):
        """Linear spectrogram to log-mel spectrogram."""
        return self.makeNormal(np.log(self.fuzz(self.toMels(spectrogram))))

    def fromLogMels(self, melSpectrogram):
        """Approximate linear spectrogram of a log-mel spectrogram."""
        return self.makeNormal(self.fromMels(np.exp(melSpectrogram)))
