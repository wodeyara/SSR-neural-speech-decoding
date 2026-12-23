"""
Reconstruction of the log-mel spectrogram from neural features.

A linear decoder (partial least squares by default) is trained and tested with 10 contiguous cross-validation folds.
Reconstruction quality is the Pearson correlation between recorded and predicted spectrogram per fold and mel bin; the
chance level comes from correlating the spectrogram with a copy that is split at a random point and swapped.
Based on the decoding code of Verwoert et al. (2022), https://doi.org/10.1038/s41597-022-01542-9.
"""

import numpy as np
import scipy.io.wavfile as wavfile
from scipy.stats import pearsonr
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.model_selection import KFold

from . import config
from . import reconstructWave as rW
from .extract_features import frameshift, stackFeatures, winL
from .MelFilterBank import MelFilterBank

#: Outer cross-validation folds, surrogates for the chance level and mel bins of the target spectrogram.
N_FOLDS = 10
N_RANDOM = 1000
N_MEL_BINS = 23
#: Start of the recording that is not used for decoding: the SSR parameters were fitted on it (s).
SECONDS_TO_DROP = 10.0
#: Sampling rate of the synthesised audio (Hz).
AUDIO_SR = 16000


def createAudio(spectrogram, audiosr=AUDIO_SR, winLength=winL, frameshift=frameshift):
    """
    Synthesise a waveform from a log-mel spectrogram with the Griffin-Lim method.

    Parameters
    ----------
    spectrogram : array (windows, mel bins)
        Log-mel spectrogram.
    audiosr : int
        Sampling rate of the audio (Hz).
    winLength, frameshift : float
        Window length and shift of the spectrogram (s).

    Returns
    -------
    scaled : array of int16
        Audio waveform, scaled to the full 16-bit range.
    """
    mfb = MelFilterBank(int((audiosr * winLength) / 2 + 1), spectrogram.shape[1], audiosr)
    for_reconstruction = mfb.fromLogMels(spectrogram)
    hop = int(spectrogram.shape[0] / 10)  # synthesised in ten segments
    segments = []
    for w in range(0, spectrogram.shape[0], hop):
        spec = for_reconstruction[w : w + hop, :]
        segments.append(
            rW.reconstructWavFromSpectrogram(
                spec, spec.size, fftsize=int(audiosr * winLength), overlap=int(winLength / frameshift)
            )
        )
    rec_audio = np.concatenate(segments)
    return np.int16(rec_audio / np.max(np.abs(rec_audio)) * 32767)


def _pls_predict_k(pls, X, k):
    """
    Predict with only the first k components of a fitted PLSRegression.
    NIPALS extracts components sequentially (with deflation), so the first k components of a
    model fitted with n_components >= k are identical to those of a k-component model.
    """
    Xs = (X - pls._x_mean) / pls._x_std
    coef = (pls.x_rotations_[:, :k] @ pls.y_loadings_[:, :k].T) * pls._y_std
    return Xs @ coef + pls._y_mean


def _column_corr(A, B):
    """Pearson correlation of the corresponding columns of A and B."""
    A = A - A.mean(axis=0)
    B = B - B.mean(axis=0)
    return np.sum(A * B, axis=0) / np.sqrt(np.sum(A**2, axis=0) * np.sum(B**2, axis=0))


def _pls(n_components):
    """PLS model; copy=False centres and scales the (temporary) training matrix in place instead of copying it."""
    return PLSRegression(n_components=n_components, max_iter=1000, copy=False)


def select_n_comp_pls(X, Y, grid, inner_folds=5):
    """
    Nested selection of the number of PLS components using contiguous (non-shuffled) inner
    folds of the TRAINING data only. Returns the best n_components and the inner-CV score curve.
    """
    grid = sorted(int(g) for g in grid)
    scores = np.zeros((inner_folds, len(grid)))
    for i, (tr, te) in enumerate(KFold(inner_folds, shuffle=False).split(X)):
        pls = _pls(max(grid)).fit(X[tr], Y[tr])
        for j, k in enumerate(grid):
            scores[i, j] = np.nanmean(_column_corr(Y[te], _pls_predict_k(pls, X[te], k)))
    curve = scores.mean(axis=0)
    return grid[int(np.argmax(curve))], curve


def _load_features_and_target(pt, feat_suffix, unstacked, causal_stack):
    """Features and spectrogram of one participant without the initialisation segment, cropped to equal length."""
    frames_to_drop = int(SECONDS_TO_DROP / frameshift)
    data = np.load(config.features_dir() / f'{pt}{feat_suffix}')[frames_to_drop:, :]
    if unstacked:
        data = stackFeatures(data, causal=causal_stack)
    if not np.all(np.isfinite(data)):
        print(f'Warning: {pt} has {np.sum(~np.isfinite(data))} NaN or infinite feature values; replaced by 0')
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

    spectrogram = np.load(config.features_dir() / f'{pt}_spec.npy')[frames_to_drop:, :]
    # lengths may differ by a few frames due to rounding in the number of windows
    if spectrogram.shape[0] != data.shape[0]:
        n = min(spectrogram.shape[0], data.shape[0])
        print(f'{pt}: cropping features {data.shape[0]} and spectrogram {spectrogram.shape[0]} to {n} frames')
        spectrogram, data = spectrogram[:n, :], data[:n, :]
    return data, spectrogram


def _zscore_split(data, train, test):
    """Training and test features, z-scored with the mean and SD of the training data."""
    mu = np.mean(data[train, :], axis=0)
    std = np.std(data[train, :], axis=0)
    std[std == 0] = 1.0
    # in place, to avoid extra copies of the large stacked feature matrix
    trainData, testData = data[train, :], data[test, :]
    for x in (trainData, testData):
        x -= mu
        x /= std
    return np.nan_to_num(trainData, nan=0.0, copy=False), testData


def _chance_correlations(spectrogram, n_random):
    """
    Correlation (n_random, mel bins) of the spectrogram with itself after swapping the parts before and after a random
    point that is at least 10% of the recording away from both ends (numpy's global random generator).
    """
    n = spectrogram.shape[0]
    chance = np.zeros((n_random, spectrogram.shape[1]))
    for i in range(n_random):
        split = np.random.choice(np.arange(int(n * 0.1), int(n * 0.9)))
        chance[i, :] = _column_corr(np.concatenate((spectrogram[split:, :], spectrogram[:split, :])), spectrogram)
    return chance


def reconstruct(
    pts=None,
    model='PLS',
    n_comp=9,
    feat_suffix='_feat.npy',
    unstacked=False,
    saveAs=None,
    synthesize=False,
    causal_stack=False,
    inner_folds=5,
    fold_n_comp=None,
):
    """
    Reconstruct mel spectrograms from neural features with a cross-validated regression model.

    The first 10 seconds of the recording are dropped because the SSR parameters were fitted on them. Features and
    spectrograms are read from config.features_dir(), results are written to config.results_dir().

    Parameters
    ----------
    pts : list of str or None
        Participant identifiers. If None, uses all 10 participants.
    model : {'PLS', 'LR', 'Lasso'}
        Partial least squares (default), linear or Lasso regression.
    n_comp : int or list of int
        Number of components for PLS regression. Default is 9.
        The draft used 6 (HG bandpass), 9 (HG + LP bandpass) and 8 (all SSR feature sets),
        selected on the outer test folds (not nested).
        If a list/tuple of ints is given, the number of components is selected separately
        in every outer fold by an inner contiguous cross-validation on the training data
        only (nested CV); the chosen values are saved as {saveAs}nComp.npy.
    feat_suffix : str
        Features are read from {pt}{feat_suffix}.
    unstacked : bool
        If True, the saved features are unstacked and temporal context is stacked here,
        after dropping the initialisation segment.
    saveAs : str or None
        Prefix of the result files. If None, results are returned without saving.
    synthesize : bool
        If True, synthesise audio from the recorded and the reconstructed spectrograms.
    causal_stack : bool
        Only with unstacked=True. If True, stack only past context frames (0 to -400 ms)
        instead of +-200 ms, so the decoder does not use future neural data.
    inner_folds : int
        Number of inner folds for nested selection of n_comp (if n_comp is a list).
    fold_n_comp : array (n_participants, n_folds) of int, optional
        Number of PLS components to use in every outer fold, e.g. the {saveAs}nComp.npy of an earlier nested run.
        Reproduces that run's predictions without repeating the inner selection (n_comp is then ignored).

    Returns
    -------
    allRes : array (n_participants, n_folds, n_mel_bins)
        Correlation coefficients for each participant, fold, and mel bin.
    coef : array
        Coefficients of the last fitted model (last fold of the last participant).
    """
    pts = config.PARTICIPANTS if pts is None else pts
    nested = isinstance(n_comp, (list, tuple, np.ndarray))
    if model == 'PLS':
        est = None if nested or fold_n_comp is not None else _pls(n_comp)
    elif model == 'LR':
        est = LinearRegression(n_jobs=1)
    elif model == 'Lasso':
        est = Lasso()
    else:
        raise ValueError(f"unknown model {model!r}; choose 'PLS', 'LR' or 'Lasso'")

    result_path = config.results_dir()
    result_path.mkdir(parents=True, exist_ok=True)
    allRes = np.zeros((len(pts), N_FOLDS, N_MEL_BINS))
    randomControl = np.zeros((len(pts), N_RANDOM, N_MEL_BINS))
    chosen_n_comp = np.zeros((len(pts), N_FOLDS), dtype=int)

    for pNr, pt in enumerate(pts):
        data, spectrogram = _load_features_and_target(pt, feat_suffix, unstacked, causal_stack)
        rec_spec = np.zeros(spectrogram.shape)
        for k, (train, test) in enumerate(KFold(N_FOLDS, shuffle=False).split(data)):
            trainData, testData = _zscore_split(data, train, test)
            if model == 'PLS' and fold_n_comp is not None:
                chosen_n_comp[pNr, k] = int(fold_n_comp[pNr][k])
                est = _pls(chosen_n_comp[pNr, k])
            elif model == 'PLS' and nested:
                chosen_n_comp[pNr, k], _ = select_n_comp_pls(trainData, spectrogram[train, :], n_comp, inner_folds)
                est = _pls(chosen_n_comp[pNr, k])
            est.fit(trainData, spectrogram[train, :])
            del trainData
            rec_spec[test, :] = est.predict(testData)

            n_broken = np.sum(np.isnan(rec_spec))
            if n_broken:
                print(f'{pt} has {n_broken} broken samples in reconstruction')
            for specBin in range(spectrogram.shape[1]):
                allRes[pNr, k, specBin] = pearsonr(spectrogram[test, specBin], rec_spec[test, specBin])[0]
        print(f'{pt} has mean correlation of {np.mean(allRes[pNr]):f}')

        randomControl[pNr] = _chance_correlations(spectrogram, N_RANDOM)

        if saveAs:
            np.save(result_path / f'{pt}_{saveAs}_predicted_spec.npy', rec_spec)
        if synthesize:
            if np.max(rec_spec) > 100:
                print(f'Warning: predicted spectrogram values of {pt} are too high (max {np.max(rec_spec)}); clipped')
                rec_spec = np.clip(rec_spec, -100, 50)
            wavfile.write(result_path / f'{pt}_predicted.wav', AUDIO_SR, createAudio(rec_spec))
            # for comparison: the recorded spectrogram, synthesised in the same way
            wavfile.write(result_path / f'{pt}_orig_synthesized.wav', AUDIO_SR, createAudio(spectrogram))

    if saveAs:
        np.save(result_path / f'{saveAs}linearResults.npy', allRes)
        np.save(result_path / f'{saveAs}randomResults.npy', randomControl)
        np.save(result_path / f'{saveAs}est_coef.npy', est.coef_)
        if nested:
            np.save(result_path / f'{saveAs}nComp.npy', chosen_n_comp)
    return allRes, est.coef_
