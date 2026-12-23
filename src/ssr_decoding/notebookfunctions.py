"""
SOMATA initialisation of the SSR oscillators, high-gamma templates and helpers used by the notebooks.

* `get_eeg`, `run_somata_single_channel`, `run_somata`: fit the oscillators of every channel with SOMATA
  (needs the optional dependency `somata`; `scripts/run_somata.py` is the resumable version);
* `load_somata_results`, `get_initParams`: turn the SOMATA results into the parameters of the SSR model;
* `build_density_template`, `get_template_parameters`: high-gamma template of a participant for channels in which
  SOMATA found no high-gamma oscillator;
* `run_pipeline`: the feature sets and decoders of the draft, end to end;
* `viz_compare_results`, `highest_hg_mel_correlations`, `get_channel_region`: helpers of the notebooks.
"""

import gc
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.signal
from joblib import Parallel, delayed
from scipy.signal import find_peaks
from sklearn.neighbors import KernelDensity
from tqdm.auto import tqdm

from . import config
from .extract_features import (
    HG_RANGE,
    LEGACY_NOTCH,
    SOMATA_LINE_NOISE_HZ,
    extract_spectrogram,
    extractHG,
    is_high_gamma,
    load_participant,
    modelOrder,
    notch_line_noise,
    run_extract_features,
    sr,
    stepSize,
)
from .reconstruction_minimal import reconstruct

#: Harmonics of the 50 Hz line noise (Hz) near which SOMATA oscillators are discarded.
LINE_NOISE_HARMONICS = np.arange(50, 500, 50)


# ---------------------------------------------------------------------------------------
# Complete pipeline of the draft
# ---------------------------------------------------------------------------------------


def run_pipeline():
    """
    Run the complete neural speech decoding pipeline of the draft for all participants.

    1. Run SOMATA to find oscillatory components in the data.
    2. Extract the target spectrograms and five feature sets: SSR amplitude, + phase, + PAC, bandpass high gamma, and
       bandpass high gamma + low-pass.
    3. Reconstruct the spectrograms with 10-fold cross-validation (context +-200 ms).

    Features are saved unstacked; reconstruct() drops the first 10 s and then stacks them. File names and numbers of
    PLS components are those of the draft. The main analysis of the paper (causal context, matched bandpass, nested
    selection of the PLS components, statistics) is run with scripts/run_comparisons.py, see docs/REPRODUCING.md.
    """
    run_somata()
    for pt in config.PARTICIPANTS:
        extract_spectrogram(pt)
        params = get_initParams(pt)
        run_extract_features(pt, params, include_phase=True, include_pac=True, saveAs='_PCA_SSPEfeat')
        run_extract_features(pt, params, include_phase=True, include_pac=False, saveAs='_PHASE_SSPEfeat')
        run_extract_features(pt, params, include_phase=False, include_pac=False, saveAs='_onlyAMP_SSPEfeat')
        run_extract_features(pt, SSPE=False, saveAs='_final_bandpass_hg')
        run_extract_features(pt, SSPE=False, low_pass=True, saveAs='_final_bandpass_hg_lp')
    for name, n_comp in (
        ('final_bandpass_hg', 6),
        ('final_bandpass_hg_lp', 9),
        ('onlyAMP_SSPEfeat', 8),
        ('PHASE_SSPEfeat', 8),
        ('PCA_SSPEfeat', 8),
    ):
        reconstruct(n_comp=n_comp, feat_suffix=f'_{name}.npy', unstacked=True, saveAs=f'res_{name}')


# ---------------------------------------------------------------------------------------
# SOMATA
# ---------------------------------------------------------------------------------------


def get_eeg(participant, t_start=0, t_segment=10):
    """
    Preprocessed segment of a participant's recording, as used to fit the oscillators.

    Parameters
    ----------
    participant : str
        Participant identifier (e.g., 'sub-01').
    t_start : float, optional
        Start time in seconds. Default is 0.
    t_segment : float, optional
        Length of the segment in seconds. Default is 10.

    Returns
    -------
    eeg : array (samples, channels)
        sEEG after linear detrending and removal of line noise (extract_features.SOMATA_LINE_NOISE_HZ).
    """
    eeg = load_participant(participant)[0]
    start_sample = int(t_start * sr)
    eeg = eeg[start_sample : start_sample + int(t_segment * sr), :]
    return notch_line_noise(scipy.signal.detrend(eeg, axis=0), SOMATA_LINE_NOISE_HZ)


def run_somata_single_channel(ch, eeg_data, eeg_sr):
    """
    Fit the oscillators of one channel with the iterative oscillator model of SOMATA (at most seven iterations) and
    select a model with select_somata_model.

    Returns
    -------
    dict with channel, knee_n_osc (number of oscillators), logL, freqs, damping, sigma2 and obs_noise_R
    """
    from somata.oscillator_search import IterativeOscillatorModel

    search = IterativeOscillatorModel(eeg_data, eeg_sr, noise_start=None, osc_range=7)
    search.iterate(freq_res=1, plot_fit=False, verbose=False)
    selected, model = select_somata_model(search)
    result = {
        'channel': ch,
        'knee_n_osc': selected + 1,
        'logL': search.ll[selected],
        'freqs': model.freq,
        'damping': model.a,
        'sigma2': model.sigma2,
        'obs_noise_R': model.R,
    }
    del search, model
    gc.collect()
    return result


def select_somata_model(search):
    """
    Model selection on a fitted SOMATA IterativeOscillatorModel, which adds one oscillator per iteration.

    The model at the knee of the log-likelihood is chosen, with three exceptions: at least three oscillators are kept;
    if the chosen model has no high-gamma (70-170 Hz) oscillator, the first model whose newest oscillator is in the
    high-gamma range is used; and the next model is used if it adds another high-gamma oscillator that is more than
    5 Hz away from all others.

    Returns
    -------
    index into search.fitted_osc, selected model
    """
    from somata.oscillator_search.helper_functions import get_knee

    knee_idx = get_knee(search.ll)
    model = search.get_knee_osc()

    if knee_idx < 2:
        knee_idx = 2
        model = search.fitted_osc[2]

    if not np.any(is_high_gamma(model.freq)):
        for i, candidate in enumerate(search.fitted_osc[1:], start=1):
            if is_high_gamma(candidate.freq[-1]):
                model = candidate
                knee_idx = i
                break

    if knee_idx + 1 < len(search.fitted_osc):
        next_model = search.fitted_osc[knee_idx + 1]
        newest = next_model.freq[-1]
        if is_high_gamma(newest) and np.all(np.abs(model.freq - newest) > 5):
            knee_idx += 1
            model = next_model
    return knee_idx, model


def run_somata(n_jobs=4):
    """Run SOMATA for all channels of all participants and save {participant}_somata_results.npy."""
    config.somata_dir().mkdir(parents=True, exist_ok=True)
    for participant in config.PARTICIPANTS:
        eeg = get_eeg(participant)
        print(participant, eeg.shape[1])
        results = Parallel(n_jobs=n_jobs)(
            delayed(run_somata_single_channel)(ch, eeg[:, ch], sr)
            for ch in tqdm(range(eeg.shape[1]), desc='Running SOMATA')
        )
        np.save(config.somata_dir() / f'{participant}_somata_results.npy', dict(enumerate(results)))


def load_somata_results(participant):
    """
    Load the SOMATA results of a participant: {channel: {'freqs', 'damping', 'sigma2', 'obs_noise_R', ...}}.
    Reads {participant}_somata_results.npy if present, otherwise the (committable) .json written by run_somata.py.
    """
    npy = config.somata_dir() / f'{participant}_somata_results.npy'
    if npy.exists():
        return np.load(npy, allow_pickle=True).item()
    with open(npy.with_suffix('.json')) as f:
        raw = json.load(f)['channels']
    return {
        int(ch): {k: (np.asarray(v) if isinstance(v, list) else v) for k, v in result.items()}
        for ch, result in raw.items()
    }


def drop_line_noise_oscillators(somata_results, tol_hz=2.0, harmonics=LINE_NOISE_HARMONICS):
    """
    Remove oscillators whose centre frequency lies within +-tol_hz of a line-noise harmonic.
    Even after notching, SOMATA occasionally places an oscillator on residual line noise (e.g. 3 of 628 oscillators
    near 100 Hz in sub-10). Returns the cleaned results and the number of oscillators removed. A channel left without a
    high-gamma oscillator receives the participant template in get_initParams, as before.
    """
    out, n_dropped = {}, 0
    for ch, r in somata_results.items():
        f = np.atleast_1d(np.asarray(r['freqs'], dtype=float))
        keep = np.min(np.abs(f[:, None] - harmonics[None, :]), axis=1) > tol_hz
        n_dropped += int((~keep).sum())
        out[ch] = dict(r)
        for k in ('freqs', 'damping', 'sigma2'):
            out[ch][k] = np.atleast_1d(np.asarray(r[k]))[keep]
    return out, n_dropped


def get_initParams(participant, drop_line_noise=None):
    """
    Parameters of the SSR model for all channels of a participant.

    Loads the SOMATA results and, for channels without a high-gamma oscillator, appends the high-gamma template of the
    participant (build_density_template, get_template_parameters).

    Parameters
    ----------
    participant : str
        Participant identifier (e.g., 'sub-01').
    drop_line_noise : bool, optional
        Remove oscillators within 2 Hz of a line-noise harmonic first. Default: True, except with
        SSR_LEGACY_NOTCH=1, which reproduces the published pipeline.

    Returns
    -------
    initParams_list : list of dict
        One dict per channel: freqs, Fs, ampVec, sigmaFreqs, sigmaObs and windowSize (see phaseEM).
    """
    somata_results = load_somata_results(participant)
    if drop_line_noise is None:
        drop_line_noise = not LEGACY_NOTCH
    if drop_line_noise:
        somata_results, n_dropped = drop_line_noise_oscillators(somata_results)
        if n_dropped:
            print(f'{participant}: dropped {n_dropped} oscillators within 2 Hz of a line-noise harmonic')
    template_freqs = build_density_template(somata_results)
    template_a, template_s = get_template_parameters(somata_results, template_freqs)

    initParams_list = []
    n_template = 0
    for result in somata_results.values():
        freqs, damping, sigma2 = (np.asarray(result[key], float) for key in ('freqs', 'damping', 'sigma2'))
        if not np.any(is_high_gamma(freqs)):
            n_template += 1
            freqs = np.append(freqs, template_freqs)
            damping = np.append(damping, template_a)
            sigma2 = np.append(sigma2, template_s)
        initParams_list.append(
            {
                'freqs': freqs,
                'Fs': sr,
                'ampVec': damping,
                'sigmaFreqs': sigma2,
                'sigmaObs': 1,
                'windowSize': 2000,
            }
        )
    print(f'{participant}: high-gamma template used in {n_template} channels')
    return initParams_list


# ---------------------------------------------------------------------------------------
# High-gamma template
# ---------------------------------------------------------------------------------------


def build_density_template(results_dict, nr_hg_osc=2, verbose=False):
    """
    High-gamma template of a participant: the highest peaks of the density of all high-gamma frequencies.

    Parameters
    ----------
    results_dict : dict
        SOMATA results per channel.
    nr_hg_osc : int, optional
        Number of strongest peaks to select as template. Default is 2.
    verbose : bool, optional
        If True, plot the density and the selected template. Default is False.

    Returns
    -------
    template : list
        Sorted template frequencies in Hz.
    """
    all_freqs = [f for r in results_dict.values() for f in r['freqs'] if is_high_gamma(f)]

    # Kernel density of the frequencies; with a bandwidth of 2 Hz, frequencies within a few Hz form one cluster
    kde = KernelDensity(kernel='gaussian', bandwidth=2).fit(np.reshape(all_freqs, (-1, 1)))
    s = np.linspace(*HG_RANGE, 1000).reshape(-1, 1)
    dens = np.exp(kde.score_samples(s))

    peaks, _ = find_peaks(dens, distance=5)
    peaks_sorted = sorted(s[peaks].flatten(), key=lambda f: dens[np.argmin(np.abs(s - f))], reverse=True)
    template = sorted(set(peaks_sorted[:nr_hg_osc]))
    if verbose:
        plot_density_template(results_dict, template, s, dens, all_freqs)
    return template


def get_template_parameters(results_dict, template_freqs, window=7):
    """
    Damping and state-noise variance of the template oscillators.

    For each template frequency, averages the parameters of all oscillators of the participant within `window` Hz.

    Parameters
    ----------
    results_dict : dict
        SOMATA results per channel.
    template_freqs : list
        Template frequencies (Hz).
    window : float, optional
        Largest distance (Hz) of an oscillator from the template frequency. Default is 7.

    Returns
    -------
    final_a, final_s : lists
        Mean damping factor and mean state-noise variance for each template frequency.
    """
    final_a, final_s = [], []
    for target_f in template_freqs:
        matching_as, matching_ss = [], []
        for data in results_dict.values():
            matches = np.abs(np.asarray(data['freqs']) - target_f) <= window
            matching_as.extend(np.asarray(data['damping'])[matches])
            matching_ss.extend(np.asarray(data['sigma2'])[matches])
        if not matching_as:
            raise ValueError(f'no oscillator within {window} Hz of the template frequency {target_f:.1f} Hz')
        final_a.append(np.mean(matching_as))
        final_s.append(np.mean(matching_ss))
    return final_a, final_s


def plot_density_template(results_dict, template_freqs, s, dens, all_freqs):
    """
    Plot the kernel density of the SOMATA high-gamma frequencies and the selected template.

    Parameters
    ----------
    results_dict : dict
        SOMATA results per channel (not used; kept for compatibility with the notebooks).
    template_freqs : list
        Selected template frequencies.
    s : array (grid, 1)
        Frequency grid of the density.
    dens : array (grid,)
        Density at every grid point.
    all_freqs : list
        All high-gamma frequencies found by SOMATA.
    """
    plt.figure(figsize=(12, 5))
    plt.plot(s, dens, color='black', lw=2, label='Kernel density (KDE)')
    plt.fill_between(s.flatten(), dens, alpha=0.2, color='gray')
    plt.vlines(all_freqs, ymin=0, ymax=dens.max() * 0.05, color='C0', alpha=0.3, label='SOMATA frequencies')
    for f in template_freqs:
        height = dens[np.argmin(np.abs(s - f))]
        plt.plot(f, height, 'ro', markersize=8)
        plt.annotate(
            f'{f:.0f} Hz',
            (f, height),
            textcoords='offset points',
            xytext=(0, 10),
            ha='center',
            fontweight='bold',
            fontsize=13,
            color='C3',
        )
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Density')
    plt.xlim(*HG_RANGE)
    plt.grid(alpha=0.3)
    plt.legend(fontsize=16)
    plt.show()


# ---------------------------------------------------------------------------------------
# Helpers of the notebooks
# ---------------------------------------------------------------------------------------


def viz_compare_results(prefix_a, prefix_b, name_a=None, name_b=None, title=None):
    """
    Bar plot comparing the reconstruction correlations of two feature sets for every participant.

    Bars show the mean over folds and mel bins, error bars the standard deviation and dots the folds. The figure is
    saved as comparison_results.png in the results folder.

    Parameters
    ----------
    prefix_a, prefix_b : str
        Prefixes of the {prefix}linearResults.npy files in the results folder.
    name_a, name_b : str, optional
        Names shown in the legend. Default: the prefixes.
    title : str, optional
        Plot title.
    """
    result_path = config.results_dir()
    width = 0.35
    fig, ax = plt.subplots(figsize=(12, 6))
    for prefix, name, offset, color in ((prefix_a, name_a, -width / 2, 'C0'), (prefix_b, name_b, width / 2, 'C1')):
        res = np.load(result_path / f'{prefix}linearResults.npy')  # (participants, folds, mel bins)
        x = np.arange(len(res))
        ax.bar(
            x + offset,
            res.mean(axis=(1, 2)),
            width,
            yerr=res.std(axis=(1, 2)),
            label=name or prefix,
            alpha=0.5,
            color=color,
        )
        folds = res.mean(axis=2)
        ax.scatter(np.repeat(x + offset, folds.shape[1]), folds.ravel(), color=color)

    ax.set_ylabel('Correlation', fontsize=18)
    ax.set_title(title or f'Performance comparison between {prefix_a} and {prefix_b} features', fontsize=18)
    ax.set_xticks(x)
    ax.set_xticklabels([f'sub-{i + 1:02d}' for i in x], rotation=45, ha='right', fontsize=14)
    ax.set_ylim(0, 1)
    ax.spines[['right', 'top']].set_visible(False)
    ax.tick_params(axis='both', which='major', labelsize=14, width=2)
    ax.legend(fontsize=14)
    fig.tight_layout()
    fig.savefig(result_path / 'comparison_results.png', dpi=600)
    plt.show()


def highest_hg_mel_correlations(pt):
    """
    Channels whose high-gamma envelope correlates best with the speech energy.

    Parameters
    ----------
    pt : str
        Participant identifier (e.g., 'sub-01'); its spectrogram must have been extracted.

    Returns
    -------
    top_channels : array (5,)
        Indices of the 5 channels with the highest absolute correlation.
    correlations : array (channels,)
        Correlation of every channel's high-gamma feature with the mean log-mel energy.
    """
    # the saved spectrogram is aligned to stacked features, i.e. trimmed by modelOrder * stepSize windows
    hg = extractHG(load_participant(pt)[0])[modelOrder * stepSize :]
    energy = np.load(config.features_dir() / f'{pt}_spec.npy').mean(axis=1)
    n = min(len(hg), len(energy))
    correlations = np.array([np.corrcoef(hg[:n, ch], energy[:n])[0, 1] for ch in range(hg.shape[1])])
    top_channels = np.argsort(np.abs(correlations))[-5:][::-1]
    return top_channels, correlations


def get_channel_region(participant_id, ch_idx):
    """Anatomical region of one channel, from the channel table of the dataset."""
    channels = pd.read_csv(config.recording_file(participant_id, 'channels.tsv'), delimiter='\t')
    return channels.iloc[ch_idx]['description']
