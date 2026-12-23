"""
Matched SSR-versus-bandpass comparison ladder.

Every SSR feature set gets a bandpass counterpart that differs in ONE respect only, so that
differences in decoding can be attributed to a single factor:

  factor                       SSR                       bandpass counterpart(s)
  ---------------------------  ------------------------  --------------------------------------
  amplitude only               SSR_amp                   HG, HG_LPamp, BPm_amp(_dc)
  + low-frequency phase        SSR_phase                 HG_LP, BPm_phase(_dc)
  + PAC                        SSR_pac                   HG_LP_PAC, BPm_pac(_dc)
  + phase-resolved PAC         SSR_pacc                  HG_LP_PACc
  filter delay (199 ms FIR)    -                         *_dc: same FIR, delay-compensated
  LF voltage (LMP) control     -                         HG_LP_LMP
  decoder look-ahead           any set, --causal-stack   any set, --causal-stack

HG / HG_LP*  : fixed bands (70-170 Hz envelope, <20 Hz low-pass), as in the paper.
BPm_*        : FIR bandpass + Hilbert at the SAME per-channel oscillator frequencies AND -3 dB
               bandwidths as the SSR filters (extract_features.extractBandpassMatched).
               This isolates the estimator (Kalman filter vs windowed bandpass) from the
               subject-specific choice of frequencies.

This module defines the feature sets, the main analysis plan and the cached feature extraction; run them with
`scripts/run_comparisons.py`.
"""

from pathlib import Path
from typing import NamedTuple

import numpy as np

from . import config
from . import extract_features as ef
from . import notebookfunctions as nf


class FeatureSet(NamedTuple):
    """
    One feature set.

    suffix : features are saved as {participant}{suffix}.npy
    kind : 'hg' (extractHG), 'ssr' (extractSSPE) or 'bpm' (extractBandpassMatched)
    kwargs : arguments of the extraction function
    n_comp_draft : number of PLS components used in the draft (None for feature sets added later)
    """

    suffix: str
    kind: str
    kwargs: dict
    n_comp_draft: int | None = None


FEATURE_SETS = {
    # --- published models (file names as used for the paper) ---
    'HG': FeatureSet('_final_bandpass_hg', 'hg', dict(low_pass=False), 6),
    'HG_LP': FeatureSet('_final_bandpass_hg_lp', 'hg', dict(low_pass=True), 9),
    'SSR_amp': FeatureSet('_onlyAMP_SSPEfeat', 'ssr', dict(include_phase=False, include_pac=False), 8),
    'SSR_phase': FeatureSet('_PHASE_SSPEfeat', 'ssr', dict(include_phase=True, include_pac=False), 8),
    'SSR_pac': FeatureSet('_PCA_SSPEfeat', 'ssr', dict(include_phase=True, include_pac=True), 8),
    # --- symmetric fixed-band bandpass ladder ---
    'HG_LPamp': FeatureSet('_bp_hg_lpamp', 'hg', dict(low_pass=True, lp_phase=False)),
    'HG_LP_PAC': FeatureSet('_bp_hg_lp_pac', 'hg', dict(low_pass=True, include_pac=True)),
    'HG_LP_PACc': FeatureSet('_bp_hg_lp_pacc', 'hg', dict(low_pass=True, include_pac=True, pac_mode='complex')),
    'HG_LP_LMP': FeatureSet('_bp_hg_lp_lmp', 'hg', dict(low_pass=True, include_lmp=True)),
    'SSR_pacc': FeatureSet('_ssr_pacc', 'ssr', dict(include_phase=True, include_pac=True, pac_mode='complex')),
    # --- bandpass definitions from the literature (see extract_features.extractHG, `timing`) ---
    # Verwoert et al. 2022: zero-phase IIR + Hilbert on the whole recording (offline reference)
    'HG_vw': FeatureSet('_bp_hg_vw', 'hg', dict(low_pass=False, timing='verwoert')),
    'HG_LP_vw': FeatureSet('_bp_hg_lp_vw', 'hg', dict(low_pass=True, timing='verwoert')),
    'HG_LP_PAC_vw': FeatureSet('_bp_hg_lp_pac_vw', 'hg', dict(low_pass=True, include_pac=True, timing='verwoert')),
    # causal, buffer-wise: zero-phase IIR + Hilbert on the 400 ms ending at each window, mean of last 50 ms
    'HG_buf': FeatureSet('_bp_hg_buf', 'hg', dict(low_pass=False, timing='buffered')),
    'HG_LP_buf': FeatureSet('_bp_hg_lp_buf', 'hg', dict(low_pass=True, timing='buffered')),
    'HG_LP_PAC_buf': FeatureSet('_bp_hg_lp_pac_buf', 'hg', dict(low_pass=True, include_pac=True, timing='buffered')),
    # Angrick et al. 2021 real-time system: causal IIR with continuous state, log window power
    'HG_iir': FeatureSet('_bp_hg_iir', 'hg', dict(low_pass=False, timing='streaming_iir')),
    # --- same FIR, delay-compensated (removes the 199 ms group delay) ---
    'HG_dc': FeatureSet('_bp_hg_dc', 'hg', dict(low_pass=False, timing='delay_compensated')),
    'HG_LP_dc': FeatureSet('_bp_hg_lp_dc', 'hg', dict(low_pass=True, timing='delay_compensated')),
    'HG_LP_PAC_dc': FeatureSet(
        '_bp_hg_lp_pac_dc', 'hg', dict(low_pass=True, include_pac=True, timing='delay_compensated')
    ),
    # --- bandpass matched to the SSR oscillators (frequency and bandwidth) ---
    'BPm_amp': FeatureSet('_bpm_amp', 'bpm', dict(include_phase=False, include_pac=False)),
    'BPm_phase': FeatureSet('_bpm_phase', 'bpm', dict(include_phase=True, include_pac=False)),
    'BPm_pac': FeatureSet('_bpm_pac', 'bpm', dict(include_phase=True, include_pac=True)),
    'BPm_amp_dc': FeatureSet(
        '_bpm_amp_dc', 'bpm', dict(include_phase=False, include_pac=False, timing='delay_compensated')
    ),
    'BPm_phase_dc': FeatureSet(
        '_bpm_phase_dc', 'bpm', dict(include_phase=True, include_pac=False, timing='delay_compensated')
    ),
    'BPm_pac_dc': FeatureSet(
        '_bpm_pac_dc', 'bpm', dict(include_phase=True, include_pac=True, timing='delay_compensated')
    ),
    # --- main analysis (agreed set-up): IIR estimators, 70-170 Hz HG, <20 Hz LP ---
    'HG_LPamp_buf': FeatureSet('_bp_hg_lpamp_buf', 'hg', dict(low_pass=True, lp_phase=False, timing='buffered')),
    # control: low-pass voltage (LMP) instead of low-pass phase - what do the 'phase' features encode?
    'HG_LPamp_LMP_buf': FeatureSet(
        '_bp_hg_lpamp_lmp_buf', 'hg', dict(low_pass=True, lp_phase=False, include_lmp=True, timing='buffered')
    ),
    'HG_LP_PACc_buf': FeatureSet(
        '_bp_hg_lp_pacc_buf', 'hg', dict(low_pass=True, include_pac=True, pac_mode='complex', timing='buffered')
    ),
    'BPm_amp_buf': FeatureSet('_bpm_amp_buf', 'bpm', dict(include_phase=False, include_pac=False, timing='buffered')),
    'BPm_phase_buf': FeatureSet(
        '_bpm_phase_buf', 'bpm', dict(include_phase=True, include_pac=False, timing='buffered')
    ),
    'BPm_pac_buf': FeatureSet('_bpm_pac_buf', 'bpm', dict(include_phase=True, include_pac=True, timing='buffered')),
    # offline (zero-phase, whole recording) matched bandpass: reference phase for lf_phase_analysis.py
    'BPm_phase_vw': FeatureSet('_bpm_phase_vw', 'bpm', dict(include_phase=True, include_pac=False, timing='verwoert')),
}

# Main analysis plan: (feature set, past-only context?). Causal baseline = buffered bandpass with past-only context;
# offline reference = Verwoert bandpass; SSR in both contexts; PLS components selected by nested CV.
# fmt: off
MAIN_PLAN = [
    # causal (past-only context)
    ('HG_buf', True), ('HG_LPamp_buf', True), ('HG_LP_buf', True), ('HG_LP_PAC_buf', True),
    ('SSR_amp', True), ('SSR_phase', True), ('SSR_pac', True),
    ('BPm_amp_buf', True), ('BPm_phase_buf', True), ('BPm_pac_buf', True),
    # offline reference (Verwoert), past-only and +-200 ms
    ('HG_vw', True), ('HG_LP_vw', True), ('HG_LP_PAC_vw', True),
    ('HG_vw', False), ('HG_LP_vw', False), ('HG_LP_PAC_vw', False),
    # SSR with the original +-200 ms context
    ('SSR_amp', False), ('SSR_phase', False), ('SSR_pac', False),
    # phase-resolved PAC last: the largest feature sets (peak memory ~14 GB for SSR_pacc)
    ('HG_LP_PACc_buf', True), ('SSR_pacc', True),
]
# fmt: on

# Contrasts that make the two frameworks symmetric (a - b)
# fmt: off
MATCHED_CONTRASTS = [
    # published
    ('HG_LP', 'HG'), ('SSR_amp', 'HG'), ('SSR_phase', 'SSR_amp'), ('SSR_phase', 'HG_LP'),
    ('SSR_pac', 'SSR_phase'), ('SSR_pac', 'HG_LP'),
    # symmetric bandpass ladder
    ('HG_LPamp', 'HG'), ('HG_LP', 'HG_LPamp'), ('HG_LP_PAC', 'HG_LP'), ('SSR_pac', 'HG_LP_PAC'),
    ('SSR_amp', 'HG_LPamp'),
    # estimator, frequencies fixed (SSR vs matched bandpass)
    ('SSR_amp', 'BPm_amp'), ('SSR_phase', 'BPm_phase'), ('SSR_pac', 'BPm_pac'),
    ('SSR_amp', 'BPm_amp_dc'), ('SSR_phase', 'BPm_phase_dc'), ('SSR_pac', 'BPm_pac_dc'),
    # filter delay
    ('HG_dc', 'HG'), ('HG_LP_dc', 'HG_LP'),
    # bandpass definitions (run with and without --causal-stack)
    ('HG_vw', 'HG'), ('HG_buf', 'HG_vw'), ('HG_iir', 'HG_vw'), ('HG_LP_buf', 'HG_LP_vw'),
    ('SSR_amp', 'HG_buf'), ('SSR_phase', 'HG_LP_buf'), ('SSR_pac', 'HG_LP_PAC_buf'),
]
# fmt: on


def feature_path(pt, name):
    """File of a feature set of one participant."""
    return config.features_dir() / f'{pt}{FEATURE_SETS[name].suffix}.npy'


def ensure_features(pt, names, ssr_engine='steady_state', n_jobs=4, overwrite=False):
    """Extract and save the target spectrogram and the feature sets `names` of a participant, unless they exist."""
    config.features_dir().mkdir(parents=True, exist_ok=True)
    if overwrite or not (config.features_dir() / f'{pt}_spec.npy').exists():
        ef.extract_spectrogram(pt)
    todo = [name for name in names if overwrite or not feature_path(pt, name).exists()]
    if not todo:
        return
    eeg = ef.load_participant(pt)[0]
    params = None
    for name in todo:
        print(f'[{pt}] extracting {name}')
        feature_set = FEATURE_SETS[name]
        if feature_set.kind != 'hg' and params is None:
            params = nf.get_initParams(pt)
        if feature_set.kind == 'hg':
            feat = ef.extractHG(eeg, **feature_set.kwargs)
        elif feature_set.kind == 'ssr':
            feat = ef.extractSSPE(eeg, params, engine=ssr_engine, n_jobs=n_jobs, **feature_set.kwargs)
        else:
            feat = ef.extractBandpassMatched(eeg, params, n_jobs=n_jobs, **feature_set.kwargs)
        np.save(feature_path(pt, name), feat)


def result_prefix(name, causal_stack, selection='nested'):
    """
    Prefix of the result files of a feature set, cmp_{set}[_causal]_{selection}.

    causal_stack : past-only temporal context instead of +-200 ms
    selection : 'nested' or 'n<number of PLS components>'
    """
    return f'cmp_{name}{"_causal" if causal_stack else ""}_{selection}'


def load_group_result(results, name, causal_stack, kind='linearResults'):
    """Merged group result (scripts/merge_results.py) of a feature set of the main analysis, None if it is missing."""
    path = Path(results) / f'{result_prefix(name, causal_stack)}{kind}.npy'
    return np.load(path) if path.exists() else None


def participant_means(result):
    """Mean over all axes but the first (folds and mel bins, or surrogates): one value per participant."""
    return np.asarray(result, float).reshape(len(result), -1).mean(axis=1)
