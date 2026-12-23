"""
Causal state-space rhythms (SSR) features for speech decoding from intracranial EEG.

Modules
-------
config                  folders and participants
phaseEM                 causal state-space oscillator model (Kalman filter, optional EM fit)
ssr_filter              the same model as a steady-state linear filter: frequency response, delay, fast filtering
extract_features        SSR, bandpass and matched-bandpass features; target log-mel spectrograms
reconstruction_minimal  spectrogram reconstruction with (nested) cross-validated partial least squares
experiments             definitions of all feature sets, the main analysis plan and cached feature extraction
notebookfunctions       SOMATA initialisation, high-gamma templates and helpers used by the notebooks
MelFilterBank           mel filter bank
reconstructWave         waveform synthesis with the Griffin-Lim algorithm
figstyle                shared style of the figures (font sizes, palette, panel letters, saving)
"""

__version__ = '1.0.0'
