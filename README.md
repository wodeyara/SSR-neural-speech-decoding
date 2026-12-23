# State-space rhythms for neural speech decoding

[![Tests](https://github.com/wodeyara/SSR-neural-speech-decoding/actions/workflows/tests.yml/badge.svg)](https://github.com/wodeyara/SSR-neural-speech-decoding/actions/workflows/tests.yml)

Code, results and manuscript of *Subject-Specific State-Space Model Derived Oscillatory Features for Neural Speech
Decoding*.

The project reconstructs speech spectrograms from intracranial EEG (sEEG) and asks whether features from a **state-space
rhythms (SSR)** model can replace the usual fixed bandpass features. SSR describes every channel as a sum of a few damped
oscillators whose frequencies are found per participant with [SOMATA](https://github.com/mh105/somata), and tracks their
amplitude and phase causally, sample by sample, with a Kalman filter. In the code, SSR is also called state-space phase
estimation (SSPE).

![Decoding pipeline and feature extractors](paper/images/pipeline_schematic.png)

**Main result.** With causal features and past-only context, SSR reconstructs speech as accurately as causal bandpass
features (mean correlation over ten participants; no difference is significant):

| Feature level | Bandpass (buffered, causal) | Bandpass matched to the SSR oscillators | SSR (causal) |
|---|---|---|---|
| High gamma only | 0.736 | – | – |
| Amplitude (all bands) | 0.725 | 0.729 | 0.729 |
| + low-frequency phase | 0.755 | 0.753 | 0.753 |
| + phase-amplitude coupling | 0.755 | 0.756 | 0.756 |

![Main results](paper/images/main_results.png)

The complete streaming SSR front end needs about 1 ms per 10 ms frame for a full montage on one core; the buffered
bandpass features need about 6 ms.

All configurations are in [`paper/tables/main_results.tex`](paper/tables/main_results.tex), the statistics in
[`paper/tables/main_contrasts.tex`](paper/tables/main_contrasts.tex), and the text in [`paper/main.pdf`](paper/main.pdf).

## Installation

Python 3.10 or newer:

```bash
git clone https://github.com/wodeyara/SSR-neural-speech-decoding.git
cd SSR-neural-speech-decoding
pip install -e .
```

| Optional extra | Needed for |
|---|---|
| `pip install -e ".[somata]"` | fitting the oscillators again; the fitted parameters are in `somata_results/` |
| `pip install -e ".[notebooks]"` | opening the notebooks |
| `pip install -e ".[dev]"` | running the tests and the linter |

## Data

The recordings are public: download *SingleWordProductionDutch-iBIDS* from [OSF](https://osf.io/nrgx6/); it is described in
[Verwoert et al. (2022)](https://www.nature.com/articles/s41597-022-01542-9). Folders are set with environment variables,
so no code has to be edited:

| Variable | Content | Default |
|---|---|---|
| `SSR_PATH_BIDS` | the dataset | `SingleWordProductionDutch-iBIDS/` |
| `SSR_PATH_SOMATA` | fitted oscillator parameters | `somata_results/` |
| `SSR_PATH_FEATURES` | extracted features | `features/` |
| `SSR_PATH_RESULT` | decoding results | `results/` |

## Usage

**Without the dataset**, the tables and most figures can be reproduced from the committed results, for example:

```bash
python scripts/stats_contrasts.py --results results/all --preset main --latex paper/tables/main_contrasts.tex
python scripts/summarize_main.py --results results/all --latex paper/tables/main_results.tex
python scripts/plot_main.py --results results/all --out paper/images/main_results
```

**With the dataset**, run the main analysis (21 configurations per participant with nested selection of the PLS
components; about 4–6 h and up to 14 GB of memory per participant) and merge the participants:

```bash
export SSR_PATH_BIDS=/data/SingleWordProductionDutch-iBIDS
SSR_PATH_RESULT=results/sub-01 python scripts/run_comparisons.py --pts sub-01 --plan main   # repeat for every participant
python scripts/merge_results.py --in results --out results/all
```

[`docs/REPRODUCING.md`](docs/REPRODUCING.md) lists the commands for every table and figure of the paper.

**As a library**, for example to get the SSR features of one participant:

```python
from ssr_decoding.extract_features import extractSSPE, load_participant
from ssr_decoding.notebookfunctions import get_initParams

eeg = load_participant('sub-01')[0]  # samples x channels, 1024 Hz
oscillators = get_initParams('sub-01')  # fitted oscillators of every channel
features = extractSSPE(eeg, oscillators, engine='steady_state')  # 50 ms windows every 10 ms
```

## Repository

```text
src/ssr_decoding/    Python package
scripts/             command-line programs of the analysis (each documents itself with --help)
notebooks/           exploratory notebooks and first version of the report figures
somata_results/      fitted oscillator parameters of all ten participants
results/             decoding results, filter, phase and timing analyses
paper/               manuscript, figures, generated tables and review notes
docs/                how to reproduce the paper
tests/               tests on synthetic recordings and on the committed results
```

| Module | Content |
|---|---|
| `config` | folders and participants |
| `extract_features` | SSR, bandpass and matched-bandpass features, temporal context, target spectrogram |
| `phaseEM` | causal phase estimation with state-space oscillator models (Kalman filter and EM) |
| `ssr_filter` | steady-state form of the Kalman filter: frequency response, bandwidth, group delay, and a fast filter with the same output after the ~1 s gain transient |
| `notebookfunctions` | SOMATA initialisation, oscillator parameters, high-gamma template, `run_pipeline()` of the draft |
| `reconstruction_minimal` | PLS decoder with 10-fold cross-validation, chance level, audio synthesis |
| `experiments` | definitions of all feature sets and the plan of the main analysis |
| `MelFilterBank`, `reconstructWave` | mel filter bank and Griffin-Lim synthesis |
| `figstyle` | style shared by all figures: font sizes, palette, panel letters, saving as svg, pdf and png |

| Script | Purpose |
|---|---|
| `run_somata.py` | fit the oscillators (resumable, about 60 core-hours for the dataset) |
| `run_comparisons.py` | extract features and decode |
| `merge_results.py` | combine the participants |
| `stats_contrasts.py` | planned contrasts: Fisher z, paired t-tests, FDR within families, confidence intervals |
| `summarize_main.py`, `plot_main.py` | results table and main figure |
| `compare_filters.py` | SSR oscillators as filters: passbands, delays, relation to the bandpass envelope |
| `benchmark_runtime.py` | computing time per frame of the streaming SSR and bandpass pipelines |
| `lf_phase_analysis.py` | content and accuracy of the low-frequency phase features |
| `timing_analysis.py` | where each pipeline looks in time and where the speech information is |
| `plot_pipeline_schematic.py`, `plot_somata_example.py` | schematic of the pipeline; SOMATA search of one example channel |
| `figure_inputs.py`, `paper_figures.py` | remaining figures of the paper |
| `load_data.m` | example of loading a recording in MATLAB |

## Paper

```bash
cd paper && latexmk -pdf main.tex
```

[`paper/REVIEW_NOTES.md`](paper/REVIEW_NOTES.md) documents the code review, the verification of the numbers in the
manuscript and the open points, which are marked in red in the PDF.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
```

The tests need neither the dataset nor SOMATA. They also check that the committed results still give exactly the tables
of the paper.

## Citation and license

See [`CITATION.cff`](CITATION.cff); please also cite the dataset. The decoding pipeline is based on the code published
with it by Verwoert et al. The code is available under the [MIT License](LICENSE).
