# Notebooks

Exploratory notebooks and the first version of the report figures. They are kept with their saved outputs, because
[`paper/REVIEW_NOTES.md`](../paper/REVIEW_NOTES.md) refers to them by cell number. The figures and numbers of the paper
come from the scripts, see [`docs/REPRODUCING.md`](../docs/REPRODUCING.md).

| Notebook | Content |
|---|---|
| `report_figures.ipynb` | figures and statistics of the first version; superseded by `scripts/paper_figures.py`, `plot_main.py` and `stats_contrasts.py` |
| `PAC.ipynb` | phase and phase-amplitude-coupling features: computing time and decoding accuracy |
| `PLS_tuning_plus_Weightanalysis.ipynb` | number of PLS components, PLS weights per oscillator frequency |
| `find_peak_freqs.ipynb` | oscillator search with SOMATA and rules for the high-gamma template (70 MB because of its outputs; needs the `somata` extra) |
| `viz_features.ipynb`, `viz_peak_freqs.ipynb` | features and oscillator frequencies next to the speech signal |
| `parameter_evolution.ipynb` | re-estimation of the SSR parameters over the recording |
| `pls_results.json` | results of the first PLS grid search |

The setup cells use the `ssr_decoding` package (`pip install -e ".[notebooks]"`) and the folders described in the main
README. The other cells are unchanged apart from paths, and some depend on the order in which they were run or on files
of the first version that are not in the repository.
