"""Analysis plan, statistics, and agreement of the committed results with the tables of the paper."""

import json
import subprocess
import sys

import numpy as np
import pytest
from scipy import stats

import compare_filters
import merge_results
import plot_main
import plot_pipeline_schematic
import plot_somata_example
import stats_contrasts
import summarize_main
from ssr_decoding import config, experiments, ssr_filter
from ssr_decoding import notebookfunctions as nf

ROOT = config.PROJECT_ROOT
RESULTS = ROOT / 'results/all'


def test_plan_and_contrasts_use_defined_feature_sets():
    names = {name for name, _ in experiments.MAIN_PLAN} | {n for pair in experiments.MATCHED_CONTRASTS for n in pair}
    assert names <= set(experiments.FEATURE_SETS)
    suffixes = [feature_set.suffix for feature_set in experiments.FEATURE_SETS.values()]
    assert len(set(suffixes)) == len(suffixes)


def test_results_of_the_main_plan_are_complete():
    for name, causal_stack in experiments.MAIN_PLAN:
        r = experiments.load_group_result(RESULTS, name, causal_stack)
        assert r is not None, name
        assert r.shape == (10, 10, 23)
        assert np.isfinite(r).all()


def test_contrasts_of_the_paper_are_in_the_plan():
    keys = {key for family in stats_contrasts.MAIN_FAMILIES.values() for pair in family for key in pair}
    plan = {f'{name}@{"past" if causal else "sym"}' for name, causal in experiments.MAIN_PLAN}
    assert keys <= plan


def run(monkeypatch, script, *arguments):
    monkeypatch.setattr(sys, 'argv', [script.__name__, *map(str, arguments)])
    script.main()


def test_contrast_table_of_the_paper(monkeypatch, tmp_path):
    out = tmp_path / 'table.tex'
    run(monkeypatch, stats_contrasts, '--results', RESULTS, '--preset', 'main', '--latex', out)
    assert out.read_text() == (ROOT / 'paper/tables/main_contrasts.tex').read_text()


def test_results_table_of_the_paper(monkeypatch, tmp_path):
    out = tmp_path / 'table.tex'
    run(monkeypatch, summarize_main, '--results', RESULTS, '--latex', out)
    assert out.read_text() == (ROOT / 'paper/tables/main_results.tex').read_text()


@pytest.mark.parametrize(
    'script, arguments, name',
    [
        (plot_main, ['--results', RESULTS, '--out', 'FOLDER/main_results'], 'main_results'),
        (plot_pipeline_schematic, ['--out', 'FOLDER/pipeline_schematic'], 'pipeline_schematic'),
        (plot_somata_example, ['--plot', '--out', 'FOLDER/somata_example'], 'somata_example'),
        (
            compare_filters,
            ['--replot', 'FOLDER', '--pts', 'sub-01', '--out', ROOT / 'results/filters'],
            'ssr_vs_bandpass_filters_sub-01',
        ),
    ],
)
def test_figures_from_committed_results(script, arguments, name, monkeypatch, tmp_path):
    run(monkeypatch, script, *(str(a).replace('FOLDER', str(tmp_path)) for a in arguments))
    for extension in ('svg', 'pdf', 'png'):
        assert (tmp_path / f'{name}.{extension}').stat().st_size > 0
        assert (ROOT / f'paper/images/{name}.{extension}').exists()


def test_merged_results_equal_the_participant_results(monkeypatch, tmp_path):
    run(monkeypatch, merge_results, '--in', ROOT / 'results', '--out', tmp_path)
    merged = sorted(tmp_path.glob('*linearResults.npy'))
    assert merged
    for path in merged:
        np.testing.assert_array_equal(np.load(path), np.load(RESULTS / path.name))


def test_contrasts_are_paired_t_tests_on_fisher_z():
    rng = np.random.default_rng(0)
    a, b = (np.clip(rng.normal(mean, 0.1, (10, 10, 23)), -0.9, 0.9) for mean in (0.5, 0.45))
    row = stats_contrasts.run_contrasts({'a': a, 'b': b}, [('a', 'b')])[0]
    za, zb = (np.arctanh(x).mean(axis=(1, 2)) for x in (a, b))
    expected = stats.ttest_rel(za, zb)
    numbers = [value for value in row.values() if isinstance(value, float)]
    assert any(np.isclose(value, expected.statistic) for value in numbers)
    assert any(np.isclose(value, expected.pvalue) for value in numbers)


@pytest.mark.parametrize('participant', config.PARTICIPANTS)
def test_committed_oscillators_give_valid_models(participant, monkeypatch):
    monkeypatch.delenv('SSR_PATH_SOMATA', raising=False)
    params = nf.get_initParams(participant)
    with open(config.somata_dir() / f'{participant}_somata_results.json') as f:
        assert len(params) == len(json.load(f)['channels'])
    for channel in params:
        assert np.any((channel['freqs'] >= 70) & (channel['freqs'] <= 170))
        filter_matrix, _ = ssr_filter.ssr_lti(channel)
        assert np.abs(np.linalg.eigvals(filter_matrix)).max() < 1  # stable filter
        assert np.all(channel['sigmaFreqs'] > 0)


@pytest.mark.parametrize('script', sorted(p.name for p in (ROOT / 'scripts').glob('*.py')))
def test_scripts_describe_themselves(script):
    result = subprocess.run([sys.executable, ROOT / 'scripts' / script, '--help'], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert 'usage' in result.stdout
