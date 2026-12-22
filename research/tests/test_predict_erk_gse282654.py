"""Manufactured forecast tests; no model engine or assay outcomes."""
import importlib.util
import math
from pathlib import Path

import pytest


@pytest.fixture
def runner():
    path = Path(__file__).resolve().parents[1]/'scripts/predict_erk_gse282654.py'
    spec = importlib.util.spec_from_file_location('erk_forecast', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def test_projection_counts_each_double_state_once_with_actual_volume(runner):
    columns = ['time', 'dC', 'dN', 'sC', 'ppERKnuc', 'pRSKnuc', 'm_DUSP6']
    weights = {'dC': {'compartment': 'C', 'activation_phosphate_ledger_weight': 2},
               'dN': {'compartment': 'N', 'activation_phosphate_ledger_weight': 2},
               'sC': {'compartment': 'C', 'activation_phosphate_ledger_weight': 1}}
    row = [[0., 2., 4., 1., 40., 0., .3]]
    result = runner.project(row, columns, weights, {'C': 3., 'N': 1.}, [40., 4., 10., 4.])
    assert result['D_nmol'] == [10.] and result['S_nmol'] == [3.]
    assert result['H'] == [.5]
    assert result['m_DUSP6_nM'] == [.3]


def cases(runner):
    result = []
    for dose in (0., 1.56):
        for precision in ('standard', 'tight'):
            arrays = {field: [1.]*6 for field in runner.FIELDS}
            arrays['D_nmol'] = [1.]+[2. if dose else 1.]*5
            arrays['S_nmol'] = [1.]*6
            result.append(dict(dose_nM=dose, precision=precision, **arrays))
    return result


def test_complete_paired_forecast_and_conditional_envelope(runner):
    result = runner.summarize(cases(runner), {'D_nmol': 1e-12, 'S_nmol': 1e-12}, {(d, p): 1. for d in (0., 1.56) for p in ('standard', 'tight')})
    assert result['log2_D_EGF_over_PBS'] == [0.]+[1.]*5
    low = result['mono_recognition_outer_log2']['lower'][1]
    high = result['mono_recognition_outer_log2']['upper'][1]
    for affinity in (0., .25, .5, .75, 1.):
        signal = math.log2((2.+affinity)/(1.+affinity))
        assert low <= signal <= high
    assert result['RNA_24h_anchor_max_scaled_error'] == 0


def test_bad_precision_anchor_and_incomplete_cases_fail(runner):
    anchors = {(d, p): 1. for d in (0., 1.56) for p in ('standard', 'tight')}
    for mutation in ('precision', 'anchor', 'missing'):
        rows = cases(runner)
        if mutation == 'precision': rows[0]['D_nmol'][3] = 10.
        if mutation == 'anchor': rows[0]['m_DUSP6_nM'][4] = 2.
        if mutation == 'missing': rows.pop()
        with pytest.raises(ValueError):
            runner.summarize(rows, {'D_nmol': 1e-12, 'S_nmol': 1e-12}, anchors)
