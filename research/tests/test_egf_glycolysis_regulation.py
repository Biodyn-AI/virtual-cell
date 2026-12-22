"""RAM-only checks for retrospective, restricted-analyte pathway refinement."""
import copy
import importlib.util
import math
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def model():
    spec = importlib.util.spec_from_file_location('regulation', ROOT/'scripts/egf_glycolysis_regulation.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fit_accessor_cannot_use_future_or_other_analytes(model):
    comparisons = {n: {'24': {'observed_log2': v}, '48': object()}
                   for n, v in [('F16BP', 2.), ('ThreePG', 1.5)]}
    comparisons['ATP'] = object()
    assert model.training_targets({'comparisons': comparisons}) == [2., 1.5]
    with pytest.raises(ValueError):
        model.training_targets({'comparisons': {'F16BP': comparisons['F16BP']}})


def test_effective_regulation_changes_only_declared_fields_and_never_defaults(model):
    p = {'PKM2_Conc': 2., 'PGM_Vmax': 3., 'ATPase_Vmax': .2, 'unrelated': 9.}
    original = copy.deepcopy(p)
    a, f = model.regulated_parameters(p, 'PKM2_only', [math.log(.2)])
    assert a == dict(p, PKM2_Conc=.4) and f == 0.
    b, f = model.regulated_parameters(p, 'PKM2_PGAM', [math.log(.2), math.log(4.)])
    assert b == dict(p, PKM2_Conc=.4, PGM_Vmax=12.) and f == 0.
    c, f = model.regulated_parameters(p, 'PKM2_F26BP', [math.log(.2), 2.])
    assert c == dict(p, PKM2_Conc=.4) and f == 2e-6
    assert p == original
    for name, x in [('PKM2_only', [math.log(2.)]), ('PKM2_PGAM', [0., math.log(.5)]),
                    ('PKM2_F26BP', [0., -1.]), ('unknown', [0.])]:
        with pytest.raises(ValueError): model.regulated_parameters(p, name, x)


def test_score_keeps_fit_and_temporal_analyte_holdouts_separate(model):
    forecasts = {n: [0., 0.] for n in model.STOCKS}
    score = {'comparisons': {n: {str(h): dict(observed_log2=1., observed_run_folds=[2., 2.])
                               for h in [24, 48]} for n in model.STOCKS}}
    measured, summary = model.compare(forecasts, score)
    assert summary['training_24h']['count'] == 2
    assert summary['heldout_analytes_24h']['count'] == 7
    assert summary['all_48h']['count'] == 9
    assert summary['primary_targets_48h']['count'] == 2
    assert measured['F16BP']['48']['absolute_error_log2'] == 1.
    assert measured['F16BP']['48']['persistence_absolute_error_log2'] == 0.


def test_group_folds_use_geometric_run_mean_no_favorable_selection(model):
    assert model.mean_log2([2., 8.]) == 2.
    for bad in [[0., 1.], [-1., 2.], [math.nan, 1.], [1.]]:
        with pytest.raises(ValueError): model.mean_log2(bad)


def test_core_regulation_has_declared_rate_selectivity(model):
    sys.path.insert(0, str(ROOT/'src'))
    from vhcell import glycolysis_minute_reference_v1 as core
    state, p = core.nominal_initial_state(), core.nominal_parameters()
    p2, f = model.regulated_parameters(p, 'PKM2_PGAM', [math.log(.5), math.log(2.)])
    a, b = core.rates(state, p), core.rates(state, p2)
    assert b['PKM2'] == pytest.approx(.5*a['PKM2'])
    assert b['PGM'] == pytest.approx(2*a['PGM'])
    assert all(a[n] == b[n] for n in core.RATE_NAMES if n not in ['PKM2', 'PGM'])
    activated = dict(state, F26BP=2e-6)
    c = core.rates(activated, p)
    assert c['PFKP'] > a['PFKP']
    assert all(a[n] == c[n] for n in core.RATE_NAMES if n != 'PFKP')
    assert core.rhs_minutes(activated, p)['F26BP'] == 0.


def test_pool_checks_do_not_invent_flux_or_volume_scaling(model):
    row = list(range(1, 30))
    names = ['ATP', 'ADP', 'AMP', 'NAD', 'NADH', 'NTP', 'NDP', 'Creatine', 'Phosphocreatine']
    totals = model.pool_totals(names, row[:9])
    assert totals == [6., 9., 13., 17.]


def test_protocol_records_retrospective_information_and_fixed_objective(model):
    assert model.PROTOCOL['fit_hours'] == [24]
    assert model.PROTOCOL['fit_analytes'] == ['F16BP', 'ThreePG']
    assert model.PROTOCOL['target_history_already_visible'] is True
    assert model.PROTOCOL['minimum_precision_required'] == 'standard+tight'
    assert model.PROTOCOL['DUSP6_load'] is False


def test_log_ratio_preserves_zero_policy_and_small_sign(model):
    assert model.log2_ratio(1., 1.) == 0.
    assert model.log2_ratio(1.-1e-12, 1.) < 0
    with pytest.raises(ValueError): model.log2_ratio(0., 0.)
