from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_detection_uses_native_controls_and_target_specific_source_ratio():
    from competitive_wtc_states30_detection import learn, predict
    from competitive_wtc_states30 import RETAINED

    support = np.array(RETAINED)[None, :] * np.array([[0.5], [0.8]])
    fitted = learn(['A', 'B'], support, np.array([0.25, 0.4]), 0.025)
    assert fitted['retention'] == 0.5
    assert fitted['simple_ratio'] == 0.5
    actual = predict(['B', 'A'], support[::-1], fitted)
    np.testing.assert_allclose(actual['target_specific_ratio'], [0.4, 0.25])
    np.testing.assert_allclose(actual['shared_thinning'], [0.4, 0.25])
    assert fitted['responding'] == 1


def test_aggregate_uses_target_cell_weights_and_only_eligible_libraries():
    from competitive_wtc_states30_detection import aggregate

    targets = ['A']
    grids = {('1', 'A'): np.ones(3), ('2', 'A'): np.ones(3) * 0.5, ('3', 'A'): np.zeros(3)}
    freq = {
        ('1', 'NT'): 55,
        ('2', 'NT'): 80,
        ('3', 'NT'): 1,
        ('1', 'A'): 50,
        ('2', 'A'): 150,
        ('3', 'A'): 400,
    }
    names, values, coverage = aggregate(grids, freq, targets)
    assert names == targets
    assert coverage == {'A': {'1': 50, '2': 150}}
    np.testing.assert_allclose(values, [0.625 * np.ones(3)])


def test_public_forecast_uses_untreated_histogram_including_zeros():
    import pytest
    from competitive_wtc_states30_detection import predict_histogram

    model = {'retention':.5, 'responding':1., 'mixed_retention':.5,
             'h1_retention':.025, 'simple_ratio':.5,
             'target_rates':{'A':.5}, 'target_ratios':{'A':.4}}
    estimates = predict_histogram(model, 'A', [2, 0, 2])
    assert estimates['unchanged'] == .5
    assert estimates['target_specific_thinning'] == .375
    assert estimates['target_specific_ratio'] == .2
    with pytest.raises(ValueError, match='nonnegative'):
        predict_histogram(model, 'A', [2, -1])
    with pytest.raises(ValueError, match='source'):
        predict_histogram(model, 'MISSING', [1, 8])


def test_paired_detection_compares_every_method_on_matching_targets():
    from competitive_wtc_states30_detection import paired

    scores = paired({'winner':np.array([0., 0., .2]), 'other':np.array([.5, .3, .2])}, 'winner')
    row = scores['other']
    assert row['wins'] == 2 and row['ties'] == 1
    np.testing.assert_allclose(row['gain'], .8 / 3)
    assert row['interval'][1] > 0


def test_optional_complete_loss_baseline_preserves_sealed_audit(tmp_path):
    from competitive_crispri import dump, load
    from competitive_median import file_hash
    from competitive_wtc_states30_detection import audit

    f = tmp_path/'forecast.npz'
    np.savez(f, targets=['A','B'], unchanged=[.9,.8], target_specific_thinning=[.8,.3])
    dump(f.with_suffix('.json.gz'), {'sha256':file_hash(f)})
    y,c = tmp_path/'truth.npz',tmp_path/'controls.npz'
    np.savez(y, targets=['A','B'], values=[.9,.1])
    np.savez(c, targets=['A','B'], values=[[.9],[.9]])
    audit(f,y,c,y,tmp_path/'usual.json.gz')
    audit(f,y,c,y,tmp_path/'extra.json.gz', complete_loss=True)
    original,extra=(load(tmp_path/(name+'.json.gz')) for name in ('usual','extra'))
    assert 'complete_loss' not in original['methods']
    assert extra['methods']['complete_loss']['mae'] == .5
    assert all(extra['methods'][k] == v for k,v in original['methods'].items())
