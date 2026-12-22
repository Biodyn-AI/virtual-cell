import numpy as np
import pytest

from repeat_bulk_rna_release import append_bank, summaries, supervised_roster


def test_registration_includes_every_learner_and_donor_scope():
    classic = supervised_roster('conventional')
    boosted = supervised_roster('boosted')
    assert len(classic) == 772 and len(boosted) == 292
    assert len(classic | boosted) == 1060
    assert 'donor_average/both/rank/fractional/equal_blend' in classic
    assert summaries('kumo_large') == ('median', 'quantile_average')


def test_missing_reordered_or_conflicting_fold_cannot_complete_a_forecast():
    merged = {}
    ids = np.array(['g1', 'g2', 'g3'])
    take = np.array([True, False, True])
    bank = dict(ids=ids[take], names=np.array(['m']), values=np.array([[.2], [.4]]))
    append_bank(merged, ids, take, bank, {'m'})
    assert np.isnan(merged['m'][1])
    append_bank(merged, ids, take, bank, {'m'}, allow_duplicates={'m'})
    for bad in [dict(bank, ids=bank['ids'][::-1]), dict(bank, values=np.array([[.3],[.4]])),
                dict(bank, values=np.array([[.2],[1.2]])), dict(bank, names=np.array(['x']))]:
        with pytest.raises(ValueError):
            append_bank(merged, ids, take, bad, {'m'}, allow_duplicates={'m'})
    with pytest.raises(ValueError):
        append_bank(merged, ids, take, bank, {'m'})


def test_public_computation_variant_uses_its_own_validation_and_cpu_pilot():
    from repeat_bulk_rna_release import accelerator_paths

    assert accelerator_paths({}, 'kumo_medium') == ('kumo_medium.json', 'accelerator_parts')
    assert accelerator_paths({'execution_variant': np.array('streaming')}, 'kumo_medium') == (
        'kumo_medium_streaming.json', 'streaming_parts')
    with pytest.raises(ValueError):
        accelerator_paths({'execution_variant': np.array('other')}, 'kumo_medium')
