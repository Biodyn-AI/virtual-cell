import numpy as np
import pytest
from scripts import systems_polysome_runs as run


def fake():
    pairs = {}
    for batch, n in [(1,2),(1,3),(2,1),(2,3),(2,4)]:
        for fraction in ('T','P'):
            for arm in (0,2):
                name = f'Run{batch}_Sample_{fraction}{arm}{n}'
                pairs[name] = dict(author=name, consistent=True)
    for name in ['Run1_Sample_T21','Run2_Sample_P02','Run2_Sample_P22']:
        pairs[name] = dict(author=name, consistent=True)
    return pairs


def test_recover_complete_quartets_without_order():
    pairs = fake()
    labels = sorted(pairs, reverse=True)
    index = run.indices(labels,pairs)
    assert index.shape == (2,2,5)
    assert len(set(index.ravel())) == 20
    assert np.asarray(labels)[index[1,1]].tolist() == [
        'Run1_Sample_P22','Run1_Sample_P23','Run2_Sample_P21','Run2_Sample_P23','Run2_Sample_P24']


def test_fail_on_doubtful_non_unique_or_missing_labels():
    for key, value in [('consistent', False), ('author','Run1_Sample_T03'), ('author','Run2_Sample_T02')]:
        pairs = fake()
        pairs['Run1_Sample_T02'][key] = value
        with pytest.raises(ValueError):
            run.indices(list(pairs),pairs)


def test_control_reconstruction():
    x = np.arange(46.).reshape(2,23)
    assert np.array_equal(run.original(x)[0,1,1],np.arange(18,23))
    assert np.array_equal(run.original(x)[1,0,1],np.arange(23+12,23+17))
