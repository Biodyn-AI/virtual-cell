"""Model-free checks of the Kumo forecast contract using synthetic arrays."""
import numpy as np
import pytest


def test_repeated_fits_keep_target_orientation_and_three_query_chunks():
    from scripts.repeat_surface_fast import run_model, QUANTILES
    events=[]
    class Output:
        numerical_columns=QUANTILES

    class Model:
        def fit(self, x, y, num_estimators):
            events.append(('fit',x,y,num_estimators))

        def predict(self, chunk):
            events.append(('predict', chunk[0], chunk[-1]))
            return Output()

        def clear(self):
            events.append(('clear',))

    model = Model()
    for label in ('a','b'):
        assert len(run_model(model, 'features', label, np.arange(768))) == 3
        assert events[-5:] == [('fit','features',label,8), ('predict',0,255),
                              ('predict',256,511), ('predict',512,767), ('clear',)]


def test_archived_evaluation_rejects_modified_cdf_and_donor_order(tmp_path):
    from scripts.repeat_surface_fast import compare
    path = tmp_path/'archive.npz'
    ids = np.array([3,5])
    cdf = np.array([.123,.5],dtype='float32')
    np.savez(path,ids=ids,cdf=cdf,source='abc')
    compare(path,ids,cdf,'abc')
    with pytest.raises(AssertionError):
        compare(path,ids,cdf + np.float32(1e-6),'abc')
    with pytest.raises(AssertionError):
        compare(path,ids[::-1],cdf,'abc')


def test_output_order_errors_clear_caches_before_the_next_fit():
    from scripts.repeat_surface_fast import run_model, QUANTILES
    from types import SimpleNamespace
    from unittest.mock import Mock
    bad = Mock()
    bad.predict.return_value = SimpleNamespace(numerical_columns=QUANTILES[::-1])
    with pytest.raises(ValueError,match='quantile'):
        run_model(bad,'x','y',np.arange(768))
    bad.clear.assert_called_once_with()


def test_partition_assigns_each_complete_donor_to_one_worker():
    from scripts.repeat_surface_fast import distribute
    donors=list(range(27))
    jobs=distribute(donors,3)
    assert [len(j) for j in jobs] == [9,9,9]
    assert sorted(donor for group in jobs for donor in group) == donors
    assert distribute(donors,1) == [donors]
    with pytest.raises(ValueError):
        distribute(donors,0)


def test_reference_selects_inputs_without_examining_unlisted_donors(tmp_path,monkeypatch):
    from scripts import repeat_surface_fast as fast
    inputs=tmp_path/'inputs'
    reference=tmp_path/'reference'
    inputs.mkdir()
    reference.mkdir()
    (inputs/'not-authorized.npz').touch()
    for i in range(27):
        (reference/f'{i:02d}.npz').touch()
    def mock_run(sources,out,archive):
        assert archive==reference
        assert sources==[inputs/f'{i:02d}.npz' for i in range(27)]
        return dict(donors={p.stem:{} for p in sources})
    monkeypatch.setattr(fast,'run_group',mock_run)
    fast.issue(inputs,tmp_path/'results',reference)
