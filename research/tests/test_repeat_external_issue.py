import numpy as np
import pytest

from scripts import repeat_external_issue as issue
from scripts.repeat_external_score import check_names
from scripts.repeat_sparse_score import load_forecast


def test_method_inventories_are_unique_and_contain_the_experts():
    for budget, names in issue.METHODS.items():
        check_names(names)
        assert names[-2:] == ['balanced', 'matched']
        assert set(issue.match.EXPERTS[budget]) <= set(names[:-2])
        assert len(names) == {'full': 115, 'short': 115}[budget]


def test_standalone_and_bank_reject_changed_marker_or_source(tmp_path):
    path = tmp_path / 'calibration' / 'case.npz'
    path.parent.mkdir()
    ids = np.arange(768)
    np.savez(path, ids=ids, reference_ids=np.arange(768, 896), x=np.ones((128, 7), int),
             y=np.ones((128, 6), int), query=np.ones((768, 7), int))
    names = ['other', 'matched']
    cdf = np.full((2, 768, 6, 64), .5, np.float32)
    issue.standalone(tmp_path, path, ids, cdf[-1])
    bank = dict(methods=names, entries={}, cli={})
    issue.save_bank(tmp_path, path, ids, cdf, bank, 'full')
    np.testing.assert_array_equal(load_forecast(tmp_path, path, bank, protocol=214)[1], cdf)
    assert bank['cli'][path.stem] == issue.sha256(cdf[-1].tobytes()).hexdigest()
    cdf[-1, 0, 0, 0] = 0.
    with pytest.raises(ValueError):
        issue.save_bank(tmp_path, path, ids, cdf, bank, 'full')
    single = tmp_path / 'standalone' / path.name
    with np.load(single) as archive:
        fields = dict(archive)
    fields['markers'] = fields['markers'][::-1]
    np.savez(single, **fields)
    with pytest.raises(ValueError):
        issue.validate_standalone(tmp_path, path, ids)
