import numpy as np
import pytest

from scripts import repeat_pattern_evaluate as evaluate


def test_pattern_labels_require_issued_ids_and_valid_counts(tmp_path):
    ids = np.arange(768)
    sample = dict(ids=ids, y=np.full((128, 6), 7, int))
    path = tmp_path / 'case.npz'
    y = np.arange(768)[:, None] + np.zeros((768, 6), int)
    y[0, 0] = 8
    np.savez(path, ids=ids, y=y)
    code = evaluate.outcome(path, sample)
    assert code[0] == 1 and code[7] == 0 and code[8] == 63
    np.savez(path, ids=ids[::-1], y=y)
    with pytest.raises(ValueError):
        evaluate.outcome(path, sample)
    np.savez(path, ids=ids, y=y.astype(float))
    with pytest.raises(ValueError):
        evaluate.outcome(path, sample)


def test_claim_requires_both_laboratories_and_positive_recombination_control():
    def row(flag, lower):
        return dict(replication_eligible=flag, serial_passes=False, recombined=dict(interval97_5=[lower, 1.]))
    assert evaluate.decision({'CAVA': row(True, .1), 'Immuno': row(True, .5)})['association_supported']
    value = evaluate.decision({'CAVA': row(True, .1), 'Immuno': row(True, -.01)})
    assert value['replication_eligible'] and not value['association_supported']
    assert not evaluate.decision({'CAVA': row(True, .1), 'Immuno': row(False, .01)})['replication_eligible']
    with pytest.raises(ValueError):
        evaluate.decision({'CAVA': row(True, .1)})
