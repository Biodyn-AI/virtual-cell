"""Assay-free replacement for the pooled 688 loading curve."""
import numpy as np
import pytest
from scripts import systems_sequence_cell_issue as run


def test_unit_density_limits_and_no_pooling():
    length = np.array([3., 20.,100.,2000.])
    np.testing.assert_allclose(run.loading(length),[.25,.318,1.59,30.])
    np.testing.assert_allclose(run.loading(length[1:2]),[.318])
    np.testing.assert_equal(length,[3.,20.,100.,2000.])


@pytest.mark.parametrize('bad',[[1.,0.],[np.nan],[np.inf],[[3.,4.]],[]])
def test_bad_lengths(bad):
    with pytest.raises(ValueError):
        run.loading(np.asarray(bad))


def test_inputs_exclude_translation_response():
    assert set(run.REFERENCE)=={'architecture','response-clock'}
    assert set(run.PUBLIC)=={'hgnc','proteins'}
    assert run.MODES[0]=='coupled'
    assert len(run.MODES)==14
