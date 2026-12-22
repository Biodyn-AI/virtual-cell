import numpy as np
from scipy import sparse
import pytest

from scripts.systems_site_cell_issue import counts, prepare_clock, rearrange, inspect_driver


def test_retain_supported_native_estimates_and_defaults():
    native = np.array([3.,np.nan,np.nan])
    bank = {'native_min':native,'protein_half_min':np.array([3.,5.,np.nan])}
    np.testing.assert_equal(prepare_clock(native,bank,'native_protein'),native)
    np.testing.assert_equal(prepare_clock(native,bank,'coupled'),bank['protein_half_min'])
    bank['protein_half_min'][0] = 4.
    with pytest.raises(ValueError):
        prepare_clock(native,bank,'coupled')


def test_count_support_and_exclude_clamped_and_observed_quantities():
    signal = np.array([[0,0,0],[.01,-.2,.2]])
    outputs = dict(activity=signal,site=signal,site_abundance=signal,free=np.array([.25,.25]),
                   provisional=signal,protein=signal)
    summary = counts(outputs,np.array([1,2]),.01)
    assert summary['changed']==6 and summary['by_group']['activity']==0
    assert summary['by_group']['site']==2 and 'site_abundance' not in summary['by_group']


def test_annotated_partner_permutation_only_within_degree():
    pairs = sparse.csr_matrix([[0.,1.,0.,0.],[1.,0.,0.,0.],[.5,.5,0.,0.],[0.,0.,0.,0.]])
    out = rearrange(pairs)
    np.testing.assert_array_equal(out.getnnz(1),pairs.getnnz(1))
    np.testing.assert_array_equal(out.sum(1),pairs.sum(1))
    np.testing.assert_array_equal(out.diagonal(),0.)


def test_driver_requires_complete_program():
    example = dict(program='Gross',precision={'own_abs':1.e-6,'matched_abs':.01})
    with pytest.raises(ValueError):
        inspect_driver(example)
