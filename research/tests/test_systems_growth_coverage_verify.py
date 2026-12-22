"""Study 979. The reviewer reconstructs every estimator and handles prior ties."""
import numpy as np
from test_systems_growth_edges import labels
from scripts import systems_growth_coverage as model
from scripts import systems_growth_coverage_score as score
from scripts import systems_growth_coverage_verify as audit


def test_independent_memberships():
    methods = labels()+model.primary.NAMES+model.prior.src.NAMES+model.NAMES
    names,ix,groups = score.field(methods)
    expected,rows,sets = audit.registry(methods)
    assert names==expected
    np.testing.assert_array_equal(ix,[(r[0],r[-1]) for r in rows])
    assert list(groups)==audit.KEYS
    for g,s in zip(groups.values(),sets,strict=True):
        np.testing.assert_array_equal(g,s)


def test_verified_minima_and_all_new_entries_match_naive_repeated_search():
    rng = np.random.default_rng(42)
    y = rng.normal(size=16)
    p = rng.normal(size=(16,18))
    w = rng.dirichlet(np.ones(16),14)
    w[0] = 1./16
    members = [(i,) for i in range(18)]
    old = [np.arange(12),np.arange(8)]
    extended = [np.arange(17),np.arange(13),*old,np.arange(17),np.arange(13,17),
                np.arange(6,17),np.arange(15,17)]
    direct = w@abs(p-y[:,None])
    picks = lambda groups: np.column_stack([g[direct[:,g].argmin(1)] for g in groups])
    older = dict(winners=picks(old),mae=direct[0,:13],gains=direct[np.arange(len(w))[:,None],picks(old)]-direct[:,[12]])
    newer = dict(winners=picks(extended))
    points,gains = audit.recover(np.arange(16),y,p,w,members,extended,older,newer,12)
    np.testing.assert_allclose(points,direct[0])
    np.testing.assert_allclose(gains,direct[np.arange(len(w))[:,None],picks(extended)]-direct[:,[-1]])
