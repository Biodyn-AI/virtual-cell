import numpy as np
import pytest
from scripts import systems_protein_mixtures_score as m


def test_transfer_helper_separates_references_and_targets():
    refs = np.zeros((3,128,6),int)
    refs[0] = np.arange(128)[:,None]
    refs[1,:,0] = refs[1,:,1] = np.arange(128)
    refs[2,:,1] = np.arange(128)
    refs[2,:,0] = np.arange(128)[::-1]
    matrix,peer,zeros = m.associations(refs)
    np.testing.assert_array_equal(matrix.diagonal(axis1=1,axis2=2),0)
    assert matrix[0,0,1]==pytest.approx(1.-128**-2)
    assert zeros[1,2]==.5
    np.testing.assert_allclose(peer[0],np.zeros((6,6)),atol=1.e-14)
    np.testing.assert_allclose(peer[1],(matrix[0]+matrix[2])/2)
    with pytest.raises(ValueError):
        m.associations(refs[:1])


def test_five_channels_rotate_only_the_matrices():
    rng = np.random.default_rng(42)
    a,d = rng.normal(size=(2,18,6))
    p,l = rng.normal(size=(2,6,6))
    z = rng.normal(size=6)
    columns = m.channels(a,d,p,l,z)
    q = np.stack([d@l,d@(p-l),a@(p-l),2*d*a,d*z])
    np.testing.assert_allclose(columns,q-q.mean(1,keepdims=True))
    other = m.channels(a,d,p,l,z,True)
    np.testing.assert_array_equal(other[3:],columns[3:])
    assert not np.allclose(other[:3],columns[:3])


def test_qualification_requires_same_pair_omissions_and_no_veto():
    def case():
        return dict(gain=.1,omissions=[.05,.05],absolute={size:{'97.5':[.01,.02]} for size in (16384,65536)})
    scores = {site:{k:case() for k in m.REQUIRED} for site in m.prior.SITES}
    assert m.decision(scores)['attribution']['qualifies']
    scores['Stanford'][m.REQUIRED[-1]]['absolute'][65536]['97.5'] = [-.1,-.01]
    assert m.decision(scores)['qualifies'] and not m.decision(scores)['attribution']['qualifies']
    for site in m.prior.SITES[::2]:
        scores[site]['full']['omissions'][1] = -.1
    assert not m.decision(scores)['qualifies']


def test_pairs_and_previous_predictions():
    names = [str(i) for i in range(251)]+m.NAMES
    names[:9] = m.prior.CONVENTIONAL
    names[9:20] = m.prior.PUBLIC
    labels,spec,groups = m.fields(names)
    assert len(labels)==109215 and len(groups['previous'])==94376
    assert len(groups['full'])==109214 and len(groups['eligible'])==108407
    assert len(groups['public'])==590
    assert not np.any(spec[groups['eligible'],:2]==251)
