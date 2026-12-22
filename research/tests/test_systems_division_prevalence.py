import itertools
import numpy as np
from scipy.special import betaln
from scripts import systems_division_prevalence as m


def exact(s,pi,k):
    """Enumerate all latent event sets with their prior and observed likelihood."""
    states = np.array(list(itertools.product([0,1],repeat=len(s))))
    total = states.sum(1)
    prior = np.exp(betaln(total+k*pi,len(s)-total+k*(1-pi))-betaln(k*pi,k*(1-pi)))
    evidence = np.prod(np.where(states,s/pi,(1-s)/(1-pi)),axis=1)
    weights = prior*evidence
    return weights@states/weights.sum()


def test_positive_integral_matches_direct_label_enumeration():
    for pi in [.013,.35,.8]:
        for n in range(1,9):
            s = np.linspace(.002,.99,n)
            x = m.posterior(s,pi,16)
            np.testing.assert_allclose(x,exact(s,pi,16),atol=2.e-12,rtol=0.)
            np.testing.assert_allclose(m.posterior(s[::-1],pi,16),x[::-1],atol=1.e-13)


def test_reference_peers_give_no_new_information():
    s = np.repeat(.02,48)
    s[0] = .57
    x = m.posterior(s,.02,64)
    np.testing.assert_allclose(x[0],s[0],atol=1.e-12)
    assert np.all(x[1:]>.02)
    assert np.ptp(x[1:])==0.


def test_one_image_cannot_change_another_and_repeated_values_keep_ties():
    p = np.array([.2,.2,.3,.4,.1,.4,.1,.4,.2,.2,.4])
    h = np.array([24,24,24,46,46,46,48,48,48,48,50])
    y = np.array([1,0,0,0,0,0],bool)
    f = np.zeros_like(h)
    a = p[6:]
    first,info = m.estimate(f,h,y,p,a,a,a)
    assert first.shape==(5,11) and info['changed']==0
    np.testing.assert_equal(first[2],first[3])
    p[-1] = .9
    second,updated = m.estimate(f,h,y,p,a,a,a)
    assert info['weights']==updated['weights']
    np.testing.assert_equal(first[:-1],second[:-1])


def test_weight_minimizes_regularized_loss():
    f = np.array([1,1,1,2])
    p = np.array([.1,.4,.3,.05])
    y = np.array([1.,0.,0.,0.])
    delta = np.array([.2,.11,.08,.2])
    z = m.step(f,p,y,delta)
    def loss(a):
        return np.mean((y-p-a*delta)[:3]**2)*2+2*(y-p-a*delta)[-1]**2+.1*(a-.25)**2
    assert 0<z<1
    assert loss(z)<=min(loss(t) for t in np.linspace(0,1,101))
    assert m.step(f,p,y,-y)==0.


def test_stronger_field_retains_the_986_nominee_by_itself_and_pairs_it_with_every_control():
    from pathlib import Path
    import json
    from scripts import systems_division_prevalence_score as score
    path = Path(__file__).resolve().parents[1]/'results/systems_division_duel_scores.json'
    contrasts = json.loads(path.read_bytes())['panels']['Granada']['all']['comparisons']
    names = [*list(contrasts)[:361],'duel_joint',*m.NAMES[:-1]]
    labels,groups = score.roster(names)
    assert len(labels)==len(set(labels))==69378
    assert len(groups['history986'])==65342
    assert len(groups['history981'])==60727
    assert labels[groups['history986'][-1]]=='duel_joint'
    assert all('duel_joint+'+k in labels for k in m.NAMES[:-1])
    assert not any(m.NAMES[-1] in k for k in labels)
