"""Cross-check a Cholesky implementation without using a historical assay."""
import numpy as np
import pandas as pd
from scripts import systems_growth_conditional as m
from scripts import systems_growth_conditional_verify as audit


def test_cholesky_reduction_matches_group_conditioning():
    rng = np.random.default_rng(744)
    n = 20
    raw = rng.uniform(-35.,140.,size=(n,2,3))
    g = rng.normal(40.,22.,size=(16,3,3))
    frame = pd.DataFrame(raw.reshape(n,6),columns=['a0','a1','a2','b0','b1','b2'])
    frame['line'] = ['D','B','A','C','C','C','C','B']*2+['X','W','X','T']
    frame['first'],frame['second'] = np.tile(['f','p'],10),np.tile(['p','f'],10)
    frame['dose_a'] = frame['dose_b'] = np.repeat([3,5,3,5,3,6],[8,8,1,1,1,1])
    frame['pair'] = 'f,p'
    net = m.encoder().double()
    a = m.infer(net,*m.prepare(frame,raw,g))
    state = {k:v.numpy() for k,v in net.state_dict().items()}
    aligned = audit.align(frame,g)
    calculated = audit.direct(*aligned,state)
    assert a.keys()==calculated.keys()
    for k in a:
        np.testing.assert_allclose(a[k],calculated[k],atol=2.e-12,rtol=0.)
    assert not np.allclose(a['displaced'],a['full'])


def test_readout_replayed_from_weights():
    rng = np.random.default_rng(66)
    x = rng.normal(size=(28,124))
    t = m.torch
    net = t.nn.Sequential(t.nn.Linear(124,96),t.nn.SiLU(),t.nn.Linear(96,64),t.nn.SiLU(),
                          t.nn.Linear(64,48),t.nn.SiLU(),t.nn.Linear(48,1))
    params = {'a_'+k:v.numpy() for k,v in net.state_dict().items()}
    pred = audit.mlp(x,params,'a_',4)
    reference = net.double()(t.tensor(x)).detach().numpy()
    np.testing.assert_allclose(pred,reference,atol=1.e-13,rtol=0.)


def test_registry_recovers_all_prior_draw_sets():
    from test_systems_growth_calibration import earlier
    from scripts import systems_growth_conditional_score as scorer
    levels = []
    lib = m
    for _ in range(8):
        levels = lib.NAMES+levels
        lib = lib.prior.src
    labels = earlier()+levels
    # Give a few of the synthetic historical slots their fixed-contrast names.
    labels[:11] = ['nci','recovery','direct891','pair891','no_noise897','susceptibility897',
                   'raw906','heterogeneity906','factors921','pool933','contextual933']
    names,ix,groups = scorer.field(labels)
    recovered,entries,registry = audit.registry(labels)
    assert recovered==names and list(groups)==audit.KEYS
    np.testing.assert_array_equal(ix,[(g[0],g[-1]) for g in entries])
    for key,pool in zip(groups,registry,strict=True):
        np.testing.assert_array_equal(groups[key],pool)

    winners = np.array([group[-1] for group in registry])
    contrasts = audit.fixed_contrasts(names,labels,winners,'pair891+pool933')
    previous = scorer.prior_winners(winners)
    assert list(contrasts.items())[:len(previous)]==list(previous.items())
    assert len(contrasts)==205 and set(contrasts).isdisjoint(groups)
    assert names[contrasts['bridge1026']]=='bridge1026'
    assert contrasts['coverage']==contrasts['leaderFG']
    assert all(names[contrasts[key]]==key for key in m.NAMES[:-1])
    assert m.NAMES[-1] not in contrasts
