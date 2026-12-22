import numpy as np
from scripts import protein1070_score as score


def test_graph_attribution_and_adverse_veto():
    assert score.TESTS==['full','previous','graph1070/visible','graph1070/basic',
                         'graph1070/anchor','graph1070/shuffled']
    def row(value):
        return dict(gain=value,omissions=[value]*3,
                    absolute={n:{'97.5':[value,value+.03]} for n in ('16384','65536')})
    sites = list(score.prior.SITES)
    records = {s:{key:row(.01 if i in (0,2) else -.01) for key in score.TESTS}
               for i,s in enumerate(sites)}
    assert not score.verdict(records)['qualifies']
    records[sites[1]] = {k:row(.01) for k in score.TESTS}
    assert score.verdict(records)['attribution']['qualifies']
    records[sites[1]]['graph1070/visible']['omissions'][1] = -.01
    assert score.verdict(records)['qualifies'] and not score.verdict(records)['attribution']['qualifies']
    records[sites[-1]]['previous'] = row(-.1)
    assert not score.verdict(records)['qualifies']


def test_graph_loss_bank_keeps_all_control_pairs_without_nominee_mixtures():
    y = np.random.default_rng(1070).random((20,6))
    p = np.zeros((10,*y.shape))
    p[0] = y
    p[1] = 1.
    labels,v = score.screen.losses(p,y,score.fit.NAMES)
    assert len(labels)==118 and abs(v[0])<1.e-14
    assert not any('graph1070+' in name for name in labels[1:])
    for w,key in [(.25,'25:'),(.5,''),(.75,'75:')]:
        k = labels.index(key+'graph1070/visible+graph1070/basic')
        np.testing.assert_allclose(v[k],np.mean((y-w)**2))
