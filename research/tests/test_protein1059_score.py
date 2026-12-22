from scripts import protein1059_score as score


def test_only_complete_pairs_may_advance_and_adverse_bounds_veto():
    sites = list(score.prior.SITES)
    def row(value):
        return dict(gain=value,omissions=[value]*3,
                    absolute={n:{'97.5':[value,value+.03]} for n in ('16384','65536')})
    records = {s:{key:row(.01 if s in [sites[0],sites[2]] else -.01) for key in score.TESTS} for s in sites}
    assert not score.verdict(records)['qualifies']
    records[sites[1]] = {k:row(.01) for k in score.TESTS}
    assert score.verdict(records)['attribution']['qualifies']
    records[sites[1]]['context1059/self']['omissions'][1] = -.01
    assert score.verdict(records)['qualifies'] and not score.verdict(records)['attribution']['qualifies']
    records[sites[-1]]['previous'] = row(-.1)
    assert not score.verdict(records)['qualifies']


def test_loss_bank_has_no_mixtures_with_nominee():
    import numpy as np
    y = np.random.default_rng(59).random((20,6))
    p = np.repeat(y[None],10,axis=0)
    p[1:] = 0.
    labels,v = score.screen.losses(p,y,score.fit.NAMES)
    assert len(labels)==118 and abs(v[0])<1.e-14
    np.testing.assert_allclose(v[1:],(y*y).mean())
