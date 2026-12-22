"""Eligibility, reselection of historical winners and pass rules for 897."""
import numpy as np
from scripts import systems_growth_susceptibility_score as score


def test_registration():
    labels = [str(i) for i in range(273)]+score.src.NAMES
    names,ix = score.old.mix(labels)
    groups = score.groups(ix)
    assert len(names)==39622 and names[-1]=='susceptibility897'
    assert list(map(len,groups.values()))==[39621,37129,37401,281,36,34717]
    for key,m in [('previous',273),('pre_surface',264)]:
        expected = score.old.mix(labels[:m])[0]
        assert set(np.asarray(names)[groups[key]])==set(expected)
    assert set(ix[groups['controls']].ravel())==set(range(273,281))
    assert all(ix[g].max()<281 for g in groups.values())


def test_prior_minimum_screen():
    rng = np.random.default_rng(535)
    old = score.old
    labels = list('abcdefghi')
    _,ix = old.mix(labels)
    y = rng.normal(size=31)
    p = rng.normal(size=(31,len(labels)))
    w = rng.dirichlet(np.ones(len(y)),10)
    r = np.flatnonzero(ix[:,1]<5)
    early = np.flatnonzero(ix[:,1]<3)
    fields = dict(all=np.arange(len(ix)-1),previous=r,initial=early,singles=np.arange(8))
    points,best,ids = old.evaluate(p,y,w,ix,fields)
    selected = score.reduce_field(ix,ids[:,1:3],5)
    q,b,i = score.replay_minima(p,y,w,ix,fields,selected,r,points[r])
    np.testing.assert_array_equal(ids,i)
    np.testing.assert_allclose(q,points)
    np.testing.assert_allclose(b,best)


def test_rules():
    panels = {site+'_date':dict(groups={k:dict(ci={'0.975':[.01,.3]},worst_deletion=.01)
              for k in ['all','recovery','location897','rotated897','no_noise897','uniform897']})
              for site in ('FF','FG')}
    assert all(score.decide(panels).values())
    panels['FF_date']['groups']['rotated897']['worst_deletion'] = 0.
    panels['FG_date']['groups']['all']['ci']['0.975'][0] = -.01
    decision = score.decide(panels)
    assert not decision['all'] and not decision['attribution']
    assert decision['location897'] and decision['no_noise897']
