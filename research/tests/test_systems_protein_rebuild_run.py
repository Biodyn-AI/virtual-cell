import numpy as np
import pytest
from scripts import systems_protein_rebuild_run as run


def test_response_guard_rejects_pair_and_nonmember_before_any_access():
    calls=[]
    def reader(site,k):
        calls.append((site,k))
        return np.ones((3,6),dtype=int)
    with pytest.raises(ValueError):
        run.targets(reader,['A'], 'B', 'X')
    assert not calls
    assert run.targets(reader,['A'],'A','X').shape==(3,6)
    assert calls==[('A','X')]


def test_frozen_fields_include_nominee_mixtures():
    names=run.model.roster(run.original())+list(run.model.ADDITIONS)
    allnames,spec,fields=run.fields(names)
    assert len(allnames)==71177 # 218 + 3*218*217/2
    assert len(fields['previous']) == 69230
    assert len(fields['full']) == len(allnames)-1
    assert len(fields['single'])==215 and len(fields['public'])==590
    assert len(fields['regret_full'])==69229
    assert np.all(spec[fields['previous'],1]<215)
    assert names.index('rebuild_marker') not in fields['full']
    assert np.any(spec[fields['full'],1]==215)


def test_row_holds_rival_fixed_for_deterministic_comparison():
    x=np.array([.1,.2,.3])
    rival=np.array([.2,.3,.2])
    plan={d:run.ceiling.counts(3,0,d) for d in run.ceiling.DRAWS}
    row=run.fixed(x,rival,'fixed',plan)
    assert row['gain']==pytest.approx((rival-x).mean())
    np.testing.assert_allclose(row['omissions'], [100*(1-np.delete(x,i).mean()/np.delete(rival,i).mean())
                                                 for i in range(3)],atol=1.e-12,rtol=0.)
    assert row['rank']==1
    assert row['absolute'][16384]['97.5'][0]<0


def test_decision_requires_common_pair_and_no_other_adverse_site():
    def case(p):
        return dict(gain=p,omissions=[p],absolute={n:{'97.5':[p-.5,p+.5]} for n in run.ceiling.DRAWS})
    claims={k:{g:case(1. if i<2 else 0.) for g in ['full','previous','without855']}
            for i,k in enumerate(run.prior.SITES)}
    assert run.decision(claims)['qualifies']
    claims['Immuno']['full']=case(-1.)
    assert not run.decision(claims)['qualifies']
    claims['Immuno']['full']=case(0.)
    claims['Berlin']['previous']['omissions']=[-.01]
    assert not run.decision(claims)['qualifies']
