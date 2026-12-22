"""Synthetic tests for purged nuisance estimation and robust risk minimization."""
import numpy as np
import pandas as pd
from scipy.optimize import check_grad
from scripts import growth1052 as model
from scripts import growth1052_verify as check


def example():
    return pd.DataFrame([dict(site=s,date=j,line=i,pair=(i+j)%5)
                         for s in ('FF','FG') for i in range(7) for j in range(8)])


def test_purging_and_crossfit_exclude_both_coordinates():
    rows = example()
    x = np.column_stack([np.ones(len(rows)),rows.date,rows.line])
    y = rows.line.to_numpy().reshape(-1,1)*1.
    support = model.balance(rows)
    seen = np.zeros(len(rows),int)
    for a,b in model.episodes(rows):
        for k in ('date','line'):
            assert set(rows[k][a]).isdisjoint(rows[k][b])
        seen[b] += 1
    np.testing.assert_array_equal(seen,1)
    old = model.residualize(rows,x,y,support)
    y[0,0] += 500.
    new = model.residualize(rows,x,y,support)
    np.testing.assert_allclose(old[0]-new[0],-500.)
    same = ((rows.line==0)|(rows.date==0)).to_numpy()
    same[0] = False
    np.testing.assert_array_equal(old[same],new[same])


def test_objective_gradient_independent_stationarity():
    rows = example()
    rng = np.random.default_rng(42)
    x = rng.normal(size=(len(rows),12))
    y = 2*np.sin(x[:,0])+rng.normal(size=len(rows))
    risk = model.risk(rows,x,y,True)
    p = rng.normal(size=x.shape[1])
    assert check_grad(lambda u:risk(u)[0],lambda u:risk(u)[1],p)<1.e-5
    param = model.solve(rows,x,y,True)
    assert np.abs(check.gradient(rows,x,y,param,True)).max()<1.e-6
    assert np.linalg.norm(param-model.solve(rows,x,y,False))>1.e-5


def test_permutation_preserves_means_while_breaking_alignment():
    rng = np.random.default_rng(12)
    packet = dict(query=rng.normal(size=(4,16)),donor=rng.normal(size=(120,15)),
                  indices=rng.integers(0,120,size=(4,5,8)))
    packet['indices'][0,0] = -1
    packet['indices'][2,3,3:] = -1
    q,z,present,permuted = model.features(packet)
    np.testing.assert_array_equal(z[:,:,:5],permuted[:,:,:5])
    assert np.linalg.norm(z[:,:,5:]-permuted[:,:,5:])>0.
    assert not present[0,0] and (z[0,0]==0.).all()
    for a,b in zip((q,z,present,permuted),check.summaries(packet),strict=True):
        np.testing.assert_allclose(a,b,rtol=0.,atol=1.e-10)


def test_reselection_retains_nominee_and_order(monkeypatch,tmp_path):
    previous = check.spec.field
    monkeypatch.setattr(previous,'OUT',tmp_path)
    ref = np.array([4.,5.])
    controls = np.array([[4.1,4.8],[5.3,4.9]])
    p = tmp_path/'s.npz'
    np.savez(p,omissions=['all'],groups=['all','matched'],sampled=ref[:,None],
             gains=np.array([[-.1,.2],[-.2,.1]]),winners=np.array([[1,2],[5,6]]))
    receipt = {'files':{p.name:model.base.digest(p)}}
    best,winners = check.spec.earlier('s',ref,controls,['all'],receipt)
    np.testing.assert_allclose(best[0],[3.9,4.,3.9,4.,4.1])
    np.testing.assert_array_equal(winners[1],[5,117785,5,117783,117785])
