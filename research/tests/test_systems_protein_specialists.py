"""Small checks for 997 cross-marker transfer and exclusion logic."""
import numpy as np
from scripts import systems_protein_specialists as m
from scripts import systems_protein_specialists_score as score


def test_reliability_uses_hidden_block_only_and_respects_ties():
    x = np.tile(np.arange(128)[:,None],(1,5))
    y = np.tile(np.arange(128)[:,None],(1,6))
    y[:,2] = 0
    p = np.full(y.shape,.5)
    z = m.measure(x,y,p)
    assert z.shape==(6,23)
    np.testing.assert_array_equal(z[2,:4],[0,0,1,1])
    np.testing.assert_allclose(z[1,4:9],1-1/128**2)
    np.testing.assert_allclose(z[[0,2],16],[33/31,0])
    np.testing.assert_array_equal(z[:,17:],0)
    np.testing.assert_allclose(m.measure(x,y,np.full(y.shape,.25))[:,15],.75)


def test_scaling_uses_only_training_sites_and_balances_people():
    sites = {str(i):np.full((2+i,6,23),float(i)) for i in range(6)}
    old = m.locations(sites,list('0123'))
    sites['4'] *= 10000
    np.testing.assert_array_equal(old,m.locations(sites,list('0123')))
    np.testing.assert_allclose(old[0],1.5)
    np.testing.assert_allclose(old[1],np.sqrt(1.25))


def test_columns_and_state_assignment():
    rng = np.random.default_rng(42)
    data = rng.random((310,35,6))
    profile = rng.normal(size=(6,23))
    f = m.features(data,profile)
    assert f.shape==(67*8,35,6)
    np.testing.assert_allclose(f.mean(1),0.,atol=2.e-15)
    change = (data[285]-data[m.source.ANCHOR].mean(0))
    u = change*np.roll(6*(data[285]-.5),1,axis=0)
    np.testing.assert_allclose(f[8*(48+6)+7],(u-u.mean(0))/np.sqrt(48))
    ids = {mode:cols for mode,cols,_ in m.selections()}
    assert len(ids)==10 and len(ids['marker'])==48 and len(ids['displaced'])==384
    assert not np.intersect1d(ids['displaced'],np.arange(29*8,48*8)).size


def test_ridge_direct_system():
    rng = np.random.default_rng(527)
    x = rng.normal(size=(4,27,537))
    g = x.transpose(0,2,1)@x
    w = m.fit(g)
    poly = np.concatenate(x/np.sqrt(4*g[:,0,0,None,None]))
    for row,(name,indices,penalty) in zip(w,m.selections(),strict=True):
        np.testing.assert_array_equal(np.delete(row,indices),0.)
        a = poly[:,1+indices]
        b = -poly[:,0]
        np.testing.assert_allclose(a.T@(a@row[indices]-b)+penalty*row[indices],0.,atol=1.e-12)
def test_field_and_no_qualification_on_a_single_site():
    methods = [*m.prior.PUBLIC,*m.prior.CONVENTIONAL]
    methods += ['old'+str(k) for k in range(323-len(methods))]
    labels,_,groups = score.fields(methods+m.NAMES)
    assert len(labels)==166167 and labels[323]=='specialists997'
    assert len(groups['previous'])==156332 and len(groups['public'])==590
    assert len(groups['eligible'])==len(labels)-1-3*332
    assert len(groups['full'])==len(labels)-1
    assert all(323 not in g for g in groups.values())
    def fake(value):
        return dict(gain=value,omissions=[value],absolute={size:{'97.5':[value-.1,value+.1]} for size in (16384,65536)})
    rows = {site:{k:fake(0.) for k in m.REQUIRED} for site in m.prior.SITES}
    for index in (0,1):
        site = m.prior.SITES[index]
        rows[site] = {k:fake(.2) for k in m.REQUIRED}
        assert score.decision(rows)['qualifies']==bool(index)
    rows[m.prior.SITES[2]]['full'] = fake(-.5)
    assert not score.decision(rows)['qualifies']
