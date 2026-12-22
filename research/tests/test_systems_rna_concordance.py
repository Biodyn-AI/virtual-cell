"""Study 717. Synthetic signals only."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import multivariate_normal

from scripts import systems_rna_concordance as c


def panel(n=48):
    rng = np.random.default_rng(551)
    loci = np.arange(n)
    def nuclear(count,t):
        months = np.repeat([0,*t],[2]+[2 if count>1 else 1]*len(t))
        return dict(log2fc=rng.normal(size=(count,n,len(t))),minutes=months,
                    counts=rng.uniform(1,100,size=(count,n,len(months))))
    pol,his = nuclear(4,[20,60]),nuclear(1,[20,40,60,120,240])
    q = dict(log2fc=rng.normal(size=(4,n,7)),variance=rng.uniform(0,.01,size=(4,n,7)),
             mad=rng.uniform(size=(4,n,7)),retained=np.full((4,n),12),
             control_omissions=np.zeros((4,n,7,3)))
    q["log2fc"][:,:,0]=0
    q["log2fc"][2:,::3]=np.nan
    return q,pol,his,2.+loci%9,(loci%4).astype(str),loci%4==0


def test_response_convolution():
    for t in (0.,15.,20.,60.,137.,470.):
        x=c.shape(np.array([t]),True)[0]
        raw=c.shape(np.array([t]),False)[0]
        assert len(raw)==len(x)==12 and np.isfinite(x).all()
        assert np.min(x)>=-1.e-14 and max(x)<=1.
        for j in (0,1,2,5,6,9,10,11):
            k=np.log(2)/(30 if j%2==0 else 150)
            integral=quad(lambda u:k*np.exp(-k*(t-u))*c.shape(np.array([u]),False)[0,j],
                          0.,t,points=[40.,120.])[0]
            assert x[j]==pytest.approx(integral,abs=1.e-12)


def test_likelihood_against_dense_gaussian():
    rng=np.random.default_rng(14)
    x=rng.normal(size=(4,12))
    y=rng.normal(size=4)
    d=rng.normal(size=(4,4))
    cov=d@d.T+np.eye(4)
    q=np.sum(x*np.linalg.solve(cov,x),axis=0)
    z=y@np.linalg.solve(cov,x)
    log,m,s=c.integrate(q[None],z[None],np.array([True]))
    ll=[]
    direct_mean=[]
    direct_second=[]
    for col in x.T:
        for v in (.25**2,1.25**2):
            A=cov+v*np.outer(col,col)
            ll.append(multivariate_normal.pdf(y,cov=A))
            loc=v*col@np.linalg.solve(A,y)
            var=v-v**2*col@np.linalg.solve(A,col)
            direct_mean.append(loc)
            direct_second.append(loc*loc+var)
    np.testing.assert_allclose(np.exp(log),np.mean(ll)/multivariate_normal.pdf(y,cov=cov))
    for given,truth in [(m,direct_mean),(s,direct_second)]:
        expected=(np.asarray(ll)*truth).reshape(12,2).sum(1)/sum(ll)
        np.testing.assert_allclose(given[0],expected,atol=2.e-13)


def test_holdout_em_and_rejections():
    x=np.arange(80.).reshape(16,5)%7.
    train=np.arange(len(x))%2==0
    first=c.learn_prior(x,train)
    x[~train,1] += 1000.
    np.testing.assert_array_equal(first,c.learn_prior(x,train))
    assert np.all(first>0) and sum(first)==pytest.approx(1.)
    with pytest.raises(ValueError):
        c.learn_prior(np.full((16,5),np.nan),train)


def test_time_cut_and_removals():
    args=panel()
    q,pol,his,_,_,held=args
    first=c.fold(*args)
    assert first["rna"].shape==(13,16,held.sum())
    assert not first["rna"][:,:4].any()
    assert np.isfinite(first["sd"]).all() and (first["sd"]>=0).all()
    np.testing.assert_allclose(first["probability"].sum(2),1.,atol=1.e-12)
    pol["log2fc"][:,:,1:]+=5.
    his["log2fc"][:,held,1:]*=-7.
    pol["counts"][:,:,4:] *= 15.
    his["counts"][:,:,3:] *= 2.
    q["log2fc"][:,held,2:]*=-8.
    later=c.fold(*args)
    np.testing.assert_allclose(first["rna"][:,:6],later["rna"][:,:6],atol=1.e-13,rtol=0.)
    np.testing.assert_allclose(first["probability"][0],later["probability"][0],atol=1.e-13,rtol=0.)
    for mode in ("no_introns","no_exons","no_nuclear"):
        before=c.fold(*args)
        if mode=="no_nuclear":
            pol["log2fc"][:,:,:]*=-4.
            his["log2fc"][:,:,:]*=-4.
        else:
            sl=slice(1,None) if mode=="no_introns" else slice(0,1)
            q["log2fc"][sl,:,1:]*=-4.
        after=c.fold(*args)
        j=c.MODES.index(mode)
        np.testing.assert_array_equal(before["rna"][j],after["rna"][j])


def test_support_shuffle_and_null():
    q,pol,his,d,chromosome,held=panel(64)
    valid=np.isfinite(q["log2fc"][:,:,1])
    perm=c.shuffle(chromosome,d,valid)
    np.testing.assert_array_equal(chromosome,chromosome[perm])
    np.testing.assert_array_equal(np.sort(perm),np.arange(len(perm)))
    np.testing.assert_array_equal(valid[1:],valid[1:,perm])
    assert (perm!=np.arange(len(perm))).any()
    q["log2fc"][:,held]=np.nan
    for b in (pol,his):
        b["log2fc"][:,held]=np.nan
    out=c.fold(q,pol,his,d,chromosome,held)
    assert not out["rna"].any()
    assert not out["support"].any()


def test_training_priors_ignore_held_measurements():
    args=panel()
    before=c.fold(*args)
    for packet in args[:3]:
        packet["log2fc"][:,args[-1]]*=7.
    after=c.fold(*args)
    np.testing.assert_array_equal(before["priors"],after["priors"])
    assert np.max(abs(before["rna"]-after["rna"]))>.01
