"""Numerical checks of reference-only minimax calibration and paired exclusion."""
import numpy as np
from scripts import systems_protein_regret_fit as fit


def test_solve_vs_dense_normal_equations():
    rng=np.random.default_rng(855)
    x=rng.normal(size=(6,51,5))
    g=(x.transpose(0,2,1)@x)/51
    d=np.array([.01,.02,.03,.04])
    b,w=fit.solve(g,d,False)
    design=[]
    for i,block in enumerate(x):
        row=np.zeros((51,28))
        row[:,:4]=block[:,:4]
        row[:,4+4*i:8+4*i]=block[:,:4]
        design.append(row)
    design=np.vstack(design)/np.sqrt(306)
    target=x[:,:,-1].ravel()/np.sqrt(306)
    system=design.T@design+np.diag(np.r_[d,np.tile(d*16/6,6)])
    expected=np.linalg.solve(system,design.T@target)
    np.testing.assert_allclose(b,expected[:4],rtol=0.,atol=1.e-12)
    np.testing.assert_allclose(w-b,expected[4:].reshape(6,4),rtol=0.,atol=1.e-12)


def test_dual_with_nonuniform_solution():
    # Three cohorts prefer zero correction. The fourth needs slope two.
    x=np.array([1.,-1.,1.,-1.])
    g=[]
    for slope in (0.,0.,0.,2.):
        a=np.column_stack([x,x*slope])
        g.append(np.repeat(((a.T@a)/4)[None],6,axis=0))
    coeff,info=fit.minimax(np.stack(g),np.zeros(4),np.array([.01]),robust=True,shared=True)
    np.testing.assert_allclose(coeff,1.,rtol=0.,atol=1.e-7)
    assert info['gap']<1.e-9 and info['dual'][-1]>.5
    other,_=fit.minimax(np.stack(g),np.zeros(4),np.array([.01]),robust=False,shared=True)
    assert abs(other.mean()-.5/1.01)<1.e-10


def test_marker_oracle_direct_quartiles():
    rng=np.random.default_rng(847)
    e=rng.normal(size=(6,18,64))
    g=(e@e.transpose(0,2,1))/64.
    rows=list(e.transpose(1,0,2))
    candidates=rows+[a*w+b*(1-w) for i,a in enumerate(rows) for b in rows[i+1:] for w in (.25,.5,.75)]
    np.testing.assert_allclose(fit.oracle(g),np.mean(np.stack(candidates)**2,axis=2).min(0))


def test_held_pair_exclusion_and_local_controls():
    rng=np.random.default_rng(42)
    labs={}
    for site in 'ABCDEF':
        def g(k):
            a=rng.normal(size=(6,105,k))
            return a.transpose(0,2,1)@a/105.
        labs[site]=(g(81),g(81),g(18))
    w,proof=fit.train(labs,('C','E'))
    masked={k:(tuple(np.full_like(x,np.nan) for x in v) if k in 'CE' else v) for k,v in labs.items()}
    alt,_=fit.train(masked,('C','E'))
    np.testing.assert_array_equal(w,alt)
    assert proof['training']==list('ABDF')
    final=fit.personalize(w,labs['C'])
    assert final.shape==(8,6,80)
    np.testing.assert_array_equal(final[1],np.repeat(final[1,:1],6,axis=0))
    assert not final[2,:,18:].any()
    assert not final[3,:,68:].any()
    assert not final[3,:,26:68:10].any()
    assert np.max(abs(final[-1]-final[-2]))>1.e-5
    assert np.max(abs(final[-1]-final[4]))>1.e-5
    changed=fit.personalize(w,(labs['C'][0],labs['C'][0],labs['C'][2]))
    np.testing.assert_array_equal(changed[-1],changed[-2])
