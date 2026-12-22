"""Study 699. Physical responses and Gaussian conditioning checked independently."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import softmax

from vhcell.systems_processing import (
    operator, cascade, propagate, basis, posterior, measurements, sensitivity)


def reference(t,knots,values,delay,precursor,rate,a,b):
    def rhs(s,x):
        feed=np.interp(s-delay,knots,values,left=1.)
        slow=a*(s/60)*np.exp(1-s/60)+b*(1-np.exp(-s/60))
        return [precursor*(feed-x[0]),rate*(x[0]-np.exp2(-slow)*x[1])]
    return solve_ivp(rhs,[0.,t[-1]],[1.,1.],t_eval=t,rtol=1.e-10,atol=1.e-12,max_step=.15).y


def test_exact_filters_and_delayed_maturation():
    clock=np.array([0.,10.,20.,40.,60.,120.,240.])
    curves=np.array([[1.,1.2,3.,.85,1.3,1.,1.],[1.,1.,.6,.8,.9,.7,1.]])
    delay=np.array([13.4,32.1])
    rate=np.array([.032,.006])
    pre=.277
    immediate=operator(clock,clock,delay,np.full(2,pre))
    mature=cascade(immediate,operator(clock,clock,delay,rate),pre,rate)
    for i in range(2):
        check=reference(clock,clock,curves[i],delay[i],pre,rate[i],0.,0.)
        np.testing.assert_allclose(immediate[i]@(curves[i]-1.),check[0]-1.,atol=1.e-8)
        np.testing.assert_allclose(mature[i]@(curves[i]-1.),check[1]-1.,atol=1.e-8)


def test_variable_loss_agrees_with_ode_and_preserves_rest():
    clock=np.array([0.,20.,60.,120.,240.,480.])
    t=np.linspace(0.,480.,1921)
    fold=np.array([[1.,2.,.7,1.1,1.6,1.],[1.]*6])
    delay=np.array([2.5,50.])
    rate=np.array([.02,.04])
    loss=np.array([[.4,-.23],[0.,0.]])
    pre=np.log(2.)/2.5
    p,m=propagate(clock,t,fold,delay,pre,rate,loss)
    check=reference(t,clock,fold[0],delay[0],pre,rate[0],*loss[0])
    np.testing.assert_allclose(p[:,0],check[0],atol=1.e-8)
    np.testing.assert_allclose(m[:,0],check[1],atol=3.e-6)
    np.testing.assert_allclose(m[:,1],1.,atol=1.e-12)
    np.testing.assert_allclose(p[:,1],1.,atol=1.e-12)
    assert (p>0).all() and (m>0).all()


def test_augmented_loss_terms_match_dense_joint_likelihood():
    mean=np.array([[0.,.03,-.05]])
    k=np.diag([0.,.5,.75])
    op=np.array([[[0.,1.,0.],[0.,.25,.25],[0.,.2,.7],[0.,.2,.7]]])
    y=np.array([[.3,-.17,.54,np.nan]])
    noise=np.array([np.eye(4)*.03])
    noise[0,1,2]=noise[0,2,1]=.004
    design=np.array([[[0.,0.],[.1,.2],[.4,.15],[.3,.12]]])
    step=np.array([0.,.33,.81])
    got=posterior(mean,k,op,y,noise,step,design)
    h=np.column_stack([op[0,:3],design[0,:3]])
    estimates=[]
    logp=[]
    for s,ps in [(.12,.9),(.8,.1)]:
        for d,pd in [(.08,.85),(.45,.15)]:
            cov=np.diag([0.,0.,0.,.25**2,.18**2])
            cov[:3,:3]=s*s*k+d*d*np.outer(step,step)
            base=np.r_[mean[0],0.,0.]
            v=h@cov@h.T+noise[0,:3,:3]
            diff=y[0,:3]-h@base
            logp.append(np.log(ps*pd)-.5*(np.linalg.slogdet(v)[1]+diff@np.linalg.solve(v,diff)))
            estimates.append(base+cov@h.T@np.linalg.solve(v,diff))
    expected=softmax(logp)@estimates
    np.testing.assert_allclose(got['starts'][0],expected[:3],atol=1.e-12)
    np.testing.assert_allclose(got['loss'][0],expected[3:],atol=1.e-12)
    np.testing.assert_allclose(got['probability'][0],softmax(logp),atol=1.e-12)
    y[:]=np.nan
    got=posterior(mean,k,op,y,noise,step,design)
    np.testing.assert_allclose(got['starts'],mean,atol=1.e-12)
    np.testing.assert_equal(got['loss'],0.)

def test_mixed_positional_coverage_never_counts_total_twice():
    levels=np.zeros((4,4,7))
    levels[3,1]=np.nan
    levels[0,2]=np.nan
    levels[:,0,1:]=np.array([.5,1.3,-.4,.2])[:,None]
    levels[:,1,1:]=np.array([.4,.3,-.1,np.nan])[:,None]
    baseline=np.zeros((*levels.shape,3))
    baseline[:,:,:,0]=-.24
    baseline[:,:,:,2]=.24
    panel=dict(log2fc=levels,variance=np.full_like(levels,.12),control_omissions=baseline,
               retained=np.full((4,4),8),mad=np.full_like(levels,.1))
    y,r,f=measurements(panel,'processing')
    assert y.shape==(4,18) and r.shape==(4,18,18)
    np.testing.assert_equal(f[:2],[[.25,.75],[.5,.75]])
    np.testing.assert_allclose(y[0,[0,6,12]],[.1,-.35,.2])
    np.testing.assert_allclose(y[1,6],.15)
    assert np.isnan(y[1,12:]).all() and np.isnan(y[2,:6]).all()
    np.testing.assert_allclose(r[0,0,1],(2/3)*2*.24**2)
    np.testing.assert_allclose(r[0,0,0],.12+.13**2+.01/8.)
    assert (np.linalg.eigvalsh(r)>0.).all()
    assert np.isnan(measurements(panel,'no_introns')[0][:,6:]).all()
    assert np.isnan(measurements(panel,'no_exons')[0][:,:6]).all()
    assert np.isnan(measurements(panel,'pooled')[0][:,12:]).all()
    assert np.isnan(measurements(panel,'no_rna')[0]).all()


def test_log_removal_design_has_no_intronic_or_nuclear_columns():
    t=np.array([0.,20.,40.,60.,120.,240.,480.])
    rate=np.array([.03,.04])
    b=basis(t)
    assert b.shape==(7,2) and b[3,0]==1.
    h=sensitivity(t,t[1:],rate,'processing')
    assert h.shape==(2,29,2)
    np.testing.assert_equal(h[:,:11],0.)
    np.testing.assert_equal(h[:,17:],0.)
    assert (h[:,11:17]>0).all()
    np.testing.assert_equal(sensitivity(t,t[1:],rate,'no_loss'),0.)

from vhcell.systems_processing import infer
from vhcell.systems_elongation import observe, covariance
from vhcell.systems_setpoint import response, fit
from scipy import sparse


def test_recover_parent_on_absent_rna_and_no_loss_at_unmeasured_genes():
    clock=np.array([0.,20.,40.,60.,120.,240.,480.])
    n=3
    x=sparse.csr_matrix([[.05],[-.08],[0.]])
    rng=np.random.default_rng(42)
    y=rng.normal(size=(n,11))*.25
    r=np.tile(np.eye(11)*.03,(n,1,1))
    mean=np.zeros((n,len(clock)))
    op=observe(clock,np.full((n,2,5),2000.),2000.)
    previous=fit(mean,covariance(clock),op,y,r,x,response(clock,'setpoint'),'setpoint')
    arguments=(clock,mean,previous['shared'],np.arange(3.)*10,np.full(n,.002),.27,op,y,r)
    add=np.full((n,18),np.nan)
    add[2,6:]=.73
    extra=(add,np.tile(np.eye(18)*.04,(n,1,1)),np.tile([.25,.75],(n,1)))
    got=infer(*arguments,extra,'processing',block=2)
    np.testing.assert_allclose(got['starts'][:2],previous['starts'][:2],atol=2.e-12)
    assert np.max(abs(got['starts'][2]-previous['starts'][2]))>.05
    np.testing.assert_equal(got['loss'],0.)
    add[2,:6]=-.34
    fixed=infer(*arguments,extra,'no_loss',block=2)
    changed=infer(*arguments,extra,'processing',block=1)
    np.testing.assert_equal(fixed['loss'],0.)
    assert changed['loss'][2,0]<0.
    for key,v in changed.items():
        np.testing.assert_allclose(v,infer(*arguments,extra,'processing',block=3)[key],atol=1.e-12)
