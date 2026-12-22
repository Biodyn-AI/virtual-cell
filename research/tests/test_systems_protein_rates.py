import numpy as np
from scipy.integrate import solve_ivp

from vhcell.systems_translation import Clocks
from vhcell import systems_protein_rates as rates


def example(n=30):
    rng = np.random.default_rng(413)
    x = rng.normal(size=n)
    x[0] = np.nan
    common = np.arange(n)%2==0
    values = rng.uniform(.3,.6,n)
    values[~common]=.45
    clocks = Clocks(rng.uniform(3.,100.,n),rng.uniform(30.,1000.,n),
                    rng.uniform(100.,3000.,n),rng.uniform(.5,4.,n))
    masks = dict(finite_rna=np.isfinite(x),modeled=common,span_known=common,rna_measured=common,
                 protein_measured=common,occupancy=common)
    graph = rates.partners([str(i) for i in range(n)],masks['finite_rna'],
                           {str(i):[str(i),str(i+1)] for i in range(1,n-1)})
    return x,clocks,masks,values,rng.uniform(2.,40.,n),rng.uniform(10.,100.,n),graph


def test_graph_partner_weights_and_symmetric_permutation():
    genes = list('ABCDE')
    graph = rates.partners(genes,np.array([1,1,1,1,0],bool),
                            {'a':['A','B'],'b':['B','C','D'],'c':['E','D','Z']})
    expected = np.array([[0,1,0,0,0],[.5,0,.25,.25,0],[0,.5,0,.5,0],[0,.5,.5,0,0],[0,0,0,0,0]])
    np.testing.assert_array_equal(graph.toarray(),expected)
    swapped = rates.shuffle_graph(graph,np.ones(5,bool))
    np.testing.assert_array_equal(swapped.getnnz(1),graph.getnnz(1))
    np.testing.assert_array_equal(swapped.diagonal(),np.zeros(5))
    assert np.array_equal(swapped.toarray()>0,swapped.toarray().T>0)


def test_constant_input_and_independent_differential_solution():
    (_,c,_,q,*_) = example(7)
    z = np.linspace(-1.,1.,7)
    for length in (360.,720.,1440.):
        np.testing.assert_allclose(rates.renew(np.zeros_like(z),c,q,length),1.,atol=2.e-12,rtol=0.)
        # Independently solve the precursor and mature stages to determine the endpoint forcing.
        def first(t,x):
            u,v=np.split(x,2)
            return np.r_[(1-u)/c.delay,np.log(2)*(u-v)/c.rna]
        final=solve_ivp(first,(0.,length),np.zeros(14),method='DOP853',rtol=1.e-10,atol=1.e-12)
        scale=final.y[7:,-1]
        def all_stages(t,x):
            u,v,p=np.split(x,3)
            m=np.exp2(v*z/scale)
            production=m/(1.-q+q*m)
            return np.r_[first(t,x[:14]),np.log(2)*(production-p)/np.sqrt(1440*c.protein)]
        sol=solve_ivp(all_stages,(0.,length),np.r_[np.zeros(14),np.ones(7)],
                      method='DOP853',rtol=1.e-10,atol=1.e-12)
        np.testing.assert_allclose(rates.renew(z,c,q,length),sol.y[14:,-1],atol=1.e-8,rtol=0.)


def test_observation_mass_balance_and_uncertain_background():
    p = np.array([3.,1.,.5])
    mass = np.array([1.,4.,2.])
    np.testing.assert_allclose(rates.observe(p,mass,1.),np.log2(7*p/8))
    np.testing.assert_allclose(rates.observe(p,mass,.5),np.log2(.5+7*p/16))
    np.testing.assert_allclose(rates.observe(8*p,mass,.5),rates.observe(p,mass,.5))
    np.testing.assert_array_equal(rates.observe(p,mass,0.),0.)
    assert abs(np.average(np.exp2(rates.observe(p,mass,.5)),weights=mass)-1.)<1.e-14


def test_full_arms_missingness_and_orthogonal_control():
    inputs = example()
    x,c,masks,q,mass,copies,graph=inputs
    pred=rates.alternatives(*inputs)
    assert list(pred)[-1]=='rates' and all(v[0]==0. and np.isfinite(v).all() for v in pred.values())
    assert len(pred)==10+5+10+2+21+10+1
    valid = masks['finite_rna']
    np.testing.assert_allclose(np.median(pred['rates_median'][valid]),0.,atol=1.e-14)
    np.testing.assert_array_equal(pred['rates_median'][valid],
                                  pred['rates_stock'][valid]-np.median(pred['rates_stock'][valid]))
    np.testing.assert_allclose(pred['rates_offset'][valid],pred['rates_offset'][1])
    np.testing.assert_allclose(pred['rates_mass_rna_1000'],pred['rates_rna_mass_1000'])
    reference = rates.adaptive(np.nan_to_num(x),c,q,mass)
    np.testing.assert_allclose(pred['rates'][valid],reference[valid],atol=1.e-8,rtol=0.)
    finer = rates.alternatives(*inputs,order=192)
    for name,val in pred.items():
        np.testing.assert_allclose(val,finer[name],atol=1.e-7,rtol=0.,err_msg=name)
    x[valid] = 0.
    neutral = rates.alternatives(*inputs)
    for k,v in neutral.items():
        if not k.startswith('rates_constant'):
            np.testing.assert_allclose(v,0.,atol=1.e-12,rtol=0.,err_msg=k)


def test_complex_renewal_on_asynchronous_occupancy_crossings():
    """A minimum switches branches when partner dynamics cross within a duration."""
    x,c,masks,q,_,_,graph=example(480)
    z = 4.*np.nan_to_num(x)
    standard = rates.renew(z,c,q,1440.,graph=graph)
    fine = rates.renew(z,c,q,1440.,192,graph=graph)
    np.testing.assert_allclose(standard,fine,rtol=0.,atol=1.e-7)
