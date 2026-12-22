from unittest.mock import patch

import numpy as np
from scipy.stats import nbinom, poisson

from vhcell import systems_polysomes as model


def test_scalar_conditional_gaussian_agreement_even_with_missing_clocks():
    y = np.array([[.4, .1, np.nan], [np.nan, -.3, np.nan], [-.3, .7, np.nan]])
    noise = np.array([[.1,.2,0],[0,.2,0],[.2,.3,0]])
    prediction, weights = model.latent(y, noise, single=True)
    t = np.array([30,60,90])
    assert weights.tolist() == [1.]
    for j in range(3):
        keep = np.isfinite(y[:,j])
        k = .16**2 * np.exp(-abs(t[keep,None]-t[None,keep])/90)
        z = .16**2 * np.exp(-abs(40-t[keep])/90)
        expected = z @ np.linalg.inv(k+np.diag(noise[keep,j])) @ y[keep,j]
        np.testing.assert_allclose(prediction[j],expected,atol=1e-14)
    zero_noise = np.ones_like(y)
    empty = np.full_like(y,np.nan)
    pred, distribution = model.latent(empty, zero_noise)
    assert np.all(pred == 0) and np.isclose(distribution.sum(),1)


def test_likelihood_and_conditional_mean_with_all_clock_masks():
    y = np.array([[np.nan,.5], [np.nan, np.nan], [np.nan,np.nan]])
    s = np.full_like(y,.025)
    pred, weights = model.latent(y,s)
    var = np.array([0]+[v**2 for v in (.04,.16,.64,2.) for _ in range(2)])
    tau = np.array([1.]+[20.,90.]*4)
    h = np.exp(-.5*.25/(var+.025))/np.sqrt(var+.025)
    w = np.ones(9)/9
    for _ in range(80):
        w = (w*h/(w@h) + 1)/10
    expected = (w*h) @ (.5*var*np.exp(-10/tau)/(var+.025)) / (w@h)
    np.testing.assert_allclose(weights,w)
    np.testing.assert_allclose(pred,[0,expected],atol=1e-13)


def test_multiribosome_probabilities_and_direction():
    x = np.array([-3,-1,0,1.5,3])
    load = np.array([.25,.1,1,6,30])
    for shape in [1,2,5,np.inf]:
        for threshold in (1,2,3):
            def logp(lam):
                dist=poisson(lam) if np.isinf(shape) else nbinom(shape,shape/(shape+lam))
                return np.log2(dist.sf(threshold-1))
            pred = model.convert(x,load,shape,threshold)
            np.testing.assert_allclose(pred,logp(load*2**(x/2))-logp(load*2**(-x/2)),atol=2e-12)
            np.testing.assert_allclose(pred,-model.convert(-x,load,shape,threshold))
            assert np.array_equal(np.sign(pred),np.sign(x))


def test_interpolation_hold_median_and_noise():
    profiles = np.array([[1,np.nan,2,np.nan],[0,2,np.nan,np.nan],[3,4,0,np.nan]])
    np.testing.assert_allclose(model.linear(profiles),[2/3,2,5/3,np.nan])
    obs=np.array([[[1,1,np.nan],[1,1,np.nan],[1,1,np.nan]],
                  [[1,np.nan,np.nan],[1,np.nan,np.nan],[1,np.nan,np.nan]]],float)
    mean, noise = model.noise_model(obs,np.ones(3))
    assert np.isnan(mean[:,2]).all()
    np.testing.assert_allclose(noise[:,0],noise[:,1]*4/7/2)
    assert np.isfinite(noise).all()


def test_training_excludes_all_rows_of_same_gene():
    class Fake:
        def fit(self,x,y):
            self.training=set(x[:,0])
            return self
        def predict(self,x):
            assert not self.training.intersection(x[:,0])
            return np.zeros((len(x),2))

    x=np.arange(80).reshape(1,-1,1).repeat(2,axis=0)
    y=np.ones((2,3,80))
    y[:,:,4]=np.nan
    pred=model.crossfit(x,y,Fake)
    assert np.isnan(pred[4]) and np.all(pred[np.isfinite(pred)]==0)


def test_full_field_is_deterministic_with_no_receiving_inputs():
    rng=np.random.default_rng(42)
    n=180
    source={}
    for key in ["rna","footprint"]:
        raw=rng.lognormal(size=(2,2,3,n))
        raw[:,:,:,0]=np.nan
        source["tpm_"+key]=raw
        source[key+"_by_rep"]=np.log2(raw[:,1]/raw[:,0])
    source["te_by_rep"]=source["footprint_by_rep"]-source["rna_by_rep"]
    source["te"]=source["te_by_rep"].mean(0)
    source["author_te"]=source["te"].copy()
    with patch.object(model,"crossfit",return_value=np.zeros(n)):
        field, aux=model.forecasts(source,np.arange(300,300+n))
    assert list(field)[0]=="occupancy"
    assert set(field)>={"zero","direct","shuffle_loading","poisson","interpolate_te","strict_te"}
    assert field["occupancy"][0]==0 and aux["support"].sum()==n-1
    assert np.isfinite(np.array(list(field.values()))).all()
    assert np.isclose(np.median(field["occupancy"][1:]),0)


def test_isoform_and_gene_collisions_fall_back():
    from scripts.systems_polysomes_issue import lengths
    seq = [">sp|Q1|X", "AAA", ">sp|Q2|X", "AAAAA", ">sp|Q3|X", "AA", ">sp|Q4|X", "AAAAAA"]
    catalog = [dict(symbol=gene, uniprot_ids=accessions, status="Approved", locus_group="protein-coding gene")
               for gene,accessions in zip("ABCDEF",["Q1","Q2","Q4","Q4","Q3|Q9",""])]
    result, known = lengths(seq,catalog,np.array(list("ABCDEF")))
    np.testing.assert_equal(known,[True,True,False,False,False,False])
    np.testing.assert_equal(result,[3,5,4,4,4,4])
