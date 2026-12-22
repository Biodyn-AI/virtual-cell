import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fitness_transfer_v2_inputs import enzyme_supply, held_tissues
from fitness_transfer_v2 import centered_corr, fit_calibration, apply_calibration, make_features


def test_held_tissues_are_stable_and_whole():
    names = ["lung", "eye", "bone", "lung", "blood", "skin"]
    assert held_tissues(names) == held_tissues(names[::-1])
    assert len(held_tissues(names)) == 2


def test_multi_enzyme_supply_uses_only_complete_reactions():
    import xml.etree.ElementTree as E
    root = E.fromstring('<s xmlns:f="v"><f:geneProduct f:id="ga" f:name="A"/><f:geneProduct f:id="gb" f:name="B"/><f:geneProductAssociation><f:or><f:geneProductRef f:geneProduct="ga"/><f:geneProductRef f:geneProduct="gb"/></f:or></f:geneProductAssociation></s>')
    x=np.array([[3.,0.],[1.,2.]])
    w, mask = enzyme_supply(root, ["A", "B"], x)
    np.testing.assert_allclose(w, [[.75,0],[.25,.5]])
    assert mask.all()


def test_crossfit_calibration_learns_effects_and_preserves_constant_axes():
    rng=np.random.default_rng(2)
    v=rng.normal(size=(48, 8, 2))
    y=0.5*v[:,:,0]+v[:,:,1]
    fit=fit_calibration(v,y,4)
    np.testing.assert_allclose(apply_calibration(v,fit),y,atol=.02)
    assert centered_corr(y,y)==1 or np.isclose(centered_corr(y,y),1)
    assert centered_corr(y,np.zeros_like(y))==0


def test_feature_construction_does_not_use_query_labels():
    rng=np.random.default_rng(3)
    x=rng.normal(size=(16,15)); y=x*.7 + .1
    r=make_features(x[:12],y[:12],x[12:],np.zeros_like(x[:12]),np.zeros_like(x[12:]))
    assert r['latent_ridge'].shape==(4,15) and np.isfinite(r['latent_ridge']).all()
    np.testing.assert_allclose(r['calibrated_local'],y[12:],atol=.23)


def test_tissue_resampling_recenters_for_each_repetition():
    from fitness_transfer_v2_score import scores_and_resamples
    rng=np.random.default_rng(5); real=rng.normal(size=(9,11));pred=rng.normal(size=(9,11))
    tissues=np.array(['a']*3+['b']*2+['c']*4)
    err,corr=scores_and_resamples(real,pred,tissues,np.array([[2,0,1],[0,1,2]]))
    rows=[0,1,2,0,1,2,5,6,7,8]
    np.testing.assert_allclose(err[0],np.abs(real[rows]-pred[rows]).mean())
    np.testing.assert_allclose(corr[0],centered_corr(real[rows],pred[rows]))
