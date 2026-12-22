"""No labels may enter the public feature builder; only two programs may train."""

import numpy as np
import pytest

from scripts import systems_protein_history_issue as driver


def fixture(seed):
    rng = np.random.default_rng(seed)
    n = 200
    genes = np.array(["g"+str(i) for i in range(n)])
    raw = rng.normal(size=(n,2))
    raw[-1] = np.nan
    axes = dict(genes=genes,minutes=np.array([240,1440]),log2fc=raw,valid=np.isfinite(raw))
    packet = dict(genes=genes,minutes=np.array([1440]),chromosome=np.arange(n)%10,
                  valid=axes["valid"][:,-1],rna=raw[:,-1],names=np.array(driver.ctl.COMPACT),
                  predictions=rng.normal(size=(len(driver.ctl.COMPACT),n)))
    extra = dict(rna_h=np.full(n,4.),protein_h=np.full(n,24.),hrt=np.arange(n)%2==0,
                 bio=rng.normal(size=(n,3)),clock=rng.normal(size=(n,21)))
    return packet,axes,extra


def test_reject_target_label_even_without_actual_data():
    packet,axis,extra = fixture(1)
    for k in ("mask","y","replicates","other"):
        with pytest.raises(ValueError):
            driver.features(dict(packet,**{k:None}),axis,"Boston",**extra)


def test_refit_with_synthetic_donors(monkeypatch):
    labels = []
    features = []
    for seed in range(3):
        packet,axis,extra = fixture(seed)
        features.append(driver.features(packet,axis,"Boston",**extra))
        if seed:
            labels.append(dict(mask=packet["valid"],y=packet["rna"]*.1))
    monkeypatch.setattr(driver.ctl,"_tree",lambda x,y,w,q,*args: np.full(len(q),np.mean(y)))
    estimates,cert = driver.fit(features,labels)
    assert estimates.shape==(len(driver.LABELS),200)
    assert not estimates[:,-1].any() and np.isfinite(estimates).all()
    assert cert["history"]["v"]>=0.
    with pytest.raises(ValueError):
        driver.fit(features,labels+[labels[-1]])


def test_scope_and_fold_exclusion(tmp_path):
    study = tmp_path/"analysis"/"forecast"
    public,allowed = driver.permitted(study,"Boston")
    assert public/"folds/Boston/Turku.npz" in allowed
    assert public/"folds/Boston/EMBL.npz" in allowed
    hook = driver.ctl.guard(study,allowed,set())
    for forbidden in ("score_only/Boston.npz","folds/EMBL/Boston.npz","folds/Turku/EMBL.npz"):
        with pytest.raises(PermissionError):
            hook("open",(str(public/forbidden),))
    for k in ("kerneled.npz","private/EMBL_EV1.xlsx","other/measurements.gz"):
        with pytest.raises(PermissionError):
            hook("open",(str(study.parent/k),))
