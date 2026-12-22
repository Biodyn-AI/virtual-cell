from pathlib import Path
import numpy as np
from scipy import sparse
import pytest

from scripts import systems_attenuation as model


def test_graph_orientation_and_last_edge():
    # 0 and 1 are clamps. The reversed edge 5 -> 0 cannot take us to node 5.
    signal = sparse.csr_matrix(([1.,-1.,1.,1.,1.],([2,3,4,0,3],[0,2,3,5,4])),shape=(6,6))
    direct = sparse.csr_matrix(([1.,-1.,-1.,1.],([0,1,1,2],[3,4,1,5])),shape=(4,6))
    a,g = model.distances(signal,direct,[0,1])
    np.testing.assert_array_equal(a,[0,0,1,2,3,-1])
    np.testing.assert_array_equal(g,[3,1,-1,-1])


def test_sign_decomposition_and_derivative():
    y = np.array([-.05,.2,0.,.9,-1.,.2])
    p = np.array([-.1,-.2,.03,.2,0.,.5])
    row = model.decomposition([(y,p)])
    assert row['correct_mass']==pytest.approx(.8/6)
    assert row['wrong_mass']==pytest.approx(.23/6)
    assert row['overshoot']==pytest.approx(.7/6)
    assert row['gain']==pytest.approx(np.mean(abs(y)-abs(y-p)))
    assert row['derivative']==pytest.approx(np.mean(abs(y)-abs(y-1.e-5*p))/1.e-5)
    assert row['sign']==pytest.approx(3/4)
    assert row['chance']==pytest.approx(.5)
    loss = model.decomposition([(y,np.zeros_like(y))])
    assert loss['sign'] is None and loss['scale']==0. and loss['oracle_gain']==0.


def test_balanced_assays_and_weighted_median():
    rng = np.random.default_rng(42)
    for count in range(1,5):
        series = [(rng.normal(size=m),rng.normal(size=m)) for m in range(2,2+count)]
        row = model.decomposition(series)
        for key,direction in [('oracle_gain',1),('reverse_gain',-1),('perfect_gain',0)]:
            curves = [(y,direction*p if direction else np.sign(y)*abs(p)) for y,p in series]
            slopes = np.r_[0.,np.concatenate([y/p for y,p in curves])]
            gains = [np.mean([np.mean(abs(y)-abs(y-s*p)) for y,p in curves]) for s in slopes if s>=0]
            assert row[key]==pytest.approx(max(gains))
    series = [(np.array([-2.]),np.array([3.])),(np.ones(50)*10,np.ones(50))]
    assert model.multiplier(series)==0.
    assert model.multiplier([(np.array([6.,3.]),np.array([1.,1.]))])==3.


def test_alignment_exact_symbols_clocks_and_missingness():
    x = model.align((np.array(['b','a','other']),np.array([30,60]),
                     np.array([[1.,np.nan],[3.,5.],[2.,4.]])),['a','b','c'],[0,30,50,60])
    np.testing.assert_array_equal(x[0],[[3.,5.],[1.,np.nan],[np.nan,np.nan]])
    np.testing.assert_array_equal(x[1],[1,3])
    with pytest.raises(ValueError):
        model.align((['a','a'],[1],np.ones((2,1))),['a'],[1])


def test_balanced_resampling_same_chromosome_draws():
    """
    Two assays with unequal numbers of genes on chromosomes A and B. Use the same
    chromosome draw for every arm and series, retaining assay weights.
    """
    cols = [(np.array([0,1,1]),np.array([[2.,5.],[3.,6.],[6.,5.]])),
            (np.array([0,0,1]),np.array([[1.,0.],[8.,2.],[0.,4.]]))]
    sample = model.draws(cols,2,33)
    rng = np.random.default_rng(631)
    expected = []
    for order in [[0,1],[1],[0],*rng.integers(2,size=(33,2))]:
        averages = [np.concatenate([x[c==h] for h in order]).mean(0) for c,x in cols]
        expected.append(np.mean(averages,axis=0))
    np.testing.assert_allclose(sample,expected)


def test_no_recipient_or_manchester_in_fit():
    for donor,roster in model.RNA_LABS.items():
        check=model.access(Path('/tests/systems'),donor)
        for lab in model.RNA_LABS:
            for series in model.RNA_LABS[lab]:
                folder=model.SOURCE[series]
                path='/tests/systems-'+folder+'/score_only/'+series+'.npz'
                if series in roster:
                    check('open',(path,))
                else:
                    with pytest.raises(PermissionError):
                        check('open',(path,))
        for path in ['/tests/systems-protein-reference/score_only/protein.npz',
                     '/tests/systems-manchester/score_only/E-MTAB-9881.npz',
                     '/tests/systems-egf-reference/score_only/unknown.npz']:
            with pytest.raises(PermissionError):
                check('open',(path,))
    with pytest.raises(ValueError):
        model.access(Path('/tests/systems'),'Manchester')


def test_scale_transfer_uses_one_other_rna_program(monkeypatch):
    genes = 8
    groups = list(model.RNA_LABS)
    observation = {k:(np.ones((genes,1)),np.array([0]))
                   for k in (*model.SOURCE,'matched_rna','matched_protein')}
    # Distinct constant source multipliers expose swapped direction or self-transfer.
    scales = {k:{'direct':i+1.} for i,k in enumerate(groups)}
    arms = {k:dict(rna=np.full((1,genes),v),protein=np.full((1,genes),v))
            for k,v in [('full',.4),('zero',0.)]}
    seen = []
    def check(records,panel,unit,predictors,chrom,contrasts,omissions):
        train = {k[5:]:p for k,p in predictors.items() if k.startswith('from_')}
        if unit in ('protein','matched_rna','matched_protein'):
            assert not train
        else:
            targets = [g for g in groups if unit==g or unit in model.RNA_LABS[g]]
            assert len(targets)==1 and set(train)==set(groups)-set(targets)
            for lab,values in train.items():
                np.testing.assert_array_equal(values,.4*scales[lab]['direct'])
        seen.append(unit)
    monkeypatch.setattr(model,'compare',check)
    model.assess(observation,arms,None,dict(direct=np.ones(genes,bool)),np.array([30]),scales)
    assert len(set(seen))==11
