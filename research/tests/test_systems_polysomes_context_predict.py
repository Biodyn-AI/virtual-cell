import numpy as np
from scipy import sparse
import pytest

from scripts import systems_polysomes_context as study
from scripts import systems_polysomes_shift as old
from scripts.systems_polysomes_staging import centered_change
from vhcell.systems_polysomes_context import split_axis, fit_experts, LEGACY


def case(n=96):
    rng=np.random.default_rng(706)
    chrom=(np.arange(n)%12+1).astype(str)
    groups=split_axis(chrom)
    packet=dict(site=np.array('Trento'),chromosome=chrom,common=np.ones(n,bool),
                features=rng.normal(size=(n,3,6)),levels=rng.normal(size=(n,3,2,2)))
    source=rng.normal(size=(n,13))
    source[:,:2]=rng.integers(0,2,(n,2))
    blocks=dict(source=source,permuted=old.shuffle(source,chrom),
                architecture=rng.normal(size=(n,4)),estradiol=rng.normal(size=(n,5)))
    graph=tuple(sparse.csr_matrix(rng.normal(size=(n,7))) for _ in range(3))
    return packet,groups,blocks,graph


def test_preexisting_algorithm_numerically_identical():
    packet,groups,blocks,graph=case(96)
    train=groups!=0
    labels=centered_change(packet['levels'],train)
    oldfit=old.fold(packet['features'],blocks['source'],blocks['permuted'],labels['y'],train)
    newfit=fit_experts(np.flatnonzero(train),packet['features'][train],
        {k:v[train] for k,v in labels.items()},blocks,graph,'integrated')
    assert set(LEGACY)==set(oldfit)
    for r in range(3):
        values=newfit(np.flatnonzero(~train),packet['features'][~train,r],r)
        for k,v in oldfit.items():
            np.testing.assert_allclose(values['696.'+k],v[:,r],atol=2e-12)


def test_nested_fits_are_blind_to_held_groups_and_unrelated_arrays():
    packet,groups,blocks,graph=case()
    def predict():
        store={}
        for held in ((0,),(0,1),(0,2),(0,3)):
            store[held]=study.predict_split(packet,'common','training',groups,held,
                                              blocks,graph,'integrated')
        return study.combine(packet,'common','training',groups,0,store,blocks,'integrated')

    first=predict()
    packet['levels'][groups==0]=np.nan
    packet['features'][groups==0,1:]*=-999.
    second=predict()
    for name in ('integrated','no_network','convex','linear_stack','696.joint'):
        assert first['values'][name].shape==(24,3)
        np.testing.assert_allclose(first['values'][name][:,0],second['values'][name][:,0],atol=2.e-12)
    np.testing.assert_array_equal(first['indices'],np.flatnonzero(groups==0))
    assert np.isfinite(first['diagnostic']['beta']).all()


def test_inner_center_uses_only_two_groups():
    packet,groups,blocks,graph=case()
    i,x,y=study.inner_targets(packet,'common','training',groups,0)
    for held in (1,2,3):
        allowed=(groups!=0)&(groups!=held)
        expected=centered_change(packet['levels'],allowed)
        np.testing.assert_array_equal(y[groups[i]==held],expected['y'][groups==held])
    np.testing.assert_array_equal(x,packet['features'][i])
    with pytest.raises(ValueError):
        study.combine(packet,'common','training',groups,0,{},blocks,'integrated')


def test_conditional_transform_leaves_train_statistics_unchanged():
    packet,groups,blocks,graph=case()
    a,b=study.scramble(blocks,graph,packet['chromosome'])
    for c in np.unique(packet['chromosome']):
        keep=(packet['chromosome']==c)
        for key in ('estradiol','source','architecture'):
            np.testing.assert_array_equal(np.sort(a[key][keep],axis=0),np.sort(blocks[key][keep],axis=0))
        np.testing.assert_array_equal(a['source'][keep,:2],blocks['source'][keep,:2])
    assert not np.array_equal(a['estradiol'],blocks['estradiol'])
    assert b[0].shape==graph[0].shape


def test_expert_ablations_cannot_access_removed_blocks():
    packet,groups,blocks,graph=case()
    for key in ('architecture','estradiol'):
        pruned={k:v for k,v in blocks.items() if k!=key}
        out=study.predict_split(packet,'common','training',groups,(0,1),pruned,graph,'no_'+key)
        assert np.isfinite(out['values']['direct_tree']).all()
