from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def test_population_render_preserves_mean_zero_pattern_and_cross_gene_cell_assignment():
    from competitive_population_render import render_target
    controls=np.array([[0.,1.,3.],[2.,0.,4.],[0.,0.,0.]],np.float32)
    means=np.array([1.,4.,.2],np.float32)
    for law in ("empirical","root"):
        cells,empty=render_target(controls,means,law)
        np.testing.assert_allclose(cells.mean(axis=1),means,atol=1e-6)
        np.testing.assert_array_equal(cells[:2]==0,controls[:2]==0)
        assert empty==1 and np.all(cells>=0)


def test_same_target_seed_reuses_whole_control_cells_for_every_gene():
    from competitive_population_render import sample_cells
    a=sample_cells(["A","B"],[8,7],20,"validation")
    b=sample_cells(["B","A"],[7,8],20,"validation")
    np.testing.assert_equal(a[0],b[1])
    assert len(set(a[0]))==8 and len(set(a[1]))==7


def test_empirical_render_changes_mwu_while_mean_remains_fixed():
    from competitive_population_render import render_target
    from competitive_luan_de import real_mwu,constant_mwu
    c=np.array([[0.,0.,0.,1.,1.,2.,3.,5.]],np.float32)
    m=np.array([c.mean()],np.float32)
    y,_=render_target(c,m,"empirical")
    p=real_mwu(np.hstack([c,y]),np.repeat([0,1],8).astype(np.int32))
    assert p[0,0]==1.
    assert constant_mwu(c,m[:,None],[8])[0,0]<1.


def test_rendered_group_rank_statistics_agree_with_native_scipy_with_zero_ties():
    from competitive_population_render import render_target
    from competitive_luan_de import real_mwu
    from scipy.stats import mannwhitneyu
    rng=np.random.default_rng(48)
    controls=rng.poisson(.8,size=(5,120)).astype(np.float32)
    query=controls[:,::3]
    target_means=np.array([.04,.7,.93,1.,0.],np.float32)
    for law in ("empirical","root"):
        cells,_=render_target(query,target_means,law)
        combined=np.hstack([controls,cells])
        labels=np.repeat([0,1],[controls.shape[1],cells.shape[1]]).astype(np.int32)
        fast=real_mwu(combined,labels)[0]
        direct=[mannwhitneyu(x,y,method="asymptotic").pvalue for x,y in zip(cells,controls)]
        # The evaluation release rounds native SciPy operations at float32 precision.
        precise=[mannwhitneyu(x.astype(float),y.astype(float),method="asymptotic").pvalue for x,y in zip(cells,controls)]
        np.testing.assert_allclose(fast,precise,rtol=1e-12,atol=1e-15)
        np.testing.assert_allclose(fast,direct,rtol=2e-6,atol=2e-8)


def test_named_output_has_same_sampled_cells_and_means_as_full_benchmark():
    from competitive_population_joint import materialize
    class TinyControls:
        labels=np.zeros(20,dtype=int)
        def normalized(self,lo,hi,scale):
            reference=(np.arange(60).reshape(3,20)%4).astype(np.float32)
            return reference[lo:hi]
    absolute=np.array([1.5,.4,.1],dtype=np.float32)
    rendered=materialize(TinyControls(),["G1","G2","G3"],"X","test",8,absolute,["G2","G1"])
    assert rendered["cells"].shape==(8,2)
    np.testing.assert_allclose(rendered["cells"].mean(0),[.4,1.5],atol=1e-6)
    assert np.unique(rendered["cells"][:,0]).size>1
    assert rendered["genes"].tolist()==["G2","G1"]
