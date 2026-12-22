from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def test_retained_mask_uses_train_bounds_and_lexical_gene_ties():
    from competitive_population_sparse import retain
    x=np.array([[.7,.7,.7,.7],[.1,.25,.2,.4]])
    masks=retain(x,["Z","B","A","W"],(.5,.5))
    np.testing.assert_equal(masks["unit"],[[False,True,True,False],[False,True,False,True]])
    assert np.all(masks["half"].sum(1)==1) and masks["double"].all()


def test_gate_requires_precision_and_composite_and_retains_prior_on_failure():
    from competitive_population_sparse import gate
    scores={k:dict(precision=p,aggregate=a) for k,p,a in (
        ("original",.25,.3),("null",0,.4),("half",.45,.2),("unit",.24,.4),("double",.25,.4))}
    assert gate(scores) is None
    scores["unit"]["precision"]=.35
    assert gate(scores)=="unit"


def test_mixed_cell_coordinates_match_each_parent_rank_statistic():
    from competitive_luan_de import real_mwu
    controls=np.array([[0,0,1,2,4],[0,1,1,2,3]],np.float32)
    unchanged=controls[:,[0,2,4]];shifted=unchanged*np.array([[.5],[2]],np.float32)
    keep=np.array([True,False])
    groups=np.array([0]*5+[1]*3,np.int32)
    def p(cells):return real_mwu(np.hstack([controls,cells]),groups)[0]
    mixed=np.where(keep[:,None],shifted,unchanged)
    np.testing.assert_equal(p(mixed),np.where(keep,p(shifted),p(unchanged)))
