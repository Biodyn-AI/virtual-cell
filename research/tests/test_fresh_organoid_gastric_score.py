import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fresh_organoid_gastric_score import align_screen_blocks, rank_metrics


def test_match_independently_offset_blocks_using_gene_labels():
    genes,values,hits=align_screen_blocks([('A',-.3,True),('B',.2,False),('pseudo_1',0,False)], [('B',.2,.3,.2),('A',-.5,-.4,-.3)])
    assert genes.tolist()==['A','B'];np.testing.assert_equal(values, [[-.3,.2],[-.5,.2],[-.4,.3]])
    assert hits.tolist()==[True,False]
    with pytest.raises(ValueError):align_screen_blocks([('A',-.3,True)], [('A',-.5,-.4,0)])


def test_top_budget_and_rank_direction_from_more_negative_fitness():
    summary=rank_metrics(np.array([-.3,.4,-.2,1.]),np.array([-.4,1,-.3,.5]),np.array([1,0,0,0],bool),2)
    assert summary['top_overlap']==2 and .7<summary['spearman']<1 and summary['defect_auroc']==1
