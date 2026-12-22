from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from organoid_tissue_response_score import contrast_stats, gene_summary

def test_zero_contrast_is_chance_and_shifts_do_not_change_gene_ranking():
    v=contrast_stats(np.array([.5,-.4]),np.array([1e-14,-1e-15]))
    assert v['direction']==.5
    y=np.array([[0.,2.],[1,1],[3,4],[4,2],[5,1],[6,0.]])
    out=gene_summary(y,y+[100,50],np.array(['a','a','a','b','b','b']))
    assert abs(out['median_target_spearman']-1)<1e-10
    assert abs(out['within_tissue_specificity']-1)<1e-10
