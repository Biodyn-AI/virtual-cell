from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from organoid_genome_by_patient import summarize, unique_index


def test_gene_means_and_tissue_structure_do_not_count_as_within_tissue_prediction():
    group=np.array(['a','a','a','b','b','b'])
    gene=np.array([1.,10.,20.])
    tissue=np.where(group=='a',-.5,.5)[:,None]
    actual=gene+tissue+np.array([-1,0,1,-1,0,1])[:,None]
    pred=gene+tissue
    score,loss=summarize(actual,pred,group)
    assert score['specificity']>0
    assert score['within_tissue']==0.
    perfect,_=summarize(actual,actual,group)
    assert abs(perfect['within_tissue']-1)<1e-8
    assert abs(np.mean(loss)-score['mae'])<1e-8


def test_only_unambiguous_symbols_are_joined():
    assert unique_index(['A','B','B','C'])=={'A':0,'C':3}
