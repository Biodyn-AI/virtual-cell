from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from score_ram_single_cell_pulses import rank_bins,well_association


def test_ties_are_half_comparisons_and_low_overlap_is_retained():
    p=np.array([False,False,True,True])
    level=np.array([1.,2.,2.,3.])
    report,_=well_association(p,level,np.zeros(4),0,np.random.default_rng(12))
    assert report['probability']==.875 and report['pairs']==4
    unpaired,_=well_association(p,level,np.array([0,0,1,1]),0,np.random.default_rng(12))
    assert unpaired is None
    assert len(set(rank_bins(np.array([1.,1.,1.,1.]))))==1


def test_within_stratum_permutation_preserves_unequal_sizes_and_enrichment():
    p=np.array([0,1,0,0,1,1],dtype=bool)
    level=np.array([1.,2.,3.,4.,5.,6.])
    report,null=well_association(p,level,np.array([0,0,1,1,1,1]),1000,np.random.default_rng(81))
    assert report['probability']==1. and report['pairs']==5
    assert abs(np.mean(null)-.5)<.025 and np.all((null>=0)&(null<=1))
