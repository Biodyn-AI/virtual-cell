from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from f147t_colon_forecast import expression_axis
from f147t_colon_score import rank_metrics,aggregate_guides


def test_expression_alignment_prefers_exact_names_with_unique_one_to_one_aliases():
    a=pd.DataFrame({'Symbol':['A','B','C','D'],'Synonyms':['X','Y','Z','Z'],'dbXrefs':['Ensembl:E1','Ensembl:E2','Ensembl:E3','Ensembl:E4']})
    ix,method=expression_axis(['A','B','Z','D2'],['A','B2','C2','D2'],['E1','E2','E3','E4'],a)
    np.testing.assert_array_equal(ix,[0,1,-1,3]);assert method[1]=='gene_id'


def test_rank_metrics_same_direction_and_tied_decile_baseline():
    y=np.arange(1000.)[::-1];p=y.copy();g=np.array([f'G{i}' for i in range(len(y))])
    s=rank_metrics(y,p,g,y)
    assert np.isclose(s['spearman'],1) and s['top100_overlap']==100 and s['top100_bottom_decile_precision']==1
    assert np.isclose(s['mean_within_conventional_decile_spearman'],1)
    c=rank_metrics(y,np.zeros(1000),g,y)
    assert c['spearman']==0 and c['no_ordering']


def test_guide_aggregation_respects_gene_median_before_average_replicates():
    x=np.array([[1.,9.],[3.,5.],[4.,7.],[6.,6.],[8.,8.]])
    symbols=['a','a','a','b','c']
    genes,avg,rep,counts=aggregate_guides(x,symbols,2)
    assert list(genes)==['a'];np.testing.assert_array_equal(rep,[[3.,7.]])
    np.testing.assert_array_equal(avg,[5.]);np.testing.assert_array_equal(counts,[3])


def test_native_assay_logbase_is_deduced_from_matched_replicate_frequencies():
    from f147t_colon_assay import verify_logbase
    freq=np.linspace(.01,2.1,2*3*4*5).reshape(5,2,3,4)
    native=np.log10(freq[:,:,1:,:]/freq[:,:,:1,:])
    assert verify_logbase(freq,native)<1e-14
    with np.testing.assert_raises(ValueError):
        verify_logbase(freq,native+1)
