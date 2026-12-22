import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fresh_organoid_glioma_score import evaluate, donor_name, pair_advantage


def test_separates_within_culture_ranking_and_across_patient_signal():
    y=np.array([[-6.,-2.,-3.,2.],[-5.,-1.,-4.,1.],[-4.,0.,-5.,0.]])
    results=evaluate(y,y,2)
    assert results['mean_rho']==pytest.approx(1)
    assert results['mean_top_overlap']==2
    assert results['donor_concordance']==1
    assert results['variable_gene_fraction']==1
    unchanged=evaluate(y,np.broadcast_to(y.mean(0),y.shape),2)
    assert unchanged['donor_concordance']==.5
    assert unchanged['variable_gene_fraction']==0


def test_fractional_top_boundary_is_order_independent():
    v=np.array([[0,1,1,1],[0,1,1,1]])
    x=evaluate(v,v,2);z=evaluate(v[:,::-1],v[:,::-1],2)
    assert x['mean_top_overlap']==pytest.approx(1+1/3)
    assert z['mean_top_overlap']==x['mean_top_overlap']


def test_donor_keys_and_paired_comparisons():
    assert donor_name('G523')=='G523'
    assert donor_name(' G523_L ')=='G523'
    assert donor_name('G5231')=='G5231'
    assert donor_name('BT523') is None
    r=pair_advantage([.3,.5],[.2,.3]);assert r['donor_wins']==2
    assert r['mean_difference']==pytest.approx(.15)


def test_screen_comparison_joins_donors_and_genes_before_measuring():
    from fresh_organoid_glioma_score import compare_screens
    donors=np.array(['G2','G1','G4']);genes=np.array(['Q','X','A','M'])
    y=np.array([[-2.,0.,4.,5.],[1.,-1.,2.,3.],[0.,3.,1.,-2.]])
    left=(donors,genes,y);right=(donors[::-1],genes[[2,0,1,3]],y[::-1][:,[2,0,1,3]])
    r=compare_screens(left,right)
    assert r['genes']==4 and r['mean_rho']==pytest.approx(1) and r['donor_concordance']==1


def test_swapping_patient_inputs_destroys_ordering_and_fixed_prior_is_uninformative():
    from fresh_organoid_glioma_score import patient_identity
    y=np.array([[-3.,0.,1.],[2.,-3.,0.],[1.,2.,-3.]])
    matched=patient_identity(y,y)
    assert matched['matched_minus_mean_permutation']>0
    assert matched['p_one_sided']==pytest.approx(1/6)
    assert matched['permutations']==6
    constant=patient_identity(y,np.repeat(y[:1],3,axis=0))
    assert constant['p_one_sided']==1 and abs(constant['matched_minus_mean_permutation'])<1e-14
