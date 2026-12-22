"""Synthetic gene identity, paired-clock and source-transfer checks for 634."""
from math import log
import numpy as np
import pytest

from scripts.systems_stability import (
    conflicts, replicate, pair_filter, aggregate, combine, compartments, shuffled, design,
)


def test_current_symbol_collision_only_with_a_different_approved_locus():
    rows=[dict(status='Approved',symbol='A',alias_symbol='A|b',prev_symbol='B|OLD'),
          dict(status='Approved',symbol='C',alias_symbol='D',prev_symbol=''),
          dict(status='Entry Withdrawn',symbol='F',alias_symbol='C',prev_symbol='A')]
    assert conflicts(rows,{'A','B','C','D','b'})=={'b':{'A'},'B':{'A'},'D':{'C'}}


def test_align_exact_only_duplicates_and_hours_to_minutes():
    x,excluded=replicate(['X','b','B','D','A'],[('X','2'),('B','NA'),('D','3'),('D','3'),('A','-3')],60.)
    np.testing.assert_array_equal(x,[120.,np.nan,np.nan,np.nan,-180.])
    assert excluded=={'D'}


def test_two_finite_replicates_ratio_and_positive_support():
    x=np.array([[1.,3.],[2.,6.0001],[np.inf,3.],[np.nan,2.],[0.,0.],[-1.,-2.]])
    out,flag=pair_filter(x)
    np.testing.assert_allclose(out,[np.sqrt(3),np.nan,np.nan,np.nan,np.nan,np.nan],equal_nan=True)
    np.testing.assert_array_equal(flag,['ok','discordant','invalid','invalid','invalid','invalid'])


def test_lab_weights_and_threefold_equality_without_imputation():
    a=np.array([[20.,80.,30.],[20.,80.,30.],[20.,80.,30.],
                [20.,240.,30.],[np.nan,np.nan,np.nan],[np.nan,80.,30.],[20.,80.,121.],
                [2.,np.nan,np.nan],[.1,np.nan,np.nan]])
    estimate=aggregate(a)
    np.testing.assert_allclose(estimate['source_median_min'],[20.,80.,30.])
    expected_raw=np.sqrt(np.sqrt(20*80)*30)
    assert estimate['external_raw_min'][0]==pytest.approx(expected_raw)
    assert estimate['external_min'][3]==pytest.approx(240.*3**.25)
    assert estimate['external_min'][5]==pytest.approx(240.)
    assert estimate['external_min'][7]==pytest.approx(24.)
    assert np.isnan(estimate['external_min'][[4,6,8]]).all()
    assert estimate['two_study'][5] and not estimate['two_study'][7]
    assert estimate['span_conflict'][6] and not estimate['span_conflict'][3]


def test_native_precedence_and_no_median_fills():
    np.testing.assert_array_equal(combine([15.,np.nan,np.nan],[300.,40.,np.nan]),[15.,40.,np.nan])


def rate_row(utr,nu=80.,cyto=30.,reliable=(1,1)):
    return [utr,*([str(nu)]*3),*([str(cyto)]*3),*([str(log(2.)/nu)]*3),
            *([str(log(2.)/cyto)]*3),*(['45']*4),*map(str,reliable)]


def test_compartments_require_one_region_one_gene_and_chromosome():
    keys=[f'chr{i}_{i+12}_88_r' for i in range(1,9)]
    rows=[rate_row(k) for k in keys]
    rows[1]=rate_row(keys[1],reliable=(1,0))
    labels=list(zip(keys,'12345567','ABCDFFGH'))
    labels.append((keys[2],'289','UNRESOLVED'))
    rows.append(rows[7])
    estimates,report=compartments(rows,labels,['A','B','C','D','F','G','H'],
                                 ['1','2','3','4','5','11','8'],{'D'})
    np.testing.assert_array_equal(estimates[:2],[[80.,30.],[80.,np.nan]])
    assert np.isnan(estimates[2:]).all()
    assert report['nuclear']==2 and report['cytosolic']==1


def test_conflicting_quantity_cannot_enter_compartments():
    row=rate_row('chr1_88_90_f')
    row[3]='82'
    with pytest.raises(ValueError):
        compartments([row],[(row[0],'g','A')],['A'],['1'],set())


def test_permutation_preserves_joint_missingness_and_stratum():
    m={'modeled':np.array([True,True,True,True,False,False]),
       'pathway_reachable':np.zeros(6,bool),'gpr_reachable':np.zeros(6,bool),
       'rna_half_min':np.array([np.nan]*6),'span_bp':np.ones(6),'basal':np.zeros((6,3))}
    rows=np.array([[1.,5.],[2.,6.],[3.,7.],[4.,8.],[20.,np.nan],[np.nan,np.nan]])
    strata=design(m)
    order=shuffled(rows,strata,634)
    assert sorted(order[:4])==list(range(4)) and list(order[4:])==[4,5]
    np.testing.assert_array_equal(rows[order][:4,1]-rows[order][:4,0],[4.]*4)
    np.testing.assert_array_equal(order,shuffled(rows,strata,634))


def test_published_depth_applies_even_when_deposit_flags_nuclear_reliable():
    keys=['chr1_88_90_f','chr2_88_92_r','chr3_29_45_f']
    rows=[rate_row(k) for k in keys]
    rows[0][16]='29.999'
    rows[1][13]='30'
    rows[2][15]='0'
    labels=[(k,str(i),g) for i,(k,g) in enumerate(zip(keys,'ABC'))]
    x,report=compartments(rows,labels,['A','B','C'],['1','2','3'],set())
    assert np.isnan(x[[0,2]]).all() and np.isfinite(x[1]).all()
    assert report['rows_with_depth']==report['reliable_nuclear_rows']==1
    assert report['flagged_nuclear']==report['flagged_cytosolic']==3
