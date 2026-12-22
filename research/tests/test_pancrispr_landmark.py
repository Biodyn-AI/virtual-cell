import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from pancrispr_landmark import gene_ids, sparse_ridge, group_folds
from pancrispr_goloco import forest_predictions


def test_gene_axis_keeps_numeric_identifiers_for_renamed_symbols():
    assert gene_ids(['OLD1 (42)','NEW2 (314)']).tolist()==['42','314']
    with pytest.raises(ValueError):gene_ids(['A (1)','B (1)'])


def test_sparse_ridge_respects_target_specific_pilot_order():
    rng=np.random.default_rng(42); x=rng.normal(size=(90,5)); y=np.column_stack([x[:,3]-2*x[:,1],x[:,0]])
    p=sparse_ridge(x,y,x,np.array([[1,3],[0,2]]),.00001)
    np.testing.assert_allclose(p,y,atol=.0002)


def test_tissue_folds_keep_whole_tissues_together():
    t=np.array(['a']*8+['b']*5+['c']*2+['d','e']);f=group_folds(t)
    assert all(len(set(f[t==k]))==1 for k in set(t));assert len(set(f))==5


def test_forest_traversal_uses_authors_branch_boundary():
    x=np.array([[.4],[.5],[.6]],dtype='f4');left=np.array([1,-1,-1]);right=np.array([2,-1,-1]);feature=np.array([0,-2,-2]);cut=np.array([.5,-2,-2]);val=np.array([0.,-1.,2.]);roots=np.array([0])
    np.testing.assert_array_equal(forest_predictions(x,left,right,feature,cut,val,roots),[-1.,-1.,2.])


def test_variable_length_published_features_do_not_use_padding_as_a_gene():
    rng=np.random.default_rng(128);x=rng.normal(size=(90,4));y=np.column_stack([x[:,1],x[:,0]+x[:,2]])
    out=sparse_ridge(x,y,x,np.array([[1,-1],[0,2]]),.00001)
    np.testing.assert_allclose(out,y,atol=.0002)


def test_library_shift_preserves_missing_query_features_and_requires_actual_pairs():
    from pancrispr_matched_library import matched_delta, shift_input
    old=np.array([[0,1],[1,1],[2,1.]],float);new=np.array([[2,np.nan],[3,np.nan],[4,2.]])
    shift,keep=matched_delta(old,new);np.testing.assert_equal(keep,[True,False]);assert shift[0]==2 and shift[1]==0
    np.testing.assert_equal(shift_input(np.array([[6.,1.]]),np.array([[True,False]]),shift),[[4.,1.]])


def test_selective_pilot_reader_only_returns_whitelisted_gene_rows(tmp_path):
    from pancrispr_physical_replication import selected_rows
    p=tmp_path/'scores.csv';p.write_text('gene,X,Y\ng0,4,9\ng1,ignore,never\ng2,3,7\n')
    np.testing.assert_array_equal(selected_rows(p,['Y','X'],['g2','g0']),[[7,9],[3,4]])
