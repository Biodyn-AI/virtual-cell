from repeat_p27_source import choose_wells, split_well
import numpy as np


def test_new_wells_and_cells_are_disjoint_by_their_physical_identifiers():
    wells={('plate','line'):{'A01','B02','C03'}}
    chosen=choose_wells(wells,102,{'plate':{'A01','B02'}})
    assert len(chosen)==4 and {r['well'] for r in chosen}=={'C03'}
    ids=np.array([f'cell-{j}' for j in range(220)])
    raw=np.column_stack([np.arange(len(ids))]*3).astype(float);raw[:,2]+=1
    old=split_well('A',ids,raw,99)[0]
    new=split_well('A',ids,raw,102,old)
    assert not(set(old)&set(new[0])) and len(new[0])==92


def test_endpoint_targets_total_p21_and_skips_both_p27_and_unassigned_rows():
    import io
    from repeat_p27_endpoints import selected_table
    fp=io.StringIO(',cellline,WellID,condition,Int_Intg_p27_nuc,Int_Intg_p21_nuc,AreaShape_Area_nuc\n1,K,2,control,forbidden,forbidden,1\n2,K,2,control,forbidden,84,7\n')
    np.testing.assert_equal(selected_table(fp,['K/2/2'],'p21'),[12.])
