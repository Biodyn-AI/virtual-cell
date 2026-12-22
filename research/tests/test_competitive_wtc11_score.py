import numpy as np

from competitive_wtc11_score import compare


def test_self_coordinate_is_removed_from_error_correlation_and_identification():
    names=['A','B','C']
    genes=['A','B','C','X','Y','Z']
    observed=np.array([[0.,1.,2.,1.,2.,0.],[2.,0.,2.,2.,1.,0.],[1.,0.,0.,0.,1.,2.]])
    forecast=observed.copy()
    forecast[range(3),range(3)]=100
    evaluated=compare(observed,names,genes,{'joint':forecast,'liu':forecast,'unchanged':forecast*0})
    assert evaluated['scores']['joint']['top1']==3
    assert np.isclose(evaluated['scores']['joint']['mae'],0)
    assert np.isclose(evaluated['scores']['joint']['mean_correlation'],1)


def test_native_tenx_aggregation_matches_dense_reference(tmp_path):
    import h5py
    from scipy.sparse import csr_matrix

    from competitive_wtc11_score import aggregate

    frozen=tmp_path/'frozen';frozen.mkdir()
    np.savez(frozen/'forecasts.npz',genes=['B','A','DUP','MISSING'],targets=['A'])
    cells=[f'bc{i}-1' for i in range(104)]
    # The feature labelled antibody is deliberately large and excluded from cell depth.
    dense=np.tile([7,3,1,0,999],(104,1));dense[52:,:4]=[2,8,1,2]
    mat=csr_matrix(dense)
    matrix_file=tmp_path/'tenx.h5'
    with h5py.File(matrix_file,'w') as f:
        m=f.create_group('matrix');m['shape']=dense.shape[::-1];m['data']=mat.data
        m['indices']=mat.indices;m['indptr']=mat.indptr;m['barcodes']=np.array(cells,dtype='S')
        feat=m.create_group('features');feat['name']=np.array(['A','B','DUP','DUP','Antibody'],dtype='S')
        feat['id']=np.array(['idA','idB','idD1','idD2','ab'],dtype='S')
        feat['feature_type']=np.array(['Gene Expression']*4+['Antibody Capture'],dtype='S')
    assign=tmp_path/'assign.npz';np.savez(assign,barcodes=cells,targets=['NT']*52+['A']*52)
    aggregate(matrix_file,assign,frozen,tmp_path)
    with np.load(tmp_path/'observed.npz') as observed:
        assert observed['genes'].tolist()==['B','A']
        for key,depth in [('h1_depth',53912.),('wtc_depth',12.)]:
            wt=np.log1p(dense[:52,:2]*depth/11).mean(axis=0)
            treated=np.log1p(dense[52:,:2]*depth/13).mean(axis=0)
            assert np.allclose(observed[key],(treated-wt)[::-1])

    # A pre-specified native sensitivity reuses the original GEX denominators on a new scale.
    aggregate(matrix_file,assign,frozen,tmp_path,h1_normalizer=10.)
    with np.load(tmp_path/'observed.npz') as alternate:
        truth=np.log1p(np.array([8,2])*10/13)-np.log1p(np.array([3,7])*10/11)
        np.testing.assert_allclose(alternate['h1_depth'][0],truth)

    ids=tmp_path/'retained.txt'
    ids.write_text('idA\nidB\n')
    aggregate(matrix_file,assign,frozen,tmp_path,processed_feature_ids=ids)
    with np.load(tmp_path/'observed.npz') as processed:
        truth=np.log1p(np.array([8,2])*53912./10)-np.log1p(np.array([3,7])*53912./10)
        np.testing.assert_allclose(processed['h1_depth'][0],truth)


def test_paired_mae_reduction_counts_lower_joint_error_as_win():
    targets=['A','B','C'];genes=['X','Y','Z']
    obs=np.array([[1.,0.,0.],[1.,2.,0.],[0.,0.,3.]])
    forecasts={'joint':obs.copy(),'liu':np.zeros_like(obs)}
    paired=compare(obs,targets,genes,forecasts)['paired_joint']['liu']['mae_reduction']
    assert paired['wins']==3 and paired['ties']==0
    assert paired['mean_difference']>0 and paired['difference_ci95'][0]>0
