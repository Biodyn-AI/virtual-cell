import gzip
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from neural_transfer_v2_h9_observe import design_mapping


def test_negative_guide_has_no_ensembl_target(tmp_path):
    guide_file=tmp_path/'design.tsv.gz'
    with gzip.open(guide_file,'wt') as fh:
        fh.write('guide_id,type,intended_target_name,targeting\n'
                 'a,targeting,ENSA,TRUE\n'
                 'b,non-targeting,ENSZ,FALSE\n'
                 'c,positive control,ENSP,TRUE\n')
    guide,excluded=design_mapping(guide_file,['ENSA','ENSZ','ENSP'],['A','Z','P'])
    assert guide=={'a':'A','b':'non-targeting','c':None}
    assert excluded=={'A','P'}


def test_source_matrix_normalization_matches_independent_sparse_calculation(tmp_path):
    import hashlib
    import json
    import h5py
    import numpy as np
    from neural_transfer_v2_h9_observe import observe
    from neural_transfer_v2_h9_audit import audit
    matrix=tmp_path/'chahrour-counts.h5'
    cells=['cell-a-1','cell-b-1','cell-c-2','cell-d-2']
    # D is itself targeted, so it must leave the readout but contribute to depth.
    ids=['EA','EB','ED'];genes=['A','B','D']
    with h5py.File(matrix,'w') as h:
        x=h.create_group('matrix');f=x.create_group('features')
        dtype=h5py.string_dtype()
        for k,v in [('id',ids),('name',genes),('feature_type',['Gene Expression']*3)]:
            f.create_dataset(k,data=v,dtype=dtype)
        x.create_dataset('barcodes',data=cells,dtype=dtype)
        x['indptr']=np.array([0,2,4,5,6]);x['data']=np.array([1,9,2,3,4,5]);x['indices']=np.array([0,2,0,1,1,0])
    guide=tmp_path/'chahrour-guide-design.tsv.gz'
    with gzip.open(guide,'wt') as f:
        f.write('guide_id,type,intended_target_name,targeting\nnt,non-targeting,EA,FALSE\nd,targeting,ED,TRUE\n')
    np.savez(tmp_path/'chahrour-cell-labels.npz',barcodes=cells,cluster=['2','4','6','0'])
    np.save(tmp_path/'chahrour-reported-depth.npy',[10,5,4,5])
    np.savez(tmp_path/'calls.npz',barcodes=cells,guides=['d','nt','d','nt'],values=np.ones(4))
    np.savez(tmp_path/'bank.npz',targets=['D'],genes=genes)
    meta={'file_size':matrix.stat().st_size,'md5sum':hashlib.md5(matrix.read_bytes()).hexdigest()}
    (tmp_path/'IGVFFI6916RLYF.json').write_text(json.dumps(meta))
    observe(tmp_path,tmp_path/'calls.npz',tmp_path/'bank.npz',tmp_path/'obs.npz',tmp_path/'qc.json')
    with np.load(tmp_path/'obs.npz') as d:
        assert d['genes'].tolist()==['A','B']
        assert d['counts'].tolist()==[[1,1],[1,0]]
        np.testing.assert_allclose(d['means'][0,0],[np.log1p(5391.2),0])
    assert audit(tmp_path,tmp_path/'calls.npz',tmp_path/'obs.npz')['verified_counts']
