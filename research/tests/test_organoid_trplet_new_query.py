from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from organoid_trplet_new_query import make_queries


def test_new_rna_queries_preserve_fitted_feature_order_and_log_scale():
    old=dict(features=np.array(['B','A']),q=np.array([[4.,7.],[5.,8.]]),query_ids=np.array(['d1','d2']))
    new=dict(genes=np.array(['A','B','C']),tpm=np.array([[3.,7.,100.],[7.,1.,200.]]),ids=np.array(['n1','n2']))
    ids,q=make_queries(old,new)
    np.testing.assert_array_equal(q,[[3,2],[1,3],[4,7],[5,8]])
    assert list(ids)==['n1','n2','d1','d2']
    with pytest.raises(ValueError):
        make_queries(old,dict(new,ids=['d1','n2']))


def test_changed_query_cannot_reuse_source_compatible_chunk_directory(tmp_path):
    import json
    from organoid_trplet import digest
    from organoid_trplet_new_query import prepare
    h=tmp_path/'historical';h.mkdir();out=tmp_path/'frozen'
    np.savez(h/'train.npz',features=['A','B'],q=[[1.,3.],[2.,4.]],query_ids=['old1','old2'],
             x=[[2.,17.],[4.,29.]],lines=['old1','old2'])
    (h/'coverage.json').write_text(json.dumps(dict(train_sha256=digest(h/'train.npz'))))
    q=tmp_path/'new.npz'
    np.savez(q,tpm=[[15.,31.]],genes=['B','A'],ids=['new'])
    prepare(h,q,out);prepare(h,q,out)
    with np.load(out/'train_for_new_queries.npz') as b:
        np.testing.assert_array_equal(b['q'][0],[5.,4.])
        np.testing.assert_array_equal(b['x'],[[2.,17.],[4.,29.]])
    np.savez(q,tpm=[[15.,63.]],genes=['B','A'],ids=['new'])
    with pytest.raises(ValueError):
        prepare(h,q,out)
