import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from predict_pancrispr_refit import prepare_pilot


def test_new_query_restores_explicit_order_and_training_median():
    train=np.array([[0.,2.],[1.,4.],[2.,6.]])
    features=['A','B'];values=np.array([[4.,np.nan]])
    restored=prepare_pilot(train,features,['B','A'],values,minimum_fraction=.5)
    np.testing.assert_equal(restored,[[1.,4.]])
    with pytest.raises(ValueError,match='90%'):prepare_pilot(train,features,['B','A'],values)
    with pytest.raises(ValueError,match='Duplicate'):prepare_pilot(train,features,['B','B'],values)


def test_portable_entry_point_honors_each_original_tree_count_and_output_axis(tmp_path):
    import json
    from sklearn.ensemble import RandomForestRegressor
    from pancrispr_independent_refit import hash_file,seed,PARAMS
    from predict_pancrispr_refit import predict
    rng=np.random.default_rng(42);x=rng.normal(size=(101,2)).astype('f4');y=np.column_stack([x[:,0],x[:,1]**2]);q=x[2:4]
    archive=tmp_path/'head.npz';incoming=tmp_path/'query.npz';output=tmp_path/'forecast.npz'
    np.savez(archive,train=x,genes=['123','456'],features=[[0,-1],[1,-1]],tree_counts=[3,7],y=y,pilot=['1','2'])
    archive.with_suffix('.json').write_text(json.dumps({'training_sha256':hash_file(archive)}))
    np.savez(incoming,ids=['x','z'],pilot=['2','1'],test_pilot=q[:,::-1])
    predict(archive,incoming,output,['456'],1)
    direct=RandomForestRegressor(**{**PARAMS,'n_estimators':7},random_state=seed('456'),n_jobs=1).fit(x[:,1:],y[:,1])
    with np.load(output) as out:
        np.testing.assert_array_equal(out['ids'],['x','z']);np.testing.assert_array_equal(out['genes'],['456'])
        np.testing.assert_array_equal(out['predictions'][:,0],direct.predict(q[:,1:]).astype('f4'))
