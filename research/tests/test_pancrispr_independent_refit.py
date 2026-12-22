import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from pancrispr_independent_refit import PARAMS, fit_one, panel, seed


def test_refit_matches_direct_estimator_with_observed_labels_and_nonpadded_columns():
    r=np.random.default_rng(16); x=r.normal(size=(100,5)); y=x[:,2]+2*x[:,3]; y[::11]=np.nan
    query=r.normal(size=(7,5)); observed=np.isfinite(y); params={**PARAMS,'n_estimators':8}
    got=fit_one(x,y,query,[3,2,-1,-1],'108',params)
    ref=RandomForestRegressor(**params,random_state=seed('108'),oob_score=False,n_jobs=1)
    ref.fit(x[observed][:,[3,2]],y[observed]); np.testing.assert_array_equal(got,ref.predict(query[:,[3,2]]).astype('f4'))
    # OOB diagnostics do not alter any predicted tree value.
    ref.set_params(oob_score=True,n_estimators=96); ref.fit(x[observed][:,[3,2]],y[observed])
    np.testing.assert_array_equal(fit_one(x,y,query,[3,2,-1],'108'),ref.predict(query[:,[3,2]]).astype('f4'))


def test_digest_panel_and_seeds_are_independent_of_order():
    ids=[str(i) for i in range(520)]
    assert len(set(panel(ids)))==512
    assert panel(ids)==panel(ids[::-1])
    assert len({seed(i) for i in ids})==len(ids)
