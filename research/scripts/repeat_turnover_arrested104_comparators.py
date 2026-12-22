"""Issue equal-input conventional and published comparators for the two-lab protein study."""
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np

from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz
from repeat_turnover_arrested104_inputs import verify_unopened


ENGINES=('kumo_small','kumo_medium','kumo_large','tabicl','tabdpt')
CONTROLS=('ridge','neighbors','trees','hist','xgboost','catboost','lightgbm')


def prepare(study,previous):
    verify_unopened(previous)
    declared=json.loads((study/'source_issuance.json').read_text())
    source=study/'repro';source.mkdir(exist_ok=True)
    for name in ('repeat_turnover_sparse_predict.py','repeat_kumo_regression.py','repeat_tabicl_regression.py'):
        dst=source/name
        if not dst.exists():shutil.copyfile(previous/'repro'/name,dst)
        if digest(dst)!=digest(previous/'repro'/name):raise ValueError('Different original model')
    local=study/'originals';local.mkdir(exist_ok=True);cases={}
    for site,spec in declared['sites'].items():
        for design,case in spec['cases'].items():
            label=site+'_'+design;orig=study/'packets'/(label+'.npz');dest=local/(label+'_packet.npz')
            if not dest.exists():os.link(orig,dest)
            if digest(dest)!=case['packet']:raise ValueError('Different masked physical input')
            save_json(dest.with_suffix('.json'),dict(packet=case['packet'],registration=declared['registration'],family='104',
                 engines=list(ENGINES),held_protein_outcomes=0))
            cases[label]=case['packet']
    if len(cases)!=12:raise ValueError('Six receiving designs in each of two laboratories are required')
    save_json(local/'source_packets.json',dict(families={'104':study.name},cases=cases,engines=list(ENGINES),
             conventional=list(CONTROLS),numerical_source=digest(study/'source_issuance.json'),unopened=True))


def conventional(study,label):
    from catboost import CatBoostRegressor
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor
    from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    registry=json.loads((study/'originals/source_packets.json').read_text())
    packet=study/'packets'/(label+'.npz')
    if digest(packet)!=registry['cases'][label]:raise ValueError('Governed model inputs changed')
    with np.load(packet) as b:
        x,y,q,ids,train=[b[k] for k in ('x','y','q','ids','train_ids')]
    controls={
        'ridge':make_pipeline(StandardScaler(),Ridge(alpha=10)),
        'neighbors':make_pipeline(StandardScaler(),KNeighborsRegressor(n_neighbors=15,weights='distance',n_jobs=1)),
        'trees':ExtraTreesRegressor(n_estimators=128,min_samples_leaf=8,max_features=.8,random_state=42,n_jobs=1),
        'hist':HistGradientBoostingRegressor(loss='absolute_error',max_iter=100,max_leaf_nodes=15,min_samples_leaf=20,l2_regularization=1.,random_state=42),
        'xgboost':XGBRegressor(n_estimators=180,max_depth=4,learning_rate=.04,n_jobs=1,random_state=426),
        'catboost':CatBoostRegressor(iterations=220,depth=5,learning_rate=.04,loss_function='MAE',thread_count=1,
                                    verbose=False,allow_writing_files=False,random_seed=426),
        'lightgbm':LGBMRegressor(objective='regression_l1',n_estimators=180,num_leaves=19,learning_rate=.04,
                                   n_jobs=1,verbosity=-1,random_state=426),
    }
    if tuple(controls)!=CONTROLS:raise ValueError('Conventional roster changed')
    values=np.column_stack([np.asarray(model.fit(x,y).predict(q)).reshape(-1) for model in controls.values()])
    if values.shape!=(len(q),7) or not np.isfinite(values).all():raise ValueError('Incomplete conventional predictions')
    destination=study/'originals/public'/(label+'_conventional.npz')
    save_npz(destination,dict(ids=ids,train_ids=train,names=np.array(list(controls)),values=values))
    save_json(destination.with_suffix('.json'),dict(output=digest(destination),packet=digest(packet),source=digest(Path(__file__)),
        held_outcomes_read=0,rows=len(q),training=len(y),names=list(controls)))


if __name__=='__main__':
    action,first,second=sys.argv[1:4]
    if action=='prepare':prepare(Path(first),Path(second))
    elif action=='conventional':conventional(Path(first),second)
    else:raise ValueError(action)
