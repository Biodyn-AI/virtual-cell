"""Issue all uncalibrated 16-hour atlas predictions and original-model masked designs."""
import hashlib
import inspect
import io
import json
from pathlib import Path
import shutil
import sys
import time
import warnings

import numpy as np
from repeat_p21_probability109_issue import checked,stream_packet
from repeat_p21_probability_review import remote
from repeat_turnover_16h_atlas115 import estimate_rates
from repeat_turnover_16h_atlas115_source import GROWING,LABS
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_npz,save_json

ENGINES=('kumo_medium','tabicl','tabdpt')


def historical_design(raw,linear,measured,arrested,excluded=None):
    a=raw.copy();l=linear.copy();exact=measured.copy()
    if excluded is not None:
        a[:,excluded]=np.nan;l[:,excluded]=np.nan
        if LABS[excluded]=='munich':exact[:]=np.nan
    active=[j for j in range(len(GROWING)) if j!=excluded]
    bank,offsets=estimate_rates(a[:,active]);fallback=bank['no_gene_term']
    def fill(x):return np.where(np.isfinite(x),x,fallback)
    def aggregate(x,func):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning);return fill(func(x,axis=1))
    for j,k in enumerate(LABS):bank[k]=fill(a[:,j])
    bank['munich_native16']=fill(exact);bank['arrested_rate']=fill(np.exp(-16*arrested))
    bank['all_lab_median']=aggregate(a,np.nanmedian);bank['growing_mean']=aggregate(a[:,active],np.nanmean)
    bank['growing_median']=aggregate(a[:,active],np.nanmedian);bank['raw_fraction_interpolation']=aggregate(l[:,active],np.nanmedian)
    bank['growing_geometric_mean']=np.exp(aggregate(np.log(np.clip(a[:,active],1e-5,1)),np.nanmean))
    # Arrange a fixed schema in every simulated receiver, retaining source presence
    # flags so an observed value is distinguishable from a historical fallback.
    extra=np.column_stack([a,l,exact,arrested])
    observed=np.isfinite(extra)
    x=np.column_stack([*bank.values(),np.where(observed,extra,0),observed.astype(float)])
    return bank,x,offsets


def conventional(x,y,q):
    from sklearn.ensemble import ExtraTreesRegressor,HistGradientBoostingRegressor,RandomForestRegressor
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.linear_model import HuberRegressor,Ridge
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    controls={'ridge':make_pipeline(StandardScaler(),Ridge(25)),
              'hist':HistGradientBoostingRegressor(loss='absolute_error',max_iter=100,max_leaf_nodes=15,min_samples_leaf=20,l2_regularization=1.,random_state=115),
              'extra_trees':ExtraTreesRegressor(n_estimators=150,min_samples_leaf=8,max_features=.8,n_jobs=1,random_state=115),
              'random_forest':RandomForestRegressor(n_estimators=150,min_samples_leaf=8,max_features=.8,n_jobs=1,random_state=115),
              'neighbors':make_pipeline(StandardScaler(),KNeighborsRegressor(n_neighbors=32,weights='distance',n_jobs=1)),
              'huber':make_pipeline(StandardScaler(),HuberRegressor(alpha=1.,max_iter=800)),
              'kernel_ridge':make_pipeline(StandardScaler(),KernelRidge(alpha=1.,kernel='rbf',gamma=1./x.shape[1]))}
    return {k:model.fit(x,y).predict(q) for k,model in controls.items()}


def run(studies,repo):
    root=studies/'2026-12-08-repeat-protein-16h-transfer';src=root/'atlas.npz';area=root/'originals';area.mkdir(exist_ok=True)
    while not (root/'atlas.json').is_file():time.sleep(6)
    registry=json.loads((root/'atlas.json').read_text());checked(src,registry['project'])
    spec=repo/'docs/repeat_turnover_16h_atlas115_plan.md';checked(spec,registry['registered'])
    with np.load(src) as b:
        ids=b['ids'];pr=b['primary'];raw=b['geometric'];linear=b['linear'];exact=b['munich_measured'];arrested=b['arrested_hourly']
        if tuple(b['labs'])!=LABS:raise ValueError('Different source labs')
    bank,q,offsets=historical_design(raw,linear,exact,arrested)
    parts=[];labels=[];train_ids=[];reference=[]
    training_pool=[]
    for j in range(len(GROWING)):
        past=np.delete(raw[:,:len(GROWING)],j,axis=1)
        training_pool.append(np.flatnonzero(np.isfinite(raw[:,j])&np.isfinite(past).any(1)))
    # The original engines do not accept observation weights. Use equally many
    # distinct historical genes per laboratory to honor equal contributions.
    per_source=min(256,*(len(rows) for rows in training_pool))
    for j,k in enumerate(GROWING):
        y=raw[:,j];valid=training_pool[j]
        ranked=sorted(valid,key=lambda i:hashlib.sha256(('F115/train/'+k+'|'+ids[i]).encode()).digest())[:per_source]
        prior,x,_=historical_design(raw,linear,exact,arrested,j)
        parts.append(x[ranked]);labels.append(y[ranked]);reference.append(prior['nominee'][ranked])
        train_ids.extend(k+'|'+ids[i] for i in ranked)
    x=np.concatenate(parts);y=np.concatenate(labels);pred=np.concatenate(reference)
    if len(set(train_ids))!=len(y) or len(y)!=per_source*len(GROWING) or not np.isfinite(x).all() or not np.isfinite(q).all():raise ValueError('Invalid historical source training')
    learned={};cases={};adapter=studies/'2026-12-07-repeat-tabdpt-gpu/post_reboot/transport/remote_capacity.py'
    worker="import numpy as np,io,sys\n"+inspect.getsource(conventional)+"""
with np.load(io.BytesIO(sys.stdin.buffer.read())) as b:answer=conventional(b['x'],b['y'],b['q'])
s=io.BytesIO();np.savez_compressed(s,**answer);sys.stdout.buffer.write(s.getvalue())
"""
    train_ids=np.array(train_ids)
    for role,labels0 in [('direct',y),('residual',y-pred)]:
        packet=area/(role+'_packet.npz')
        save_npz(packet,dict(x=x,y=labels0,q=q[pr],ids=ids[pr],train_ids=train_ids))
        cases[role]=digest(packet);save_json(packet.with_suffix('.json'),dict(packet=cases[role],registration=digest(spec),family='115',engines=ENGINES,held_protein_outcomes=0))
        file=root/(role+'_conventional.npz');side=file.with_suffix('.json')
        if not side.is_file():
            payload=stream_packet(x=x,y=labels0,q=q);raw_answer=remote(adapter,worker,'conventional',payload)
            with np.load(io.BytesIO(raw_answer)) as b:save_npz(file,{k:b[k] for k in b.files})
            save_json(side,dict(output=digest(file),packet=cases[role],all_ids=len(ids),source=digest(Path(__file__))))
        note=json.loads(side.read_text());checked(file,note['output'])
        if note['packet']!=cases[role]:raise ValueError('Source training design changed')
        with np.load(file) as b:
            for k in b.files:learned[role+'/'+k]=np.clip(b[k]+(bank['nominee'] if role=='residual' else 0),0,1)
    repro=root/'repro';repro.mkdir(exist_ok=True)
    previous=studies/'2026-12-07-repeat-turnover-cambridge-nagoya/repro'
    for name in ('repeat_turnover_sparse_predict.py','repeat_kumo_regression.py','repeat_tabicl_regression.py'):
        if not (repro/name).exists():shutil.copyfile(previous/name,repro/name)
        checked(repro/name,digest(previous/name))
    save_json(area/'source_packets.json',dict(families={'115':root.name},cases=cases,engines=ENGINES))
    all_pred={**bank,**learned};frozen=root/'conventional.npz'
    save_npz(frozen,dict(ids=ids,primary=pr,names=np.array(list(all_pred)),values=np.column_stack(list(all_pred.values()))))
    save_json(root/'conventional.json',dict(registered=digest(spec),atlas=registry['project'],conventional=digest(frozen),sources=cases,
        publication_wrappers={p.name:digest(p) for p in repro.glob('*.py')},culture_offsets=dict(zip(GROWING,offsets.tolist())),
        train_rows=len(y),equal_distinct_rows_per_source=per_source,primary=len(pr),all=len(ids),methods=len(all_pred),receiving_outcomes=0))


if __name__=='__main__':run(*(Path(p).resolve() for p in sys.argv[1:3]))
