"""Reproduce the registered arrested-cell predictor and all equal-input requests before target release."""
import inspect
import io
import json
from pathlib import Path
import sys

import numpy as np

from repeat_p21_barr_issue import remote
from repeat_turnover_arrested_rate import retained_fraction
from repeat_turnover_external_data import digest
from repeat_turnover_multichemistry import historical
from repeat_turnover_multichemistry_fit import calibration_folds
from repeat_turnover_source_stack import convex_weights
from repeat_turnover_sparse_source import save_json,save_npz
from repeat_turnover_timed import fit_transport


def designs(oof,query,labels,train_rate,query_rate,folds,raw_train,raw_query):
    observed_train=np.flatnonzero(np.isfinite(train_rate))
    observed_query=np.flatnonzero(np.isfinite(query_rate))
    train_column=oof[:,0].copy()
    for k in range(3):
        test=observed_train[folds[observed_train]==k]
        fit=observed_train[folds[observed_train]!=k]
        estimates,_=retained_fraction(train_rate,labels,fit)
        train_column[test]=estimates[test]
    estimates,_=retained_fraction(np.r_[train_rate,query_rate],labels,observed_train)
    query_column=query[:,0].copy()
    query_column[observed_query]=estimates[len(labels)+observed_query]
    covered_train=np.column_stack([oof,train_column]);covered_query=np.column_stack([query,query_column])
    all_train=np.column_stack([covered_train,np.isfinite(train_rate)])
    all_query=np.column_stack([covered_query,np.isfinite(query_rate)])
    whole_train=np.arange(len(labels));whole_query=np.arange(len(query_rate))
    return {
        'covered':(covered_train[observed_train],covered_query[observed_query],observed_train,observed_query),
        'all':(all_train,all_query,whole_train,whole_query),
        'raw':(np.column_stack([raw_train,all_train]),np.column_stack([raw_query,all_query]),whole_train,whole_query),
    }


def verify_unopened(previous):
    for site in ('cambridge','nagoya'):
        for suffix in ('_truth.npz','_truth.json'):
            if (previous/(site+suffix)).exists():raise ValueError('The prospective physical query outcome is already available')


def returned(stage,site,packet,code):
    path=stage/(site+'_forecast.npz');side=path.with_suffix('.json')
    import hashlib
    witness=dict(input=digest(packet),code_sha256=hashlib.sha256(code.encode()).hexdigest())
    if side.exists():
        declared=json.loads(side.read_text())
        if any(declared[k]!=v for k,v in witness.items()) or declared['output']!=digest(path):
            raise ValueError('Different previous source, implementation or forecast')
        return path
    return None


def call(stage,site,packet,code,adapter):
    existing=returned(stage,site,packet,code)
    if existing is not None:return existing
    import hashlib
    output=remote(adapter,code,packet.read_bytes());path=stage/(site+'_forecast.npz')
    with np.load(io.BytesIO(output)) as b,np.load(packet) as p:
        np.testing.assert_equal(b['ids'],p['ids'])
        if not np.isfinite(b['values']).all():raise ValueError('Invalid native projections')
    path.write_bytes(output);save_json(path.with_suffix('.json'),dict(input=digest(packet),code_sha256=hashlib.sha256(code.encode()).hexdigest(),
                 output=digest(path),held_outcomes_in_fit=0))
    return path


def prep(study,previous,post):
    from repeat_turnover_conditional_review import prepare as three_inputs
    from repeat_turnover_source_stack_review import prepare as archive_inputs

    verify_unopened(previous)
    here=Path(__file__).parent
    reg=study/'registration.md'
    if digest(reg)!=digest(here.parent/'docs/repeat_turnover_arrested104_plan.md'):
        raise ValueError('The registration changed')
    prior=post/'protein_arrested_rate_development'
    native=prior/'human_rates.npz'
    old=json.loads((prior/'human_rates.json').read_text())
    if digest(native)!=old['output']:raise ValueError('Different registered external measurement')
    with np.load(native) as b:
        rates=dict(zip(b['ids'],b['rate'],strict=True));strict=dict(zip(b['ids'],b['all_accessions_resolved'],strict=True))
    three,seven,extended=[study/n for n in ('three','seven','extended')]
    for folder in (three,seven,extended):folder.mkdir(exist_ok=True,parents=True)
    archive=historical(previous)
    source_code=(here/'repeat_turnover_source_stack.py').read_text()
    archived_definition='import warnings\nimport numpy as np\nfrom sklearn.pipeline import make_pipeline\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.linear_model import Ridge\n'+inspect.getsource(fit_transport)
    source_code=("import sys,types\nm=types.ModuleType('repeat_turnover_timed')\nsys.modules[m.__name__]=m\nexec("+repr(archived_definition)+",m.__dict__)\n"+source_code)
    weighting='import numpy as np\nfrom scipy.optimize import minimize\n'+inspect.getsource(convex_weights)
    rate_code=("import sys,types\nm=types.ModuleType('repeat_turnover_source_stack')\nsys.modules[m.__name__]=m\nexec("+repr(weighting)+",m.__dict__)\n"+(here/'repeat_turnover_arrested_rate.py').read_text())
    adapter=post/'transport/remote_capacity.py';summaries={}
    for site in ('cambridge','nagoya'):
        verify_unopened(previous)
        initial=three_inputs(previous,three,site)
        inputs=archive_inputs(previous,three,seven,site,archive)
        stack=call(seven,site,inputs,source_code,adapter)
        feature=previous/'models'/(site+'_features.npz')
        with np.load(initial) as g,np.load(stack) as s,np.load(feature) as features:
            ids=g['ids'];train=g['train_ids'];np.testing.assert_equal(ids,s['ids'])
            fit=features['train'];held=features['test']
            np.testing.assert_equal(train,features['ids'][fit]);np.testing.assert_equal(ids,features['ids'][held])
            if np.isfinite(features['y'][held]).any():raise ValueError('Query response in input features')
            x=np.column_stack([g['oof'],s['fold_sources']]);q=np.column_stack([g['prediction'],s['full_sources']])
            y=g['cal_target'];folds=calibration_folds(train)
            train_rate=np.array([rates.get(k,np.nan) for k in train]);query_rate=np.array([rates.get(k,np.nan) for k in ids])
            strict_scope=np.array([strict.get(k,False) for k in ids])
            base=s['values'][:,s['names'].tolist().index('archive_stack')]
            full=features['full'];packet=extended/(site+'_packet.npz')
            save_npz(packet,dict(ids=ids,train_ids=train,folds=folds,oof=x,query=q,target=y,fallback=base,
                                 train_rates=train_rate,query_rates=query_rate,strict=strict_scope))
            fit_designs=designs(x,q,y,train_rate,query_rate,folds,full[fit],full[held])
            cases={}
            for mode,(tr,qu,itr,iqu) in fit_designs.items():
                for role in ('direct','residual'):
                    output=study/'packets'/(site+'_'+mode+'_'+role+'.npz')
                    target=y[itr]-(x[itr,0] if role=='residual' else 0)
                    offset=q[iqu,0] if role=='residual' else np.zeros(len(iqu))
                    save_npz(output,dict(x=tr,y=target,q=qu,ids=ids[iqu],train_ids=train[itr],query_rows=iqu,
                                         offset=offset,fallback=base,all_ids=ids))
                    cases[mode+'_'+role]=dict(packet=digest(output),train=len(itr),queries=len(iqu),columns=tr.shape[1])
        forecast=call(extended,site,packet,rate_code,adapter)
        with np.load(forecast) as b:
            if b['values'].shape!=(len(ids),7):raise ValueError('Newly issued nominee missing')
        summaries[site]=dict(issued=len(ids),training=len(train),covered=int(np.isfinite(query_rate).sum()),
            strict=int(strict_scope.sum()),original_features=digest(feature),three=digest(initial),seven=digest(stack),
            extended=digest(forecast),packet=digest(packet),cases=cases)
    verify_unopened(previous)
    save_json(study/'source_issuance.json',dict(family=104,registration=digest(reg),external=digest(native),
        external_mapping=digest(prior/'mapped_rows.json'),sites=summaries,receiving_query_outcomes_read=0))


if __name__=='__main__':
    prep(*(Path(p).resolve() for p in sys.argv[1:4]))
