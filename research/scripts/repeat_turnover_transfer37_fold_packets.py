"""Reproduce the six query designs and three original calibration-only folds in Nagoya."""
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
import numpy as np
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz
from repeat_turnover_transfer37_kumo_replay import physical_call
from repeat_turnover_transfer37_tabdpt_packets import load_issuer


def capture(study,stage,engine):
    if engine not in ('kumo_large','tabicl'):raise ValueError('Public recipe has no cross-fit')
    issuer,origin=load_issuer(study);source=study/'models/nagoya_features.npz'
    if digest(source)!=json.loads((study/'peptide/models/nagoya_peptides.json').read_text())['lower_features']:
        raise ValueError('Different receiving source')
    with np.load(source) as b:
        ids=b['ids'];train=np.flatnonzero(b['train']);test=np.flatnonzero(b['test']);y=b['y'];early=b['q'];hour=float(b['hour'])
        matrices={k:b[k] for k in ('full','no_history','no_evidence')}
    if len(train)!=1310 or len(test)!=3757 or np.isfinite(y[test]).any():raise ValueError('Invalid masked cohort')
    folds=issuer.calibration_folds(ids[train])
    scopes=[(k,d,train,test) for k in matrices for d in ('direct','residual')]
    scopes.extend(('full','residual' if engine=='tabicl' else 'direct',train[folds!=j],train[folds==j]) for j in range(3))
    stage.mkdir(exist_ok=True,parents=True);contracts=[]
    class Complete(Exception):pass
    def observe(x,labels,q,task,_):
        i=len(contracts);design,mode,tr,qu=scopes[i];tag=f'{design}_{mode}' if i<6 else f'calibration_fold_{i-6}_{mode}'
        if task!=engine:raise ValueError('Different public recipe')
        np.testing.assert_equal(x,matrices[design][tr]);np.testing.assert_equal(q,matrices[design][qu])
        if mode=='direct':np.testing.assert_equal(labels,y[tr])
        else:
            if i>=6:
                use,kinetic=issuer.fold_kinetics(early[train],y[train],hour,folds,i-6)
                np.testing.assert_equal(train[use],tr);expected=y[tr]-kinetic[use]
            else:
                kinetic,_=issuer.fit_kinetic(early,y,np.isin(np.arange(len(y)),train),hour)
                expected=y[tr]-kinetic[tr]
            np.testing.assert_equal(labels,expected)
        name=stage/(tag+'.npz');save_npz(name,dict(x=x,y=labels,q=q,train_ids=ids[tr],ids=ids[qu]))
        contracts.append(dict(tag=tag,call=physical_call(x,labels,q,task),packet=digest(name),train=len(tr),query=len(qu)))
        if len(contracts)==9:raise Complete
        # A placeholder lets the issuer continue to the next independent request.
        # The ninth request raises before an output bank can be created.
        return {'median':np.zeros(len(qu)),'quantile_average':np.zeros(len(qu))}
    with tempfile.TemporaryDirectory(dir=stage) as tmp:
        work=Path(tmp);(work/'models').mkdir();os.link(source,work/'models'/source.name)
        with patch.object(issuer,'public',observe):
            try:issuer.issue(work,'nagoya',engine,None)
            except Complete:pass
        if len(contracts)!=9 or len(list((work/'models').iterdir()))!=1:raise ValueError('Original source contract incomplete')
    save_json(stage/'contracts.json',dict(engine=engine,issuer=digest(origin),features=digest(source),contracts=contracts,held_query_labels=0))


if __name__=='__main__':capture(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
