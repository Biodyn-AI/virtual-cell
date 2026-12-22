"""Capture the frozen public requests for four source arms and both early measurement budgets."""
import importlib.util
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
from repeat_turnover_transfer37_source import PANELS


class Captured(Exception):
    """Stop the genuine issuer before it can materialize any numerical prediction."""


def validate_contract(issued, matrix, training_response, ids, training, receiving):
    if set(ids[training]) & set(ids[receiving]):
        raise ValueError('Training and receiving protein occurrences overlap')
    x,y,q = issued
    np.testing.assert_equal(x,matrix[training])
    np.testing.assert_equal(y,training_response)
    np.testing.assert_equal(q,matrix[receiving])


def source_designs(lower, peptide, budget, bank, engine):
    ids,targets=bank['ids'],bank['y']
    if budget=='peptide':
        train,query=peptide.local_rows(bank)
        matrix=bank['X']
        yield 'full_direct',matrix,targets[train],train,query
        yield 'full_residual',matrix,targets[train]-bank['focus'][train,1],train,query
        return
    train,query=np.flatnonzero(bank['train']),np.flatnonzero(bank['test'])
    if len(set(ids))!=len(ids) or np.any(np.isfinite(targets[query])):
        raise ValueError('The 24-hour held gene labels are visible in this feature panel')
    prior,hour=bank['q'],float(bank['hour'])
    early,_=lower.fit_kinetic(prior,targets,bank['train'],hour)
    for name in ('full','no_history','no_evidence'):
        matrix=bank[name]
        yield name+'_direct',matrix,targets[train],train,query
        yield name+'_residual',matrix,targets[train]-early[train],train,query
    if engine in ('tabicl','kumo_large'):
        matrix=bank['full']
        folds=lower.calibration_folds(ids[train])
        for fold in range(3):
            use,fold_prior=lower.fold_kinetics(prior[train],targets[train],hour,folds,fold)
            mode='residual' if engine=='tabicl' else 'direct'
            labels=targets[train][use]
            if mode=='residual':
                labels=labels-fold_prior[use]
            yield f'calibration_fold_{fold}_{mode}',matrix,labels,train[use],train[~use]


def capture(study,stage,sites=PANELS):
    stage.mkdir(exist_ok=True,parents=True)
    lower,lower_source=load_issuer(study)
    pep_source=study/'repro/repeat_peptide_turnover_transfer_fit.py'
    spec=importlib.util.spec_from_file_location('external_peptide_request',pep_source)
    peptide=importlib.util.module_from_spec(spec);spec.loader.exec_module(peptide)
    helper=sys.modules[lower.public.__module__]
    if digest(Path(helper.__file__))!=digest(study/'repro/repeat_turnover_sparse_predict.py'):
        raise ValueError('Published physical public model function differs')
    previous={}
    studies={}
    for site in sites:
        for budget in ('lower','peptide'):
            directory=study if budget=='lower' else study/'peptide'
            base=directory/'models'
            features=base/(site+('_features.npz' if budget=='lower' else '_peptides.npz'))
            declared=json.loads((study/'peptide/models'/(site+'_peptides.json')).read_text())
            if digest(features)!=declared['lower_features' if budget=='lower' else 'matrix_sha256']:
                raise ValueError('Registered source changed')
            bundles={}
            with np.load(features) as bank:
                ids=bank['ids']
                train,query=(np.flatnonzero(bank['train']),np.flatnonzero(bank['test'])) if budget=='lower' else peptide.local_rows(bank)
                if np.any(np.isfinite(bank['y'][query])):raise ValueError('Held genes not masked')
                for engine in peptide.PUBLIC:
                    designs=iter(source_designs(lower,peptide,budget,bank,engine))
                    expected=2 if budget=='peptide' else 9 if engine in ('tabicl','kumo_large') else 6
                    rows=[]
                    def observe(x,y,q,task,weight):
                        if task!=engine:raise ValueError('Changed original engine')
                        tag,matrix,response,tr,qu=next(designs)
                        validate_contract((x,y,q),matrix,response,ids,tr,qu)
                        call=physical_call(x,y,q,'')
                        stem=f'{site}_{budget}_{tag}'
                        path=stage/'packets'/(stem+'.npz')
                        if stem not in previous:
                            save_npz(path,dict(x=x,y=y,q=q,train_ids=ids[tr],ids=ids[qu]))
                            previous[stem]=dict(matrix=call,sha256=digest(path),training=len(tr),receiving=len(qu),columns=x.shape[1])
                        elif call!=previous[stem]['matrix']:
                            raise ValueError('Two engines saw different data under one design')
                        rows.append(dict(tag=tag,stem=stem,engine_call=physical_call(x,y,q,engine)))
                        if len(rows)==expected:raise Captured
                        # Only intermediate queries receive placeholders. The real issuer never obtains its final public response.
                        return {'median':np.zeros(len(q)),'mean':np.zeros(len(q))}
                    with tempfile.TemporaryDirectory(dir=stage) as scratch:
                        root=Path(scratch);(root/'models').mkdir()
                        os.link(features,root/'models'/features.name)
                        if budget=='peptide':os.link(features.with_suffix('.json'),root/'models'/features.with_suffix('.json').name)
                        owner=lower if budget=='lower' else helper
                        args={} if budget=='lower' else dict(source_root=study)
                        reporter=lower if budget=='lower' else peptide
                        with patch.object(owner,'public',observe):
                            try:reporter.issue(root,site,engine,None,**args)
                            except Captured:pass
                            else:raise ValueError('The original fit unexpectedly returned without reaching its final query')
                        if (root/'models'/(site+'_'+engine+'.npz')).exists() or len(rows)!=expected or next(designs,None) is not None:
                            raise ValueError('Partial numerical outputs or missing original requests')
                    bundles[engine]=rows
            studies[f'{site}/{budget}']=dict(registered_source=digest(features),receiving_genes=len(query),training_genes=len(train),engines=bundles)
    save_json(stage/'source_contracts.json',dict(issuers=[digest(lower_source),digest(pep_source)],public=digest(Path(helper.__file__)),
              populations=studies,packets=previous,receiving_query_outcomes_read=0,numerical_predictions_created=0))


if __name__=='__main__':
    capture(Path(sys.argv[1]),Path(sys.argv[2]))
