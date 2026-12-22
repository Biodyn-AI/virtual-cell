"""Capture each actual Cambridge and Nagoya TabDPT matrix before inference or target disclosure."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch
import sys
import numpy as np
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz

TAGS=[f'{feature}_{mode}' for feature in ('full','no_history','no_evidence') for mode in ('direct','residual')]

def load_issuer(study):
    original=study/'repro/repeat_turnover_multichemistry_fit.py'
    module=importlib.util.spec_from_file_location('frozen_protein_public',original);m=importlib.util.module_from_spec(module);module.loader.exec_module(m);return m,original


def capture(study,stage):
    stage.mkdir(exist_ok=True,parents=True);issuer,original=load_issuer(study);records={}
    original_public=Path(sys.modules[issuer.public.__module__].__file__)
    for site in ('cambridge','nagoya'):
        f=study/'models'/(site+'_features.npz')
        receipt=json.loads((study/'peptide/models'/(site+'_peptides.json')).read_text())
        if digest(f)!=receipt['lower_features']:raise ValueError((site,'different masked design'))
        with np.load(f) as features:
            tr=features['train'];qu=features['test'];ids=features['ids'];y=features['y'];train=ids[tr];query=ids[qu]
            if not np.isnan(y[qu]).all() or set(train)&set(query):raise ValueError('Unmasked protein outcome')
            scopes={k:features[k] for k in ('full','no_history','no_evidence')}
        issued=[]
        class Captured(Exception):pass
        def intercept(x,labels,q,engine,weights):
            position=len(issued);tag=TAGS[position];feature=tag.rsplit('_',1)[0]
            if engine!='tabdpt' or len(q)!=len(query) or len(labels)!=len(train):raise ValueError('Unexpected original call')
            np.testing.assert_equal(x,scopes[feature][tr]);np.testing.assert_equal(q,scopes[feature][qu])
            if tag.endswith('_direct'):np.testing.assert_equal(labels,y[tr])
            path=stage/(site+'_'+tag+'_packet.npz')
            save_npz(path,dict(ids=query,train_ids=train,x=x,y=labels,q=q))
            issued.append(dict(tag=tag,sha256=digest(path),train_rows=len(train),query_rows=len(query),columns=x.shape[1]))
            if len(issued)==6:raise Captured
            # Subsequent original designs use only physical inputs and kinetic calibration.
            # An empty mapping contains no predictions, and the final intercept stops before any file is published.
            return {}
        with tempfile.TemporaryDirectory(dir=stage) as tmp:
            work=Path(tmp);(work/'models').mkdir();os.link(f,work/'models'/f.name)
            try:
                with patch.object(issuer,'public',intercept):issuer.issue(work,site,'tabdpt',None)
            except Captured:pass
            else:raise ValueError('Incomplete original request roster')
            if len(list((work/'models').iterdir()))!=1:raise ValueError('Unexpected original output during capture')
        records[site]=dict(features=digest(f),contracts=issued)
    save_json(stage/'source_packets.json',dict(issuer=digest(original),public=digest(original_public),sites=records,
        original_ensembles=8,context_cap=1536,query_batch=256,training_seed=42,receiving_outcomes_opened=0))


if __name__=='__main__':capture(Path(sys.argv[1]),Path(sys.argv[2]))
