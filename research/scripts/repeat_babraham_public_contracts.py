"""Reproduce the original public-regressor calls on both frozen Babraham isotope readouts."""
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np

import repeat_turnover_multichemistry_fit as issuer
from repeat_turnover_babraham_forecast import same_local_roster
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz
from repeat_turnover_transfer37_full_contracts import Captured, source_designs, validate_contract
from repeat_turnover_transfer37_kumo_replay import physical_call


ENGINES=('tabdpt','tabicl','kumo_small','kumo_medium','kumo_large')


def capture(study, stage):
    history=study.parent/'2026-12-07-repeat-turnover-multichemistry'
    stage.mkdir(exist_ok=True,parents=True)
    if (study/'release.json').exists():
        raise ValueError('This source qualification requires unreleased query outcomes')
    historical_source=history/'repro/issuing_code'
    for imported in (Path(issuer.__file__), Path(sys.modules[issuer.public.__module__].__file__)):
        if digest(imported)!=digest(historical_source/imported.name):
            raise ValueError('The frozen public model or its original caller differs')
    source=json.loads((study/'author_group_calibration.json').read_text())
    panels={};packets={}
    for level in ('2','1'):
        site='author_group_ms'+level
        features=study/'models'/(site+'_features.npz')
        local=study/(site+'_local.npz')
        baseline=json.loads((study/'models'/(site+'_conventional_review.json')).read_text())
        if digest(features)!=baseline['features_sha256'] or digest(local)!=source['levels'][level]['sha256']:
            raise ValueError('Different receiving study or protein features')
        with np.load(features) as bank, np.load(local) as sample:
            same_local_roster(sample,bank)
            ids=bank['ids'];requests={}
            for engine in ENGINES:
                # Reconstruct each matrix independently from the six-hour source and
                # require equality to the actual arguments of the frozen issuer.
                designs=iter(source_designs(issuer,None,'lower',bank,engine))
                expected=9 if engine in ('tabicl','kumo_large') else 6
                calls=[]
                def observe(x,y,q,name,weights):
                    if name!=engine:
                        raise ValueError('Wrong registered original model')
                    label,matrix,target,train,query=next(designs)
                    validate_contract((x,y,q),matrix,target,ids,train,query)
                    stem=site+'_'+label
                    signature=physical_call(x,y,q,'')
                    path=stage/'packets'/(stem+'.npz')
                    if stem not in packets:
                        save_npz(path,dict(ids=ids[query],train_ids=ids[train],x=x,y=y,q=q))
                        packets[stem]=dict(matrix=signature,sha256=digest(path),
                                           training=len(train),queries=len(query),columns=x.shape[1])
                    elif signature!=packets[stem]['matrix']:
                        raise ValueError('Different engines received different scientific inputs')
                    calls.append(stem)
                    if len(calls)==expected:
                        raise Captured
                    # The forecast wrapper reads only these keys between captures.
                    # The last call stops execution before any model can be written.
                    return dict(median=np.zeros(len(q)),mean=np.zeros(len(q)))
                with tempfile.TemporaryDirectory(dir=stage) as scratch:
                    work=Path(scratch);models=work/'models';models.mkdir()
                    os.link(features,models/features.name)
                    try:
                        with patch.object(issuer,'public',observe):issuer.issue(work,site,engine,None)
                    except Captured:
                        pass
                    else:
                        raise ValueError('Original caller did not issue every registered matrix')
                    if set(p.name for p in models.iterdir())!={features.name}:
                        raise ValueError('Source-only capture wrote numerical predictions')
                requests[engine]=calls
            panels[site]=dict(queries=int(bank['test'].sum()), training=int(bank['train'].sum()),
                              source=digest(local),features=digest(features),registered_requests=requests)
    if len(packets)!=24 or sum(len(c) for site in panels.values() for c in site['registered_requests'].values())!=72:
        raise ValueError('The complete physical enrollment should have 24 unique designs and 72 original calls')
    save_json(stage/'source_packets.json',dict(panels=panels,packets=packets,
              original_issuer=digest(Path(issuer.__file__)),registration=digest(study/'author_group_forecast_plan.md'),
              calibration=digest(study/'author_group_calibration.json'),receiving_query_outcomes_read=0))


if __name__=='__main__':
    capture(*(Path(s).resolve() for s in sys.argv[1:3]))
