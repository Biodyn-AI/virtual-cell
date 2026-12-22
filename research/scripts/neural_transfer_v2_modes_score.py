"""Keep pilot-only prediction separate from held-group evaluation for both neural studies."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path

import numpy as np
from neural_transfer_v2 import paired_forecasts
from neural_transfer_v2_choose import combine,merge,natural_key
from neural_transfer_v2_h9 import pilot_law,column_index
from neural_transfer_v2_h9_score import pooled
from neural_transfer_v2_modes import predict
from neural_transfer_v2_score import comparison
from ucla_npc_score import digest


def split_observations(path,study,reference,directory):
    with np.load(path) as d:
        genes=d['genes'].tolist();means=d['means']
        if study=='h9':
            targets=d['targets'].tolist();counts=d['counts'];fold=(d['lanes']-1)%4
            pieces=[pooled(means,counts,np.flatnonzero(fold==k))[:2] for k in range(4)]
        else:
            groups=list(zip(*(d[f].tolist() for f in ('batch','lineage','target','status'))))
            batches=sorted(set(d['all_libraries'].tolist()),key=natural_key)
            targets=sorted({r[2] for r in groups if r[2]!='NT' and r[3]=='on'})
            effect,n=combine(groups,d['size'],means,batches,targets,reference)
            fold=np.arange(len(batches))%4
            pieces=[merge(effect,n,fold==k) for k in range(4)]
    coverage=np.stack([n for _,n in pieces])
    sel=np.flatnonzero((coverage>=10).all(0))
    directory.mkdir(parents=True,exist_ok=True)
    detail={'study':study,'reference':reference,'by_target':dict(zip(targets,coverage.T.tolist())),
            'eligible':[targets[i] for i in sel],'registered_minimum':5,'source_observations_sha256':digest(path)}
    (directory/'coverage.json').write_text(json.dumps(detail,indent=2)+'\n')
    if len(sel)<5:return
    for k,key in [(0,'early'),(2,'late')]:
        np.savez_compressed(directory/f'{key}.npz',genes=np.array(genes),targets=np.array(targets)[sel],
                            profiles=np.stack([p[0][sel] for p in pieces[k:k+2]]))


def lock_pilot(directory,bank_path,parameters_path):
    # Only the early archive is opened by this procedure.
    with np.load(directory/'early.npz') as d,np.load(bank_path) as bank:
        x=d['profiles'];targets=d['targets'].tolist();genes=d['genes'].tolist()
        v=bank['variability'][column_index(bank['genes'],genes)]
        in_bank=np.isin(targets,bank['targets'])
        fitted=json.loads(parameters_path.read_text())
        preds={'unchanged':np.zeros_like(x[0])}
        preds.update(paired_forecasts(x,v))
        preds['historical_pilot']=pilot_law(x,v,bank['pilot_parameters'])
        preds['cross_gene_modes']=predict(x,genes,v,fitted)
        path=directory/'pilot-forecasts.npz'
        np.savez_compressed(path,targets=np.array(targets),genes=np.array(genes),in_bank=in_bank,
                            methods=np.array(list(preds)),predictions=np.stack(list(preds.values())))
    stamp=dict(utc=datetime.now(timezone.utc).isoformat(),forecasts_sha256=digest(path),early_sha256=digest(directory/'early.npz'),
               parameters_sha256=digest(parameters_path),bank_sha256=digest(bank_path))
    (directory/'pilot-seal.json').write_text(json.dumps(stamp,indent=2)+'\n')


def score(directory,output):
    coverage=json.loads((directory/'coverage.json').read_text())
    if len(coverage['eligible'])<5:
        output.write_text(json.dumps(dict(coverage=coverage,evaluated=False),indent=2)+'\n')
        return
    seal=json.loads((directory/'pilot-seal.json').read_text())
    bank_path=directory/'pilot-forecasts.npz'
    if digest(bank_path)!=seal['forecasts_sha256']:raise ValueError('Pilot checksum differs')
    with np.load(bank_path) as f,np.load(directory/'late.npz') as d:
        if not np.array_equal(f['genes'],d['genes']) or not np.array_equal(f['targets'],d['targets']):
            raise ValueError('Held axes differ from pilot predictions')
        targets=f['targets'];preds=f['predictions'];y=d['profiles'];matched=f['in_bank']
        scores={'coverage':coverage,'genes':len(f['genes']),'seal':seal,'late_sha256':digest(directory/'late.npz')}
        for name,ids in [('full',np.arange(len(targets))),('matched_historical',np.flatnonzero(matched)),
                         ('novel_interventions',np.flatnonzero(~matched))]:
            if len(ids)>=3:
                scores[name]=comparison(y[:,ids],preds[:,ids],f['methods'].tolist(),'cross_gene_modes',targets[ids].tolist())
    output.write_text(json.dumps(scores,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    prep=sub.add_parser('prepare');prep.add_argument('path',type=Path)
    prep.add_argument('study',choices=('h9','choose'));prep.add_argument('reference',choices=('NT','same_target_off'))
    prep.add_argument('directory',type=Path)
    pilot=sub.add_parser('pilot');pilot.add_argument('directory',type=Path)
    pilot.add_argument('bank_path',type=Path);pilot.add_argument('parameters_path',type=Path)
    result=sub.add_parser('score');result.add_argument('directory',type=Path);result.add_argument('output',type=Path)
    args=vars(p.parse_args());action=args.pop('action')
    {'prepare':split_observations,'pilot':lock_pilot,'score':score}[action](**args)
