"""Freeze equal-input pilot models before allowing held Yale RNA groups into scoring."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import numpy as np
from neural_pilot_precision import freeze
from neural_pilot_retrieval import inspect
from neural_transfer_v2_h9 import column_index
from neural_transfer_v2_modes_score import lock_pilot
from neural_transfer_v2_score import comparison
from ucla_npc_score import digest


def local_effects(archive,targets,genes):
    if list(archive['genes'])!=list(genes):
        raise ValueError('Yale readout axis changed across acquisitions')
    axis=archive['targets'].tolist()
    return archive['means'][[axis.index(t) for t in targets]]-archive['means'][axis.index('NT')]


def split(state,groups,targets,genes,output):
    effects=[]
    for group in groups:
        path=state/f'lane-{group}.npz'
        qc=json.loads(path.with_suffix('.json').read_text())
        if digest(path)!=qc['observation_sha256']:
            raise ValueError('Yale observation checksum differs')
        with np.load(path) as a:
            effects.append(local_effects(a,targets,genes))
    np.savez_compressed(output,genes=np.asarray(genes),targets=np.asarray(targets),profiles=np.stack(effects))


def pilot(state,bank,mode_parameters,precision_parameters):
    inputs=[json.loads((state/f'lane-{k}-input.json').read_text()) for k in range(1,5)]
    if [v['lane'] for v in inputs]!=[1,2,3,4] or len({v['stage'] for v in inputs})!=1:
        raise ValueError('Unexpected groups or states')
    with np.load(state/'lane-1-input.npz') as plan:
        genes=plan['genes'].tolist();all_targets=plan['all_targets'].tolist()
    count={t:[int(v['counts'].get(t,0)) for v in inputs] for t in all_targets+['NT']}
    targets=[t for t in all_targets if min(count[t])>=10 and min(count['NT'])>=10]
    pred=state/'pilot'
    pred.mkdir(exist_ok=True)
    (pred/'coverage.json').write_text(json.dumps(dict(eligible=targets,by_target=count,study=inputs[0]['stage'],
                                                     registered_minimum=5),indent=2)+'\n')
    if len(targets)<5:
        return
    split(state,[1,2],targets,genes,pred/'early.npz')
    lock_pilot(pred,bank,mode_parameters)
    freeze(pred,precision_parameters,pred/'precision-forecast.npz')


def evaluate(state,bank,output):
    pred=state/'pilot'
    coverage=json.loads((pred/'coverage.json').read_text())
    targets=coverage['eligible']
    report=dict(stage=coverage['study'],coverage=coverage)
    if len(targets)<5:
        report['evaluated']=False
    else:
        original=json.loads((pred/'pilot-seal.json').read_text())
        new=json.loads((pred/'precision-forecast.json').read_text())
        if digest(pred/'pilot-forecasts.npz')!=original['forecasts_sha256'] or digest(pred/'precision-forecast.npz')!=new['sha256']:
            raise ValueError('A Yale pilot forecast changed after sealing')
        with np.load(pred/'early.npz') as early:genes=early['genes'].tolist()
        split(state,[3,4],targets,genes,pred/'late.npz')
        with np.load(pred/'pilot-forecasts.npz') as historical,np.load(pred/'precision-forecast.npz') as addition,np.load(pred/'late.npz') as held:
            if not all(np.array_equal(held[k],a[k]) for k in ('targets','genes') for a in (historical,addition)):
                raise ValueError('Held RNA axes differ from the sealed candidate')
            raw=historical['predictions'];keys=historical['methods'].tolist()
            graph='source_calibrated_reliability'
            report['november']=comparison(held['profiles'],raw,keys,'cross_gene_modes',targets)
            report['december']=comparison(held['profiles'],np.concatenate([raw,addition['prediction'][None]]),keys+[graph],graph,targets)
        report.update(genes=len(genes),pilot_seals=[original,new],held_sha256=digest(pred/'late.npz'))
        inspect(pred,state/'retrieval.json')
        with np.load(bank) as f:
            matched=[t for t in targets if t in f['targets']]
            report['zero_pilot_matched']=matched
            if len(matched)>=2:
                with np.load(pred/'early.npz') as a,np.load(pred/'late.npz') as b:
                    y=np.concatenate([a['profiles'],b['profiles']])[:,column_index(targets,matched)]
                frozen=f['predictions'][:,column_index(f['targets'],matched)][:,:,column_index(f['genes'],genes)]
                report['zero_pilot']=comparison(y,frozen,f['methods'].tolist(),'historical_multistudy',matched)
    report['utc']=datetime.now(timezone.utc).isoformat()
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='operation',required=True)
    for name,args in [('pilot',('state','bank','mode_parameters','precision_parameters')),('evaluate',('state','bank','output'))]:
        cmd=commands.add_parser(name)
        for arg in args:cmd.add_argument(arg,type=Path)
    args=vars(parser.parse_args());which=args.pop('operation')
    {'pilot':pilot,'evaluate':evaluate}[which](**args)
