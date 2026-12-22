"""Use pilot target agreement to calibrate how strongly each RNA readout moves."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from neural_transfer_v2_score import comparison, metrics
from ucla_npc_score import digest


def reliability_by_gene(pilots, genes, neighborhood):
    first,second=np.asarray(pilots,dtype=float)
    if first.shape!=second.shape or first.shape[1]!=len(genes) or neighborhood<1:
        raise ValueError('Invalid pilot arrays or neighborhood')
    # Remove the common shift so agreement reflects which intervention produced each response.
    a,b=first-first.mean(0),second-second.mean(0)
    cross=(a*b).sum(0)
    power=(((a+b)/2)**2).sum(0)
    energy=(a*a+b*b).sum(0)
    # Pool equally sized observations by magnitude for stability, with a symbol tie breaker.
    order=np.lexsort((np.asarray(genes), energy))
    weights=np.zeros_like(power)
    for indices in np.array_split(order,max(1,(len(genes)+neighborhood-1)//neighborhood)):
        c,p=cross[indices].sum(),power[indices].sum()
        if p>0:
            weights[indices]=np.clip(c/p,0,1)
    return weights


def profiles(directory):
    with np.load(directory/'pilot-forecasts.npz') as predictions,np.load(directory/'early.npz') as pilots:
        if not np.array_equal(predictions['targets'],pilots['targets']) or not np.array_equal(predictions['genes'],pilots['genes']):
            raise ValueError('Pilot axes differ')
        original=predictions['predictions'][predictions['methods'].tolist().index('cross_gene_modes')]
        return predictions['targets'],predictions['genes'],original,pilots['profiles']


def transform(original,weights,floor,scale):
    return scale*original*(floor+(1-floor)*weights)


def fit(directory,output):
    targets,genes,original,pilots=profiles(directory)
    with np.load(directory/'late.npz') as observed:
        held=observed['profiles']
        if not np.array_equal(targets,observed['targets']) or not np.array_equal(genes,observed['genes']):
            raise ValueError('Development axes differ')
    baseline=metrics(held,original)[1].mean()
    trials=[]
    for neighborhood in (1,32,256):
        weights=reliability_by_gene(pilots,genes,neighborhood)
        for floor in (0.,.125,.5,1.):
            for scale in (.03125,.125,.25,.5,1.):
                value=transform(original,weights,floor,scale)
                errors,identity=metrics(held,value)
                trials.append(dict(neighborhood=neighborhood,floor=floor,scale=scale,
                                   mae=float(errors.mean()),identity=float(identity.mean())))
    # A single development lab chooses amplitude without surrendering the previously achieved
    # identity margin. Positive overall scaling is invisible to correlation.
    eligible=[t for t in trials if t['identity']>=baseline-1e-12]
    best=min(eligible,key=lambda t:t['mae'])
    report=dict(utc=datetime.now(timezone.utc).isoformat(),development_study='CHOOSE batch 1',
                baseline_identity=float(baseline),parameters=best,trials=trials,
                file_sha256=digest(Path(__file__)),development_inputs={n:digest(directory/n) for n in
                ('early.npz','late.npz','pilot-forecasts.npz')})
    output.write_text(json.dumps(report,indent=2)+'\n')


def freeze(directory,fit_path,output):
    fitted=json.loads(fit_path.read_text())
    if fitted['file_sha256']!=digest(Path(__file__)):
        raise ValueError('Estimator differs from source fit')
    p=fitted['parameters']
    targets,genes,original,pilots=profiles(directory)
    weights=reliability_by_gene(pilots,genes,p['neighborhood'])
    prediction=transform(original,weights,p['floor'],p['scale'])
    np.savez_compressed(output,targets=targets,genes=genes,prediction=prediction)
    seal=dict(utc=datetime.now(timezone.utc).isoformat(),sha256=digest(output),fit_sha256=digest(fit_path),
              registered_forecasts=digest(directory/'pilot-forecasts.npz'),early=digest(directory/'early.npz'))
    output.with_suffix('.json').write_text(json.dumps(seal,indent=2)+'\n')


def score(directory,forecast,output):
    seal=json.loads(forecast.with_suffix('.json').read_text())
    if digest(forecast)!=seal['sha256'] or digest(directory/'pilot-forecasts.npz')!=seal['registered_forecasts']:
        raise ValueError('Forecast checksum differs')
    with np.load(forecast) as candidate,np.load(directory/'pilot-forecasts.npz') as bank,np.load(directory/'late.npz') as held:
        for key in ('targets','genes'):
            if not np.array_equal(candidate[key],bank[key]) or not np.array_equal(bank[key],held[key]):
                raise ValueError('Held RNA axes differ')
        stack=np.concatenate([bank['predictions'],candidate['prediction'][None]])
        name='source_calibrated_reliability'
        report=comparison(held['profiles'],stack,bank['methods'].tolist()+[name],name,bank['targets'].tolist())
    output.write_text(json.dumps(dict(held_study='Chahrour H9',seal=seal,full=report),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='operation',required=True)
    for command,fields in [('fit',['directory','output']),('freeze',['directory','fit_path','output']),
                           ('score',['directory','forecast','output'])]:
        sub=commands.add_parser(command)
        for field in fields:
            sub.add_argument(field,type=Path)
    args=vars(parser.parse_args())
    operation=args.pop('operation')
    {'fit':fit,'freeze':freeze,'score':score}[operation](**args)
