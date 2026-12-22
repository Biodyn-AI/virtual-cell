"""Fit or run the registered extracellular and intracellular lactate forecasts on named inputs."""
import argparse
import json
from pathlib import Path
import numpy as np
from metabolic_lactate_isotope import isotope_fractions,mix,decarboxylate,read_mid,complete,simplex


def encode(folder):
    with np.load(folder/'inputs.npz') as b:names=b['targets'][b['pilot']]
    wb=folder/'NSCLC_tableS1.xlsx'
    m24=read_mid(wb,names,'MalG24',5);m6=read_mid(wb,names,'MalG6',5)
    early=read_mid(wb,names,'LacG6',4);late=read_mid(wb,names,'LacG24',4)
    keep=complete(m24,m6,early,late)
    x=np.column_stack([m24[:,3:],m6[:,3:],early[:,3]])[keep]
    y=(late-early)[keep]
    mu=x.mean(0);sd=np.maximum(x.std(0),.005);a=(x-mu)/sd
    # The across-family development winner is M+3 change ridge with this locked penalty.
    penalty=json.loads((folder/'delta_seal.json').read_text())['arms']['G']['settings']['m3_change_ridge']
    beta=np.linalg.solve(a.T@a+penalty*np.eye(x.shape[1]),a.T@(y-y.mean(0)))
    return dict(historical_yield=json.loads((folder/'external_seal.json').read_text())['settings']['uncapped_yield'],
                breast_share=json.loads((folder/'iso_seal.json').read_text())['arms']['external']['control_share'],
                glucose=dict(mu=mu.tolist(),sd=sd.tolist(),beta=beta.tolist(),intercept=y.mean(0).tolist(),
                             penalty=penalty,training_cells=int(keep.sum())))


def measured_mid(observations,key,width):
    arr=np.atleast_2d(np.asarray(observations[key],dtype=float))
    if arr.ndim!=2 or arr.shape[1]!=width:raise ValueError(f'{key} needs {width} isotope components per line')
    x=isotope_fractions(arr)
    if not np.isfinite(x).all():raise ValueError(f'Invalid isotope distribution in {key}')
    return x


def predict(fit,task,observations):
    if task=='secretion':
        g=np.atleast_1d(np.asarray(observations['glucose_uptake'],dtype=float))
        if g.ndim!=1 or not np.isfinite(g).all() or np.any(g<=0):raise ValueError('Provide positive measured glucose uptake per new line')
        return float(np.clip(fit['historical_yield'],0,2))*g
    m24=measured_mid(observations,'malate_24h',5)
    if task=='glutamine24':return mix(decarboxylate(m24),fit['breast_share'])
    if task!='glucose24':raise ValueError('Unknown assay')
    m6=measured_mid(observations,'malate_6h',5);early=measured_mid(observations,'lactate_6h',4)
    if len(m24)!=len(m6) or len(m6)!=len(early):raise ValueError('Time points require identical line order')
    fit=fit['glucose'];x=np.column_stack([m24[:,3:],m6[:,3:],early[:,3]])
    return simplex(early+fit['intercept']+((x-fit['mu'])/fit['sd'])@fit['beta'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);mode=p.add_subparsers(dest='mode',required=True)
    pack=mode.add_parser('export');pack.add_argument('archive',type=Path);pack.add_argument('output',type=Path)
    run=mode.add_parser('predict');run.add_argument('fit',type=Path)
    run.add_argument('task',choices=['secretion','glutamine24','glucose24']);run.add_argument('observations',type=Path)
    args=p.parse_args()
    if args.mode=='export':args.output.write_text(json.dumps(encode(args.archive),indent=2)+'\n')
    else:print(json.dumps(predict(json.loads(args.fit.read_text()),args.task,json.loads(args.observations.read_text())).tolist(),allow_nan=False))
