"""Issue 697 network inferences without any destination RNA or protein measurements."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy import sparse

from scripts import systems_elongation_issue as parent
from scripts.systems_promoters_issue import REPO, CLOCKS, digest, inventory, resources
from vhcell.systems_elongation import observe, measurements, covariance
from vhcell.systems_setpoint import design, fit, MODES, response

PLAN = 'bd464ba2570941d9e918249fda532fba448e441cdcf310b8e28ba715f897237e'
PIN = '9345900545e65c028048b0cfa0c0e87c824880f96137052aa3df90ef9b292188'
CODE = (*parent.CODE,'src/vhcell/systems_setpoint.py','scripts/systems_setpoint_issue.py')


def curves(clock,baseline,kernel,op,x,pol,hist,mode):
    y,r,_ = measurements(pol,hist,mode)
    mean = np.zeros_like(baseline) if mode=='no_simulation' else baseline
    step = response(clock,'no_durable' if mode=='plateau' else mode)
    posterior = fit(mean,kernel,op,y,r,x,step,mode)
    starts = np.clip(posterior['starts'],-4.,4.)
    if mode=='plateau':
        starts[:,clock>240] = starts[:,clock==240]
    if mode=='no_external':
        np.testing.assert_allclose(starts,baseline,atol=2.e-12)
    return starts,posterior


def network(folder,genes):
    paths = inventory(folder/'issued',parent.BANK['atlas'][0],
                      ['metadata.npz','transcription.npz','pathways.npz','gpr.npz'])
    with np.load(paths['metadata.npz']) as meta:
        np.testing.assert_array_equal(meta['genes'],genes)
        signed = sparse.load_npz(paths['transcription.npz']).tocsr()
        pathway = sparse.load_npz(paths['pathways.npz']).tocsr()[:,meta['pathway_use']]
        metabolic = sparse.load_npz(paths['gpr.npz']).tocsr()[:,meta['gpr_use']]
    for group in (pathway,metabolic):
        size = group.getnnz(0)
        if not (group.data==1).all() or size.min()<2 or size.max()>300:
            raise ValueError('Wrong group size or membership')
    return signed,pathway,metabolic


def issue(dest,earlier,table,*folders):
    roots = dict(zip(parent.BANK,folders,strict=True))
    target = dest/'issued'
    sources = [roots[k]/'issued'/name for k,(_, *names) in parent.BANK.items()
               for name in ('issued.json',*names)]
    sources += [earlier/'issued'/'issued.json',earlier/'issued'/'posterior.npz']
    outputs = [target/name for name in ('forecasts.npz','posterior.npz','issued.json')]
    sys.addaudithook(parent.previous.sites.audit([*sources,table,*outputs]))
    if digest(REPO/'docs/repeat_systems_setpoint_plan.md')!=PLAN:
        raise ValueError('Changed protocol')
    meta = dict(study=697,plan=PLAN,nominee=MODES[0],parent=PIN,
                inputs={k:v[0] for k,v in parent.BANK.items()},
                code={k:digest(REPO/k) for k in CODE},complexes=digest(table),modes={})
    resources()
    net,links,baseline,positions,spans,pol,hist = parent.inputs(roots,table)
    matrices = network(roots['atlas'],net.genes)
    clock = np.array(CLOCKS,dtype=float)
    delay = 2.+spans/2000.
    op = observe(clock,positions,2000.)
    kernel = covariance(clock)
    old = inventory(earlier/'issued',PIN,['posterior.npz'])
    with np.load(old['posterior.npz']) as packet:
        np.testing.assert_array_equal(packet['genes'],net.genes)
        np.testing.assert_array_equal(packet['minutes'],clock)
        previous = {k:packet[k] for k in ('log_starts','rna','protein')}
    target.mkdir()
    forecasts = {k:np.empty((len(MODES),len(clock),len(net.genes))) for k in ('rna','protein')}
    for i,mode in enumerate(MODES):
        resources()
        x = design(matrices,mode)
        flux,posterior = curves(clock,baseline,kernel,op,x,pol,hist,mode)
        stock = parent.downstream(net,links,clock,flux,delay,mode,1)
        if mode=='no_durable':
            replay = dict(log_starts=flux.T,rna=stock['rna'],protein=stock['protein'])
            meta['replay'] = {k:float(abs(replay[k]-v).max()) for k,v in previous.items()}
            if max(meta['replay'].values())>2.e-11:
                raise ArithmeticError('Parent model diverged')
        if i==0:
            finer = parent.downstream(net,links,clock,flux,delay,mode,2)
            meta['precision'] = {k:float(abs(v-finer[k]).max()) for k,v in stock.items()}
            if meta['precision']['protein']>=.005 or meta['precision']['rna']>1.e-11:
                raise ArithmeticError('Time step check failed')
            meta['network'] = dict(columns=x.shape[1],links=int(x.nnz),
                                   genes=int((x.getnnz(1)>0).sum()))
            with outputs[1].open('xb') as f:
                np.savez_compressed(f,genes=net.genes,minutes=clock,log_starts=flux.T,
                                    baseline=baseline,step=response(clock,mode),transit=delay,
                                    **posterior,**stock)
        for k in forecasts:
            forecasts[k][i] = stock[k]
        entry = dict(coefficients=x.shape[1],residual=float(posterior['residual'].max()),
                     last_change=float(posterior['change'][-1]),
                     objective_gain=float(np.ptp(posterior['objective'])),
                     clipped=int((abs(flux)==4).sum()))
        for k in forecasts:
            entry[k]=[int((abs(row)>.1).sum()) for row in stock[k]]
        meta['modes'][mode] = entry
        print(mode,entry,flush=True)
    with outputs[0].open('xb') as f:
        np.savez_compressed(f,names=MODES,genes=net.genes,minutes=clock,**forecasts)
    if any(digest(REPO/p)!=v for p,v in meta['code'].items()):
        raise ValueError('Changed program')
    meta['files'] = {p.name:digest(p) for p in outputs[:2]}
    with outputs[2].open('x') as out:
        print(json.dumps(meta,indent=2,allow_nan=False),file=out)
    print('Issued',digest(outputs[2]),flush=True)


if __name__=='__main__':
    issue(*map(Path,sys.argv[1:]))
