"""Lock transcript-transit and protein forecasts using nuclear evidence only."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from scipy import sparse

from scripts import systems_site_cell_issue as previous
from scripts.systems_promoters_issue import (
    REPO, CLOCKS, assemble, configure, digest, inventory, resources, validate)
from vhcell.systems_elongation import (
    MODES, body_positions, observe, condition, mature, occupancy, proteins, covariance, measurements)

PLAN = 'cd969735b99bc277208992474d02b5952312ab0a1cbc5cbc5783c9d3f473f533'
RELAY = 'd4ea4186012485c761987fa6dc2f37e25d5275114171a27265bd2a51c1a8f6b3'
NUCLEAR = 'fb63cd58af42be7669510aab89d0857268d539f3cae33fd32950beff72394e2f'
BANK = {k:previous.BANK[k] for k in ('atlas','stability','chromatin','clocks')}
BANK.update(relay=(RELAY,'relay.npz'),nuclear=(NUCLEAR,'polymerase.npz','histone.npz','intervals.json.gz'))
CODE = (*previous.STAMPS,'scripts/systems_elongation_issue.py','src/vhcell/systems_elongation.py')


def grid(clock,subdivide):
    return np.concatenate([[0.],*[np.linspace(a,b,int(np.ceil((b-a)/(5 if a<480 else 20)))*subdivide+1)[1:]
                                    for a,b in zip(clock,clock[1:])]])


def downstream(net,links,clock,flux,delay,mode,subdivide):
    times = grid(clock,subdivide)
    take = np.searchsorted(times,clock)
    np.testing.assert_array_equal(times[take],clock)
    rates = np.full_like(net.r,np.log(2.)/240.) if mode=='uniform_rna' else net.r
    rna = mature(clock,np.exp2(flux),delay,rates,times)
    bound,free = occupancy(net,rna,mode=='unlimited')
    protein,excess = proteins(net,links,bound,times,mode=='no_assembly')
    out = dict(rna=np.log2(rna[take]),protein=np.log2(protein[take]),
               engaged=np.log2(bound[take]),free=free[take],provisional=excess[take])
    if not all(np.isfinite(v).all() for v in out.values()) or (excess<0).any():
        raise ArithmeticError('Invalid storage')
    return out


def inputs(roots,table):
    paths = {k:inventory(roots[k]/'issued',pin,names) for k,(pin,*names) in BANK.items()}
    def packet(key,name='priors.npz'):
        with np.load(paths[key][name]) as f:
            return dict(f)

    meta = packet('atlas','metadata.npz')
    chrom = packet('chromatin')
    clocks = packet('stability','stability.npz')
    validate(meta,chrom,clocks)
    turnover = packet('clocks')
    adjusted,_,switch,_ = configure(meta,chrom,clocks,'full')
    adjusted['protein_half_min'] = previous.prepare_clock(meta['protein_half_min'],turnover,'coupled')
    layers = {k:sparse.load_npz(paths['atlas'][k+'.npz']).tocsr()
              for k in ('signaling','transcription','gpr','pathways')}
    net = assemble(adjusted,layers,'full')
    np.testing.assert_array_equal(net.genes,turnover['genes'])
    if digest(table)!=previous.rates.INPUTS['complexes.json']:
        raise ValueError('Unrecognized assemblies')
    links = previous.partners(net.genes,np.ones(len(net.genes),bool),json.loads(table.read_bytes()))
    with np.load(paths['relay']['relay.npz']) as f:
        np.testing.assert_array_equal(f['genes'],net.genes)
        np.testing.assert_array_equal(f['minutes'],CLOCKS)
        baseline = np.log2(1.+switch.g[:,None]*(np.exp2(f['promoter'].T)-1.))
    pol = packet('nuclear','polymerase.npz')
    hist = packet('nuclear','histone.npz')
    for assay in (pol,hist):
        np.testing.assert_array_equal(assay['genes'],net.genes)
    intervals = json.loads(gzip.decompress(paths['nuclear']['intervals.json.gz'].read_bytes()))
    positions = body_positions(net.genes,intervals)
    spans = np.where(np.isfinite(meta['span_bp'])&(meta['span_bp']>0),meta['span_bp'],16000.).astype(float)
    for i,g in enumerate(net.genes):
        if g in intervals:
            spans[i] = intervals[g]['end']-intervals[g]['start']
    return net,links,baseline,positions,spans,pol,hist


def issue(dest,table,*folders):
    roots = dict(zip(BANK,folders,strict=True))
    target = dest/'issued'
    sources = [roots[k]/'issued'/name for k,(_, *names) in BANK.items() for name in ('issued.json',*names)]
    outputs = [target/name for name in ('forecasts.npz','posterior.npz','issued.json')]
    sys.addaudithook(previous.sites.audit([*sources,table,*outputs]))
    if digest(REPO/'docs/repeat_systems_elongation_plan.md')!=PLAN:
        raise ValueError('Changed protocol')
    meta = dict(study=685,plan=PLAN,nominee=MODES[0],inputs={k:v[0] for k,v in BANK.items()},
                code={k:digest(REPO/k) for k in CODE},complexes=digest(table),modes={},files={})
    resources()
    net,links,baseline,positions,spans,pol,hist = inputs(roots,table)
    clock = np.array(CLOCKS,dtype=float)
    kernel = covariance(clock)
    target.mkdir()
    forecasts = {k:np.empty((len(MODES),len(clock),len(net.genes))) for k in ('rna','protein')}
    for i,mode in enumerate(MODES):
        resources()
        speed = {'slow':1000.,'fast':4000.,'no_travel':np.inf}.get(mode,2000.)
        delay = 2.+spans/speed
        op = observe(clock,positions,speed)
        y,noise,center = measurements(pol,hist,mode)
        mean = baseline if mode!='no_simulation' else np.zeros_like(baseline)
        flux,prob = condition(mean,kernel,op,y,noise,mode)
        if mode=='no_external':
            np.testing.assert_allclose(flux,baseline,atol=1.e-12)
        stock = downstream(net,links,clock,flux,delay,mode,1)
        if i==0:
            finer = downstream(net,links,clock,flux,delay,mode,2)
            meta['precision'] = {k:float(abs(v-finer[k]).max()) for k,v in stock.items()}
            if meta['precision']['protein']>=.005 or meta['precision']['rna']>1.e-11:
                raise ArithmeticError('Failed time step check '+str(meta['precision']))
            meta['center'] = center
            meta['coverage'] = dict(observed=int(np.isfinite(y).any(1).sum()),
                                    larger=int((prob>.5).sum()),clipped=int((abs(flux)==4).sum()))
            with outputs[1].open('xb') as f:
                np.savez_compressed(f,genes=net.genes,minutes=clock,probability=prob,baseline=baseline.T,
                                    log_starts=flux.T,transit=delay,positions=positions,
                                    partners=np.flatnonzero(links.getnnz(1)>0),**stock)
        for k in forecasts:
            forecasts[k][i] = stock[k]
        meta['modes'][mode] = {k:dict(moved=int((abs(v).max(0)>.01).sum()),peak=float(abs(v).max()))
                               for k,v in dict(starts=flux.T,rna=stock['rna'],protein=stock['protein']).items()}
        print(mode,meta['modes'][mode],flush=True)

    with outputs[0].open('xb') as f:
        np.savez_compressed(f,names=MODES,genes=net.genes,minutes=clock,**forecasts)
    if any(digest(REPO/p)!=v for p,v in meta['code'].items()):
        raise ValueError('Implementation changed')
    meta['files'] = {p.name:digest(p) for p in outputs[:2]}
    with outputs[2].open('x') as out:
        print(json.dumps(meta,indent=2,allow_nan=False),file=out)
    print(digest(outputs[2]))


if __name__=='__main__':
    issue(*map(Path,sys.argv[1:]))
