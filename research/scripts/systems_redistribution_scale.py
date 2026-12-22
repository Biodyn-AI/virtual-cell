"""A post hoc error floor under nonnegative rescaling, with the outcomes revealed."""
import gzip
import json
import sys

import numpy as np

from scripts import systems_redistribution_transfer_assessment as trial
from scripts.systems_redistribution_blind_inputs import preflight
from scripts.systems_serum_reader import BASE, receipt, require
from scripts.systems_serum_test import normal_pressure, sha, write
from vhcell.systems_redistribution_priority import best_draws

ROOT = BASE/'2026-12-18-systems-redistribution-scale'
INPUT = BASE/'2026-12-18-systems-redistribution-priority'/'registry.json'
REGISTRY = '5d41da3c61b2fb1b9bcc6ba966fb28de9aedb4e36f266ac0c1563aa1d7961172'
ASSESSMENT = 'dd3735effdc166800dd7b531af28ac7682be068257cd975b3b2f6540ac1abf50'
CANDIDATES = ('transport_median','transfer_reliability')


def optimum(y,p,groups,draws):
    """Minimize |y−a p| exactly, with one a >= 0 per chromosome resample."""
    require(y.ndim==2 and y.shape==p.shape and len(y)==len(groups) and draws.ndim==2
            and set(groups)==set(range(draws.shape[1])) and np.isfinite(y).all()
            and np.isfinite(p).all() and (draws>=0).all() and (draws.sum(1)>0).all(),
            'Invalid arrays or chromosome counts')
    obs,forecast = y.ravel(),p.ravel()
    chromosome = np.repeat(groups,y.shape[1])
    ids = np.flatnonzero(forecast)
    ratio = obs[ids]/forecast[ids]
    require(np.isfinite(ratio).all(),'Unbounded ratio')
    order = np.argsort(ratio,kind='stable')
    ids,ratio = ids[order],ratio[order]
    factors,loss = np.zeros(len(draws)),np.empty(len(draws))
    for j in range(0,len(draws),16):
        portion = slice(j,j+16)
        weights = draws[portion][:,chromosome]
        if len(ids):
            cumulative = np.cumsum(weights[:,ids]*abs(forecast[ids]),axis=1)
            total = cumulative[:,-1]
            which = (cumulative>=.5*total[:,None]).argmax(1)
            factors[portion] = np.where(total>0.,np.maximum(0.,ratio[which]),0.)
        # Include every zero prediction, even when none contribute a breakpoint.
        errors = abs(obs-factors[portion,None]*forecast)
        loss[portion] = (errors*weights).sum(1)/weights.sum(1)
    return factors,loss


def strongest(sums,draws,n,ids):
    return -best_draws(-sums[:,ids],draws)/(draws@n)


def summary(values):
    return dict(observed=float(values[0]),interval=np.quantile(values[1:],[.025,.975]).tolist())


def analyze(packet,raw,totals,spec,q):
    y,_ = trial.external.targets(raw,packet['groups'],q)
    order,g,n = np.unique(packet['chromosome'],return_inverse=True,return_counts=True)
    require(np.array_equal(order,totals['chromosomes']) and np.array_equal(n,totals['counts']),
            'Different chromosome roster')
    weights = np.random.default_rng(827).multinomial(len(n),np.full(len(n),1./len(n)),2048)
    draws = np.vstack((np.ones(len(n)),weights))
    sums = totals['sums']
    scores = {}
    for model in (*CANDIDATES,'688.zero'):
        j = trial.METHODS.index(model)
        v = packet['predictions'][j]
        direct = np.bincount(g,weights=np.abs(y-v).mean(1))
        np.testing.assert_allclose(direct,sums[:,j],rtol=0.,atol=1.e-9)
        scores[model] = (draws@direct)/(draws@n)
    estimates = {}
    for model in CANDIDATES:
        signed = packet['predictions'][trial.METHODS.index(model)]
        scale,best = optimum(y,signed,g,draws)
        rivals = strongest(sums,draws,n,spec[model]['unrestricted'])
        null = scores['688.zero']
        require(np.all(best<=np.minimum(null,scores[model])+1.e-10) and np.all(rivals>0.)
                and np.all(null>0.),'A feasible endpoint beats the calculated minimum')
        row = dict(multiplier=summary(scale),minimum_error=summary(best),original=summary(scores[model]),
                   null=summary(null),strongest=summary(rivals),
                   gain_over_null_pct=summary(100.*(null-best)/null),
                   gain_over_best_pct=summary(100.*(rivals-best)/rivals))
        if model=='transport_median':
            half = packet['predictions'][trial.METHODS.index('transport_shrunk')]
            np.testing.assert_array_equal(half,.5*signed)
            row['equivalent_shrunk_multiplier'] = summary(2.*scale)
        estimates[model] = row
    return estimates


def execute(lock,drug,state):
    code = preflight(ROOT,lock)
    registry = receipt(INPUT,REGISTRY)
    locks = trial.locked(ASSESSMENT)
    names,_,spec = trial.field()
    pins = dict(drug=drug,state=state)
    reports = {}
    for task,pin in pins.items():
        path = trial.ROOT/task/'scores'/'comparisons.json.gz'
        require(sha(path)==pin,'Different assessment')
        report = json.loads(gzip.decompress(path.read_bytes()))
        require(report['study']==823 and report['experiment']==task and report['registry']==registry
                and report['lock']==ASSESSMENT and report['labels']==names,'Changed contest')
        reports[task] = {k:v['totals'] for k,v in report['panels'].items()}
        del report
    output = {}
    for task in pins:
        records,extras,observed,atlas = trial.prepare(task,registry,locks)
        for key,(site,q) in trial.external.panels(task).items():
            normal_pressure()
            prior = trial.blind.join_bank(*trial.blind.forecasts(task,key,records),atlas)
            panel = trial.extend(prior,*trial.read_extra(extras,key))
            path = trial.ROOT/task/'scores'/(key+'.npz')
            require(sha(path)==reports[task][key],'Changed chromosome totals')
            with np.load(path,allow_pickle=False) as archive:
                output[key] = analyze(panel,observed[site],archive,spec,q)
            del panel,prior
            print('Checked',key,flush=True)
    require(preflight(ROOT,lock)==code,'Changed program')
    return write(ROOT/'bounds.json',dict(study=827,lock=lock,registry=REGISTRY,pins=pins,
                 retrospective=True,draws=2048,panels=output))


if __name__=='__main__':
    print(execute(*sys.argv[1:]))
