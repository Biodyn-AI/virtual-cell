"""Numerical checks and saved mixture definitions, without revising any 825 results."""
import gzip
import json
import sys

import numpy as np

from scripts import systems_redistribution_priority as trial
from scripts.systems_redistribution_blind_inputs import preflight
from scripts.systems_serum_reader import BASE, receipt, require
from scripts.systems_serum_test import normal_pressure, sha, write


ROOT = trial.ROOT
FORECASTS = BASE/'2026-12-18-systems-redistribution-blind-model'
IDENTITIES = {'conditional':('profile_average','profile_median','equal_thirds',.25),
              'control':('transport_shrunk','688.zero','transport_median',.5)}
LOCK = '0ed00bafd6a779a3319e4e3e082875e79fa0c94253ac72dcb58943755e7cb683'
REGISTRY = '5d41da3c61b2fb1b9bcc6ba966fb28de9aedb4e36f266ac0c1563aa1d7961172'


def ties(percentages,j):
    require(np.isfinite(percentages).all(),'Invalid retrieval')
    delta = percentages-percentages[j]
    return dict(rank=1+int(np.sum(delta>1.e-10)),tied=int(np.sum(np.abs(delta)<=1.e-10)))


def alias(kind,names,values):
    model,left,right,w = IDENTITIES[kind]
    v,a,b = (values[names.index(k)] for k in (model,left,right))
    error = float(np.max(np.abs(v-(w*a+(1.-w)*b))))
    require(error<=1.e-12,'Secondary algebraic identity failed')
    return error


def control_alias(saved,path):
    with np.load(path) as old:
        np.testing.assert_array_equal(old['common'],saved['common'])
        zero = old['predictions'][list(old['labels']).index('688.zero')]
    require(not zero.any(),'Null changed')
    return alias('control',['688.zero',*saved['labels']],[zero,*saved['predictions']])


def definitions(kind):
    names,terms,groups = trial.competition(kind)
    zero = names.index('688.zero')
    scales = {}
    for model in groups:
        j = names.index(model)
        scales[model] = (j,terms.index((zero,j,.5)))
    model,left,right,w = IDENTITIES[kind]
    pos = terms.index((names.index(left),names.index(right),w))
    require(pos in groups[model]['field'],'Secondary alias absent')
    return dict(columns=[*names,'measurement'],terms=terms,rescalings=scales,secondary_alias=pos,
                groups={k:{g:i.tolist() for g,i in v.items()} for k,v in groups.items()})


def rosters():
    for kind in IDENTITIES:
        raw = json.dumps(definitions(kind),separators=(',',':'),allow_nan=False).encode()
        path = ROOT/(kind+'_roster.json.gz')
        with path.open('xb') as f:
            f.write(gzip.compress(raw,mtime=0))
        require(gzip.decompress(path.read_bytes())==raw,'Changed roster')
        print(kind,sha(path))


def validate(kind,task,report_pin,roster_pin):
    path = ROOT/(kind+'_roster.json.gz')
    require(sha(path)==roster_pin,'Changed roster')
    spec = json.loads(gzip.decompress(path.read_bytes()))
    require(spec==json.loads(json.dumps(definitions(kind))),'Changed formula')
    home = ROOT/task/kind
    assessment = receipt(home/'ranking.json',report_pin)
    require(assessment['lock']==LOCK and assessment['registry']==REGISTRY
            and assessment['task']==task and assessment['kind']==kind,'Report binding')
    registry = receipt(ROOT/'registry.json',REGISTRY)
    checks = {}
    for site in trial.conditional.SITES[task]:
        normal_pressure()
        row = assessment['panels'][site]
        folder = (trial.conditional.FORECAST if kind=='conditional' else FORECASTS)/task/'predictions'
        pin = assessment['forecast'] if kind=='conditional' else registry[task]['model']
        issue = receipt(folder/'issued.json',pin)
        identity = {}
        for scale in ('primary','sensitivity'):
            member = site+'_'+scale+'/forecasts.npz'
            require(sha(folder/member)==issue['files'][member],'Changed predictions')
            with np.load(folder/member) as saved:
                if kind=='conditional':
                    identity[scale] = alias(kind,list(saved['labels']),saved['predictions'])
                else:
                    old = FORECASTS.with_name('2026-12-18-systems-redistribution-blind-controls')
                    controls = old/task/'predictions'
                    ledger = receipt(controls/'issued.json',registry[task]['controls'])
                    require(sha(controls/member)==ledger['files'][member],'Changed null bank')
                    identity[scale] = control_alias(saved,controls/member)
        stats = home/(site+'.npz')
        require(sha(stats)==row['sha'],'Changed overlaps')
        with np.load(stats) as packet:
            counts,quota,ranks = packet['overlap'],packet['quota'],packet['rank']
        require(np.isfinite(counts).all() and (counts>=0.).all()
                and (counts<=quota[None,:,None]+1.e-12).all(),'Overlap out of range')
        rates = counts.mean(0).sum(0)*100./quota.sum()
        np.testing.assert_array_equal(ranks,trial.ranking.ranks(counts.mean(0).sum(0)[:-1]))
        verified = {}
        for model,(own,half) in spec['rescalings'].items():
            np.testing.assert_array_equal(counts[:,:,own],counts[:,:,half])
            entry = row['rows'][model]
            np.testing.assert_allclose(entry['comparisons']['unrestricted']['hit_pct'],rates[own],
                                       atol=1.e-10,rtol=0.)
            require(ranks[own]==entry['rank'],'Rank changed')
            verified[model] = dict(ties(rates[:-1],own),raw=int(ranks[own]))
        checks[site] = dict(ties=verified,max_abs_discrepancy=identity,exact_scale_matches=True)
    return write(home/'numerics.json',dict(ranking=report_pin,roster=roster_pin,panels=checks))


if __name__=='__main__':
    preflight(ROOT,LOCK)
    if sys.argv[1:]==['rosters']:
        rosters()
    else:
        print(validate(*sys.argv[1:]))
