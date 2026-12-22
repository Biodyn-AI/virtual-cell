"""Predict finite MCF10A TGFβ pulses using order/scale selected in two external induction studies."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from cross_line_withdrawal import hash_file, read, save
from withdrawal_pulse import ROOT, BOSTON_TIMES, DONORS, PINS, basis, boston_curve, normalized_six_day, pulse

CANDIDATES=('untreated','one_half','one_full','two_half','two_full')


def select(loss):
    if loss.ndim!=2 or min(loss.shape)==0 or not np.isfinite(loss).all():
        raise ValueError('Expected finite genes-by-candidates donor errors')
    pooled=loss.mean(axis=0)
    return int(np.argmin(pooled)), np.argmin(loss,axis=1), np.argmin(loss+pooled,axis=1)


def estimate(x, y, half_lives, mode):
    b=basis(BOSTON_TIMES[1:],half_lives)
    p=basis([6],half_lives)[0]
    gram=.25*np.eye(len(half_lives))
    rhs=np.zeros((len(x),len(half_lives)))
    if mode in ('boston','both'):
        gram+=b.T@b/len(b)
        rhs+=x@b/len(b)
    if mode in ('florida','both'):
        gram+=np.outer(p,p)
        rhs+=y[:,None]*p
    return np.linalg.solve(gram,rhs.T).T


def freeze(directory,annotation):
    boston='GSE193985_series_matrix.txt.gz'
    florida='GSE134298_raw_counts_GRCh38.p13_NCBI.tsv.gz'
    for name in (boston,florida):
        if hash_file(directory/name)!=PINS[name]:
            raise ValueError('Changed donor inputs')
    ids={}
    seen=set()
    with gzip.open(annotation,'rt') as stream:
        for r in csv.DictReader(stream,delimiter='\t'):
            gid=r['entrez_id']
            if r['status']=='Approved' and gid:
                ids[gid]=None if gid in seen else r['symbol']
                seen.add(gid)
    if len([v for v in ids.values() if v])!=len({v for v in ids.values() if v}):
        raise ValueError('Repeated approved HGNC symbol')
    day6=normalized_six_day(directory/florida,DONORS['GSE134298'])
    series=boston_curve(directory/boston)
    roster=sorted(g for g in ids.keys()&day6.keys()&series.keys() if ids[g])
    x=np.array([series[g] for g in roster])
    y=np.array([day6[g] for g in roster])
    losses=[.5*(np.abs(x).mean(axis=1)+np.abs(y))]
    fits={}
    for key,h in [('one',[2]),('two',[.5,4])]:
        from_boston=estimate(x,y,h,'boston')@basis([6],h)[0]
        from_florida=estimate(x,y,h,'florida')@basis(BOSTON_TIMES[1:],h).T
        for scale in (.5,1.):
            losses.append(.5*(np.abs(y-scale*from_boston)+np.abs(x-scale*from_florida).mean(axis=1)))
        fits[key]=estimate(x,y,h,'both').tolist()
    common,independent,regularized=select(np.column_stack(losses))
    return {'genes':[ids[g] for g in roster],'common':common,'separate':independent.tolist(),'regularized':regularized.tolist(),
            'fits':fits,'mean_donor':(.5*(y+x[:,6])).tolist(),'donor_selection_errors':np.array(losses).mean(axis=1).tolist(),
            'candidate_codes':CANDIDATES,'donors':{s:PINS[s] for s in (boston,florida)},'hgnc':hash_file(annotation),
            'model_sha256':hash_file(Path(__file__)),'plan_sha256':hash_file(ROOT/'docs/WITHDRAWAL_ORDER_PLAN.md')}


def predict(fit,on,off):
    if on<=0 or not np.isfinite(on):
        raise ValueError('Positive induction duration required')
    a=pulse(fit['fits']['one'],[2],on,off)
    b=pulse(fit['fits']['two'],[.5,4],on,off)
    stack=np.column_stack([np.zeros_like(a),.5*a,a,.5*b,b])
    genes=np.arange(len(a))
    median=np.array(fit['mean_donor'])
    return {'untreated':stack[:,0], 'one_full':a, 'two_full':b, 'mean_fit':.5*(a+b),
            'global_choice':stack[:,fit['common']], 'separate_choice':stack[genes,fit['separate']],
            'regularized_choice':stack[genes,fit['regularized']],
            'donor_two_day':np.log2(1+np.expm1(np.log(2)*median)*2**(-off/2))}


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    subs=cli.add_subparsers(dest='action',required=True)
    f=subs.add_parser('freeze')
    f.add_argument('source',type=Path)
    f.add_argument('annotation',type=Path)
    f.add_argument('output',type=Path)
    p=subs.add_parser('predict')
    p.add_argument('frozen',type=Path)
    p.add_argument('genes',nargs='+')
    p.add_argument('--days-on',required=True,type=float)
    p.add_argument('--days-off',required=True,type=float)
    args=cli.parse_args()
    if args.action=='freeze':
        save(args.output,freeze(args.source,args.annotation))
    else:
        model=read(args.frozen)
        methods=predict(model,args.days_on,args.days_off)
        indices={g:i for i,g in enumerate(model['genes'])}
        if set(args.genes)-indices.keys():
            cli.error('Some genes do not have unambiguous donor coverage')
        print(json.dumps({g:{m:float(values[indices[g]]) for m,values in methods.items()} for g in args.genes},indent=2))
