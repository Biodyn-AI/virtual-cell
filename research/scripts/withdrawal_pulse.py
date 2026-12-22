"""Learn a finite-duration TGFβ response from independent sustained-treatment experiments."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from cross_line_withdrawal import hash_file, read, save

ROOT = Path(__file__).resolve().parents[1]
BOSTON_TIMES = [0., 1/6, 1., 2., 3., 4., 5., 6., 8., 12.]
DONORS = {
    'GSE89152': (['GSM2359781','GSM2359784'], ['GSM2359783','GSM2359786']),
    'GSE134298': (['GSM3941616','GSM3941617','GSM3941618'], ['GSM3941625','GSM3941626','GSM3941627']),
}
PINS = {'GSE89152_raw_counts_GRCh38.p13_NCBI.tsv.gz':'34a930a494bbea8b4c1dd747a4813c616a7bc50cadba6f2305ec266cd6c2b783',
        'GSE134298_raw_counts_GRCh38.p13_NCBI.tsv.gz':'2752adc1658c87d7faeba0d047a7b5402ae36bd77476b2e60795a88bc6b7ec7f',
        'GSE193985_series_matrix.txt.gz':'12fdccfbcae5b2de688126402141357bc3ca204619ba55ab2ea49616816c95a0'}


def basis(times, half_lives):
    half = np.asarray(half_lives,float)
    days = np.asarray(times,float)
    if min(half)<=0 or min(days)<0 or not np.isfinite(half).all() or not np.isfinite(days).all():
        raise ValueError('Expected finite nonnegative clocks and positive half-lives')
    return -np.expm1(-np.log(2)*days[:,None]/half)


def pulse(coeff, half_lives, on, off):
    """Subtract the response to switching off from a step maintained until observation."""
    step = basis([on,off],half_lives)
    return np.asarray(coeff) @ (step[0]*(1-step[1]))


def fit_coefficients(boston, times, florida, mgh, half_lives):
    """Two endpoint cultures and one dense time series get one study vote apiece."""
    dense = basis(times,half_lives)
    endpoint = basis([6],half_lives)[0]
    gram = dense.T@dense/len(times) + 2*np.outer(endpoint,endpoint) + .25*np.eye(len(half_lives))
    rhs = np.asarray(boston)@dense/len(times) + (np.asarray(florida)+np.asarray(mgh))[:,None]*endpoint
    return np.linalg.solve(gram,rhs.T).T


def normalized_six_day(tab, groups):
    with gzip.open(tab,'rt') as stream:
        header = next(stream).rstrip().split('\t')
        idx = [header.index(s) for group in groups for s in group]
        n = len(groups[0])
        if len(set(idx)) != 2*n or header[0]!='GeneID':
            raise ValueError('Unmatched six-day donor cultures')
        totals = np.zeros(len(idx),dtype=np.int64)
        selected = {}
        seen = set()
        for line in stream:
            fields=line.rstrip().split('\t')
            gid=fields[0]
            if gid in seen or len(fields)!=len(header):
                raise ValueError('Invalid NCBI RNA-seq donor gene axis')
            seen.add(gid)
            values=np.array([int(fields[i]) for i in idx])
            if min(values)<0:
                raise ValueError('Negative donor counts')
            totals+=values
            if min(values)>=10:
                selected[gid]=values
    return {g:np.log2(v[n:]/totals[n:]).mean()-np.log2(v[:n]/totals[:n]).mean() for g,v in selected.items()}


def boston_curve(tab):
    curves={}
    with gzip.open(tab,'rt') as stream:
        reader=csv.reader(stream,delimiter='\t')
        expected=['GSM'+str(i) for i in range(5825078,5825088)]
        for row in reader:
            if row and row[0]=='ID_REF':
                if row[1:] != expected:
                    raise ValueError('Unexpected Boston time order')
                break
        else:
            raise ValueError('Missing Boston matrix header')
        for row in reader:
            if row[0].startswith('!'):
                break
            if not row[0].endswith('_at') or not row[0][:-3].isdigit():
                continue
            gid=row[0][:-3]
            if gid in curves:
                raise ValueError('Repeated Entrez probe')
            baseline,*values=map(float,row[1:])
            curves[gid]=[v-baseline for v in values]
    return curves


def freeze(source, annotation):
    for name, digest in PINS.items():
        if hash_file(source/name)!=digest:
            raise ValueError(f'Changed sustained-induction donor {name}')
    ids=defaultdict(set)
    symbols=defaultdict(set)
    with gzip.open(annotation,'rt') as stream:
        for row in csv.DictReader(stream,delimiter='\t'):
            if row['entrez_id'] and row['status']=='Approved':
                ids[row['entrez_id']].add(row['symbol'])
                symbols[row['symbol']].add(row['entrez_id'])
    donor={name:normalized_six_day(source/(name+'_raw_counts_GRCh38.p13_NCBI.tsv.gz'),groups) for name,groups in DONORS.items()}
    curves=boston_curve(source/'GSE193985_series_matrix.txt.gz')
    keep=sorted(g for g in curves.keys() & donor['GSE89152'].keys() & donor['GSE134298'].keys()
                if len(ids[g])==1 and len(symbols[next(iter(ids[g]))])==1)
    if len(keep)<1000:
        raise ValueError('Unexpectedly small joint donor roster')
    boston=np.array([curves[g] for g in keep])
    fl=np.array([donor['GSE134298'][g] for g in keep])
    mgh=np.array([donor['GSE89152'][g] for g in keep])
    fit1=fit_coefficients(boston,BOSTON_TIMES[1:],fl,mgh,[2])
    fit2=fit_coefficients(boston,BOSTON_TIMES[1:],fl,mgh,[.5,4])
    median_fold=np.median(np.column_stack([fl,mgh,boston[:,6]]),axis=1)
    return {'genes':[next(iter(ids[g])) for g in keep], 'single':fit1.tolist(), 'two':fit2.tolist(),
            'boston':boston.tolist(), 'median_day6':median_fold.tolist(), 'source_sha256':PINS,
            'hgnc_sha256':hash_file(annotation),'code_sha256':hash_file(Path(__file__)),
            'plan_sha256':hash_file(ROOT/'docs/WITHDRAWAL_PULSE_PLAN.md')}


def forecasts(fit,on,off):
    single=pulse(fit['single'],[2],on,off)
    double=pulse(fit['two'],[.5,4],on,off)
    median_fold=np.array(fit['median_day6'])
    emp=np.array([[0., *trajectory] for trajectory in fit['boston']])
    def at(t):
        k=min(np.searchsorted(BOSTON_TIMES,t),len(BOSTON_TIMES)-1)
        if k==0:
            return emp[:,0]
        weight=min(1., (t-BOSTON_TIMES[k-1])/(BOSTON_TIMES[k]-BOSTON_TIMES[k-1]))
        return (1-weight)*emp[:,k-1]+weight*emp[:,k]
    def relax(h):
        retained=2**(-off/h)
        return np.log2(1+np.expm1(np.log(2)*median_fold)*retained)
    return {'untreated':np.zeros_like(single), 'median_persistence':median_fold,
            'half_median':.5*median_fold, 'two_day_abundance':relax(2), 'duration_abundance':relax(on/2),
            'single_pulse':single, 'two_pulse':double, 'direct_boston':at(on+off)-at(off)}


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest='action',required=True)
    make=sub.add_parser('freeze')
    make.add_argument('source',type=Path)
    make.add_argument('annotation',type=Path)
    make.add_argument('output',type=Path)
    use=sub.add_parser('predict')
    use.add_argument('fit',type=Path)
    use.add_argument('gene')
    use.add_argument('--days-on',type=float,required=True)
    use.add_argument('--days-off',type=float,required=True)
    args=cli.parse_args()
    if args.action=='freeze':
        save(args.output,freeze(args.source,args.annotation))
    else:
        fitted=read(args.fit)
        if args.gene not in fitted['genes'] or not np.isfinite(args.days_on) or args.days_on<=0:
            cli.error('Require a gene in the donor roster and a positive induction duration')
        idx=fitted['genes'].index(args.gene)
        print(json.dumps({k:float(v[idx]) for k,v in forecasts(fitted,args.days_on,args.days_off).items()},indent=2))
