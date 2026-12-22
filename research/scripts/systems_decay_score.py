"""Study 741. Evaluate the locked RNA lifetime models against full reselected rivals."""
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import spearmanr
from scripts.systems_promoters_issue import digest, inventory, REPO, resources
from vhcell.systems_source_field import compare, contenders
from vhcell.systems_field import build_field, losses

PLAN = '79b1ea45cb91fc65f030cb4de994650a1561a3673491bcba0d578c54a8affc72'
MODEL = '157e3f6d2afb35f985be90a4cfc117d5bf945f424de7adb18f1a27ec908b14cd'
LABELS = '15944e1e618fac6425ea51bb2750751eb966e7ffb337fa6c79f0cddd02908106'
NAMES = ['routes','linear','no_adjust','no_splice','no_codons','no_pairs','no_runs',
         'no_leader','no_cds','no_trailer','core','unrestricted','median','mean',
         'fixed','ridge','trees','boost','pooled_ridge','pooled_boost','fourier','core_ridge']
PROGRAMS = ['Schueler_MCF7','Schueler_HEK293','Lugowski_HEK293','MCF10A']
PRIMARY = PROGRAMS[1:3]
GROUPS = ('field','own_pairs','single','controls')


def field():
    names,spec = build_field(NAMES)
    selection = contenders(NAMES,spec,11,set(NAMES[11:]),['routes'])['routes']
    return (names,spec),{'routes':{k:selection[k] for k in GROUPS}}


def panels(y,valid,i):
    ok = np.isfinite(y[:,i])
    return dict(all=ok,reference=valid&ok,common=ok&np.isfinite(y[:,1:3]).all(1))


def metrics(names,p,y):
    result = {}
    for key,pred in zip(names,p,strict=True):
        e = pred-y
        rho = float(spearmanr(pred,y).statistic) if np.ptp(pred)>0 and np.ptp(y)>0 else None
        result[key] = dict(mae=float(np.mean(abs(e))),bias=float(np.mean(e)),
                           within_two=float(np.mean(abs(e)<=1.)),spearman=rho)
    return result


def repeat(rows):
    return any(r['comparison'] in GROUPS and r['gain']>0 for r in rows)


def aggregate(y,p,c,competition):
    roster = sorted(set(c))
    v,n = losses(y[:,None],p[:,:,None],c,roster,competition[1])
    return v[None],n[None],roster


def programs(source,pin,truth):
    files = inventory(source,pin,['predictions.npz'])
    release = json.loads((source/'issued.json').read_bytes())
    if (release['study']!=740 or release['plan']!=MODEL or release['nominee']!='routes'
            or release['names']!=NAMES or release['source']['decay-folds']!=LABELS
            or release['programs']!=PROGRAMS or len(release['folds'])!=4):
        raise ValueError('Different half-life predictor')
    for k,sign in enumerate(release['folds']):
        inventory(source.parent/f'fold{k}',sign,['predictions.npz'])
    with np.load(files['predictions.npz']) as f:
        np.testing.assert_equal(f['names'],NAMES)
        np.testing.assert_equal(f['programs'],PROGRAMS)
        pred,genes,chrom,valid,fold = f['log2_min'],f['genes'],f['chromosome'],f['valid'],f['fold']
    if (pred.shape!=(22,19301,4) or not np.isfinite(pred).all()
            or valid.sum()!=18967 or len(set(genes))!=19301):
        raise ValueError('Prediction coverage')
    # Assessment access follows authentication of all forecasts and fold receipts.
    target = inventory(truth,LABELS,['assessment.npz'])
    with np.load(target['assessment.npz']) as f:
        for k,v in dict(genes=genes,chromosome=chrom,fold=fold,programs=PROGRAMS).items():
            np.testing.assert_equal(f[k],v)
        y = f['log2_min']
    np.testing.assert_equal(np.isfinite(y).sum(0),[6342,7158,10358,657])
    return pred,y,valid,chrom


def assess(dest,pin):
    if digest(dest/'plan.md')!=PLAN or digest(REPO/'docs/repeat_systems_decay_test_plan.md')!=PLAN:
        raise ValueError('Plan changed')
    source = dest.parent/'2026-12-18-systems-decay-inference/issued'
    truth = dest.parent/'2026-12-18-systems-decay-folds/issued'
    competition,groups = field()
    pred,obs,valid,chrom = programs(source,pin,truth)
    out = dest/'scores'
    out.mkdir()
    report = dict(study=741,plan=PLAN,issued=pin,labels=LABELS,seed=741,names=NAMES,
                  methods=len(competition[0]),panels={},decisions={})
    table = []
    for i,program in enumerate(PROGRAMS):
        for key,ok in panels(obs,valid,i).items():
            resources()
            endpoint = program+'_'+key
            p,y = pred[:,ok,i],obs[ok,i]
            v,n,roster = aggregate(y,p,chrom[ok],competition)
            path = out/(endpoint+'.npz')
            with path.open('xb') as f:
                np.savez_compressed(f,chromosome=roster,values=v,counts=n)
            summary = dict(totals=digest(path),genes=int(ok.sum()),unsupported=int((ok&~valid).sum()),
                           chromosomes=roster,metrics=metrics(NAMES,p,y),runs={})
            for draws in (16384,65536):
                entries = compare(v,n,competition[0],len(NAMES),groups,draws,741)['routes']
                summary['runs'][str(draws)] = entries
                for r in entries:
                    row = dict(endpoint=endpoint,**r)
                    margins = row.pop('omissions')
                    row.update(omission_min=min(margins),omission_positive=sum(x>0 for x in margins))
                    table.append(row)
                    if r['comparison'] in ('field','fixed','unrestricted','controls'):
                        print(endpoint,draws,r['comparison'],r['winner'],r['gain_pct'],
                              r['lower_pct_97_5'],r['upper_pct_97_5'],flush=True)
                if not repeat(entries):
                    break
            report['panels'][endpoint] = summary
    for name in (*NAMES[1:],*GROUPS):
        decision = {}
        for program in PRIMARY:
            runs = report['panels'][program+'_all']['runs']
            tests = [next(r for r in entries if r['comparison']==name) for entries in runs.values()]
            decision[program] = all(t['gain']>0 and t['lower_97_5']>0 and min(t['omissions'])>0 for t in tests)
        report['decisions'][name] = dict(both=all(decision.values()),sites=decision)
    with (out/'summary.csv').open('x') as f:
        w = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in table for k in row)),lineterminator='\n')
        w.writeheader()
        w.writerows(table)
    report['table'] = digest(out/'summary.csv')
    path = out/'comparisons.json.gz'
    with path.open('xb') as raw,gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as f:
        f.write(json.dumps(report,separators=(',',':'),allow_nan=False).encode())
    print('Saved',digest(path))


if __name__=='__main__':
    assess(Path(sys.argv[1]).resolve(),sys.argv[2])
