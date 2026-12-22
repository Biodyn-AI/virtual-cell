"""Study 743. Assess the frozen cross-experiment stability estimates."""
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from scripts.systems_promoters_issue import digest, inventory, REPO, resources
from scripts.systems_decay_score import (NAMES as PREVIOUS, MODEL, PROGRAMS, PRIMARY, LABELS,
                                         aggregate, panels, metrics)
from vhcell.systems_source_field import compare, contenders
from vhcell.systems_field import build_field

PLAN = '0837d100b9588328752590e146c851da9f521d1dced77584374282006e781008'
PRIOR = 'b72ddc39abebc58e716120ee67313afc78f165c4fc04451ff061f89e0600b1b0'
CURRENT = '1983fc509ef20eec9cb10abbd1736099ad9c88dba67d5585c0f3e00ded0daadb'
NOMINEE = '742.latent'
EXTRA = ['latent','neural','boost','common','direct_net','direct_tree','direct_pair',
         'more_neural','more_boost','mean_latent','linear_scale','flat','core','shuffle','raw_tree']
NAMES = PREVIOUS+['742.'+k for k in EXTRA]
GROUPS = ('field','own_pairs','single','controls','historical','new')


def field():
    roster,spec = build_field(NAMES)
    controls = set(PREVIOUS[11:])|{'742.'+n for n in ('direct_net','direct_tree','direct_pair','flat','raw_tree')}
    return (roster,spec),contenders(NAMES,spec,len(PREVIOUS),controls,[NOMINEE])


def repeat(rows):
    return any(r['comparison'] in GROUPS and r['gain']>0 for r in rows)


def packet(source,pin,study,plan,names):
    files = inventory(source,pin,['predictions.npz'])
    release = json.loads((source/'issued.json').read_bytes())
    if (release['study']!=study or release['plan']!=plan or release['nominee']!=names[0]
            or release['names']!=names or release['source']['decay-folds']!=LABELS
            or release['programs']!=PROGRAMS or len(release['folds'])!=4):
        raise ValueError('Different half-life predictor')
    for k,sign in enumerate(release['folds']):
        inventory(source.parent/f'fold{k}',sign,['predictions.npz'])
    with np.load(files['predictions.npz']) as f:
        np.testing.assert_equal(f['names'],names)
        np.testing.assert_equal(f['programs'],PROGRAMS)
        pred = f['log2_min']
        keys = {k:f[k] for k in ('genes','chromosome','valid','fold')}
    if (pred.shape!=(len(names),19301,4) or not np.isfinite(pred).all()
            or keys['valid'].sum()!=18967 or len(set(keys['genes']))!=19301):
        raise ValueError('Prediction coverage')
    return pred,keys


def programs(root,pin):
    old,k0 = packet(root/'2026-12-18-systems-decay-inference/issued',PRIOR,740,MODEL,PREVIOUS)
    new,k1 = packet(root/'2026-12-18-systems-decay-latent/issued',pin,742,CURRENT,EXTRA)
    for k in k0:
        np.testing.assert_equal(k0[k],k1[k])
    target = inventory(root/'2026-12-18-systems-decay-folds/issued',LABELS,['assessment.npz'])
    with np.load(target['assessment.npz']) as f:
        for k in ('genes','chromosome','fold'):
            np.testing.assert_equal(f[k],k0[k])
        np.testing.assert_equal(f['programs'],PROGRAMS)
        y = f['log2_min']
    np.testing.assert_equal(np.isfinite(y).sum(0),[6342,7158,10358,657])
    return np.concatenate([old,new]),y,k0['valid'],k0['chromosome']


def assess(dest,pin):
    if digest(dest/'plan.md')!=PLAN or digest(REPO/'docs/repeat_systems_decay_latent_test_plan.md')!=PLAN:
        raise ValueError('Plan changed')
    competition,groups = field()
    pred,obs,valid,chrom = programs(dest.parent,pin)
    out = dest/'scores'
    out.mkdir()
    report = dict(study=743,plan=PLAN,issued=pin,prior=PRIOR,labels=LABELS,seed=741,names=NAMES,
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
                entries = compare(v,n,competition[0],len(NAMES),groups,draws,741)[NOMINEE]
                summary['runs'][str(draws)] = entries
                for r in entries:
                    row = dict(endpoint=endpoint,**r)
                    margins = row.pop('omissions')
                    row.update(omission_min=min(margins),omission_positive=sum(x>0 for x in margins))
                    table.append(row)
                    if r['comparison'] in ('field','742.direct_pair','historical','controls'):
                        print(endpoint,draws,r['comparison'],r['winner'],r['gain_pct'],
                              r['lower_pct_97_5'],r['upper_pct_97_5'],flush=True)
                if not repeat(entries):
                    break
            report['panels'][endpoint] = summary
    for name in (*(n for n in NAMES if n!=NOMINEE),*GROUPS):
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
