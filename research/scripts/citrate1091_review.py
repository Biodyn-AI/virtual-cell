"""Refit each arm and recheck all person losses and comparisons independently."""
from itertools import combinations
from pathlib import Path
import csv
import gzip
import json
import sys
import numpy as np
from scripts import citrate1091_score as score
from scripts import citrate1072_verify as v
from scripts.citrate1091_score import m

ASSESSMENT='2b271c49728c05afe71f8a10436653b7a2c7b1b0542bbf94663edbb141a37e76'


def members(terms,names):
    wanted=set(names)
    for a,b in combinations(names,2):
        wanted.update(f'mix{w}({a} | {b})' for w in (25,50,75))
    return [i for i,t in enumerate(terms) if t in wanted]


def audit(site,root,samples,labels,ids,aux,issued,scores,tables):
    meta=issued['sites'][site]
    other={s:labels[s] for s in m.base.sources(site)}
    assert list(other)==meta['training']
    prior=m.previous(root,site,ids)
    anchor=prior['calibrate1072']
    new,_=m.transfer(samples,other,site,aux,anchor)
    mutated=(aux[0],aux[1][:,::-1],aux[2],aux[3])
    counter,_=m.transfer(samples,other,site,mutated,anchor)
    np.testing.assert_array_equal(new['no_kentucky1091'],counter['no_kentucky1091'])
    with np.load(v.signed(root/(site+'.npz'),meta['file'])) as f:
        np.testing.assert_array_equal(f['rows'],ids)
        np.testing.assert_array_equal(f['pred'],np.stack(list(new.values())))
        low=np.minimum(f['simple'],f['scaled'])
        high=np.maximum(f['simple'],f['scaled'])
        bounded=f['bounded']
        assert np.all((bounded>=low)&(bounded<=high))
        at_limit=float(np.mean((bounded==low)|(bounded==high)))
    bank={**prior,**new}
    names=list(bank)
    donors=samples[site]['d']
    terms,loss=v.field(names,np.stack(list(bank.values())),labels[site],donors)
    pos={name:i for i,name in enumerate(terms)}
    idx=list(range(53))
    groups={'history1080':members(terms,names[:44]),'restored':members(terms,names[:45]),
            'controls':members(terms,names[45:53]),'field':members(terms,names[:-1]),
            'expanded':[k for k,t in enumerate(terms) if t!='tails1091'],'singles':idx}
    groups.update((names[i],[i]) for i in idx)
    n=len(loss)
    w,freq=v.schedule(n)
    trial=w@loss[:,pos['tails1091']]
    points=[r for r in tables['points'] if r['site']==site]
    assert len(terms)==len(pos)==len(points)
    err=v.close([float(r['loss']) for r in points],[loss[:,pos[r['method']]].mean() for r in points])
    with np.load(v.signed(root/'scores'/(site+'.npz'),scores['files'][site])) as f:
        ref=f['minima']
        ids={k:j for j,k in enumerate(f['groups'])}
        err=max(err,v.close(f['loss'],loss[:,[pos[k] for k in f['names']]]))
    rows={(r['comparison'],int(r['draws']),float(r['margin'])):r for r in tables['summary'] if r['site']==site}
    drops={(r['comparison'],int(r['omitted'])):r for r in tables['omissions'] if r['site']==site}
    pct=0.
    for key,ix in groups.items():
        subset=loss[:,ix]
        best=np.concatenate([(sub@subset).min(1) for sub in np.array_split(w,97)])
        err=max(err,v.close(best,ref[ids[key]]))
        for i in range(n):
            row=drops.pop((key,i))
            recorded=[float(row[k]) for k in ('loss','best','gain','gain02','gain05')]
            t,r=trial[i+1],best[i+1]
            err=max(err,v.close(recorded,[t,r,r-t,.98*r-t,.95*r-t]))
        for size in ([16384,65536,6435] if n==8 else [16384,65536]):
            sl=slice(-size,None) if size==6435 else slice(n+1,n+1+size)
            for margin in (0.,.02,.05):
                row=rows.pop((key,size,margin))
                assert int(row['competitors'])==len(ix) and pos[row['winner']] in ix
                gain=best*(1.-margin)-trial
                err=max(err,v.close(best[0],loss[:,pos[row['winner']]].mean()),
                        v.close(float(row['gain']),gain[0]),v.close(float(row['min_omit']),gain[1:n+1].min()))
                pct=max(pct,v.close(float(row['gain_pct']),100*gain[0]/best[0]))
                for k,values in [('',gain),('_pct',100*gain/best)]:
                    limits=v.interval(values[sl],freq if size==6435 else None)
                    observed=[float(row[t+l+k]) for l in ['95','975','99375'] for t in ['lower','upper']]
                    gap=v.close(limits,observed)
                    if k:
                        pct=max(pct,gap)
                    else:
                        err=max(err,gap)
    assert not drops and not rows
    return dict(absolute=err,percentage_points=pct,at_limit=at_limit,groups=len(groups),methods=len(terms))


def run(root,pin):
    m.verify(root,'review',pin)
    m.verify(root,'freeze',score.FROZEN)
    issued=m.record(root/'issued.json',score.PRED)
    scores=m.record(root/'scores'/'assessment.json',ASSESSMENT)
    m.verify(root,'score',scores['lock'])
    assert scores['issued']==score.PRED
    tables={}
    for tag in ('summary','points','omissions'):
        with gzip.open(v.signed(root/'scores'/(tag+'.csv.gz'),scores['files'][tag]),'rt') as f:
            tables[tag]=list(csv.DictReader(f))
        assert len(tables[tag])==scores['comparisons' if tag=='summary' else tag]
    aux=m.source.collect(root)
    packets,labels,ids={},{},{}
    for site in m.parent.SITES:
        packets[site],labels[site],ids[site]=m.base.load(root,site)
    checks={}
    for site in m.parent.SITES:
        checks[site]=audit(site,root,packets,labels,ids[site],aux,issued,scores,tables)
        print(site,checks[site],flush=True)
    for decision in scores['decisions'].values():
        rows=[r for r in tables['summary'] if r['comparison'] in decision['keys']
              and r['method']=='sample' and float(r['margin'])==0]
        good=[site for site in m.parent.SITES if all(min(float(r[k]) for k in ('gain','lower975','min_omit'))>0
              for r in rows if r['site']==site)]
        bad=[site for site in m.parent.SITES if any(float(r['upper975'])<0 for r in rows if r['site']==site)]
        assert good==decision['favorable'] and bad==decision['adverse']
        assert ('Michigan' in good and len(good)>=2 and not bad)==decision['passes']
    with (root/'review.json').open('x') as out:
        json.dump(dict(study=1091,lock=pin,scores=ASSESSMENT,panels=checks,decisions=True),out,indent=2)


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve(),sys.argv[2])
