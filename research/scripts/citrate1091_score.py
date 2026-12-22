"""Reselect the full historical 1080 field and 1091 controls within each patient draw."""
from pathlib import Path
import json
import sys
import numpy as np
from scripts import citrate1091 as m
from scripts.systems_citrate_auxiliary_test import extend,old

PRED='894212187a8bea7bdbefa34f858718bcc04ed7e7d89577d8ae4c2313c48acf7e'
FROZEN='fdd75227b08c1ca8f67ca8b952f8d2de65e1f30720fcf3a9990edddb03e1a30d'
PRIOR='a2f7ec4674dd6426c66504e73cd2cd9933165a8acd35346c0b888b54e8f5e70a'


def roster(names,terms,ix):
    assert len(names)==54 and names[44]=='dilution1080' and names[45:]==m.NAMES
    singles=[terms.index(k) for k in names[:-1]]
    # extend emits each control followed by its pairs with all earlier methods.
    # The last nominee appears once after its own (ineligible) mixtures.
    field,expanded=ix['eligible'],np.arange(len(terms)-1)
    groups=dict(history1080=np.arange(2882),restored=np.arange(3015),field=field,expanded=expanded,
                controls=[j for j in field if
                          all(k in m.NAMES[:-1] for k in split(terms[j]))],singles=singles)
    assert len(field)==4187 and len(expanded)==4346 and len(groups['controls'])==92
    groups.update((k,[v]) for k,v in zip(names[:-1],singles,strict=True))
    return groups


def split(term):
    return term.split('(',1)[1][:-1].split(' | ') if term.startswith('mix') else [term]


def minima(loss,weights,groups):
    scores={name:np.empty(len(weights)) for name in groups}
    for lo in range(0,len(weights),384):
        sl=slice(lo,lo+384)
        values=weights[sl]@loss
        for key,ids in groups.items():
            if len(ids)==1:
                result=values[:,ids[0]]
            elif ids[0]==0 and ids[-1]==len(ids)-1 and np.all(np.diff(ids)==1):
                result=values[:,:len(ids)].min(1)
            else:
                result=values[:,ids].min(1)
            scores[key][sl]=result
    return scores


def assess(site,packet,y,bank,previous,folder):
    d=packet['d']
    names=list(bank)
    pred=np.stack(list(bank.values()),axis=1)
    assert pred.min()>=0 and np.isfinite(pred).all()
    errors=pred-y[:,None,:]
    np.testing.assert_allclose(errors.sum(2),0.,atol=1.e-10,rtol=0.)
    terms,loss,ix=extend(d,[],names,errors)
    groups=roster(names,terms,ix)
    point=loss.mean(0)
    n=len(loss)
    assert n==previous['people'] and len(d)==previous['tumors']
    assert abs(point[:2882].min()-previous['full_minimum'])<1.e-12
    for name,value in previous['single_errors'].items():
        assert abs(point[terms.index(name)]-value)<1.e-12
    w,freq=old.sampling.schedule(n)
    selected=minima(loss,w,groups)
    trial=w@loss[:,-1]
    checks,drops=[],[]
    for name,ids in groups.items():
        winner=terms[ids[point[ids].argmin()]]
        # The inherited helper generates exact Michigan limits only for 'field'.
        # Request that schedule for every group, then restore its actual name.
        rows,omitted=old.contrast(site,'TV','field',trial,selected[name],n,freq,winner,len(ids))
        for item in rows+omitted:
            item['comparison']=name
        checks.extend(rows)
        drops.extend(omitted)
    points=[dict(site=site,method=name,loss=p,eligible=i<len(ix['eligible']))
            for i,(name,p) in enumerate(zip(terms,point,strict=True))]
    file=folder/(site+'.npz')
    with file.open('xb') as f:
        np.savez_compressed(f,loss=loss,names=terms,groups=list(groups),minima=np.stack(list(selected.values())))
    print(site,n,len(y),point[-1],selected['field'][0],flush=True)
    return points,checks,drops,m.source.digest(file)


def score(root,pin):
    m.verify(root,'freeze',FROZEN)
    m.verify(root,'score',pin)
    issued=m.record(root/'issued.json',PRED)
    assert issued['lock']==FROZEN and issued['plan']==m.PLAN and issued['source']==m.AUX
    previous=m.record(Path('results/citrate1080.json'),PRIOR)
    folder=root/'scores'
    folder.mkdir()
    checks,points,drops=[],[],[]
    files={}
    for site in m.parent.SITES:
        meta=issued['sites'][site]
        assert meta['training']==list(m.base.sources(site))
        packet,y,ids=m.base.load(root,site)
        bank=m.previous(root,site,ids)
        with np.load(m.checked(root/(site+'.npz'),meta['file'])) as f:
            np.testing.assert_equal(f['rows'],ids)
            np.testing.assert_equal(f['names'],m.NAMES)
            bank.update(zip(m.NAMES,f['pred'],strict=True))
        a,b,c,files[site]=assess(site,packet,y,bank,previous[site],folder)
        points.extend(a)
        checks.extend(b)
        drops.extend(c)
    decisions={k:old.decision(checks,[k]) for k in ('field','expanded','history1080','restored',
                         'controls','singles','dilution1080','no_kentucky1091','shuffled1091')}
    decisions['attribution']=old.decision(checks,['field',*m.NAMES[:-1]])
    for tag,table in [('summary',checks),('points',points),('omissions',drops)]:
        files[tag]=old.archive_csv(folder/(tag+'.csv.gz'),table)
    out=folder/'assessment.json'
    with out.open('x') as f:
        json.dump(dict(study=1091,issued=PRED,lock=pin,prior=PRIOR,files=files,decisions=decisions,
                       comparisons=len(checks),omissions=len(drops),points=len(points)),f,indent=2)
    print(m.source.digest(out))


if __name__=='__main__':
    score(Path(sys.argv[1]).resolve(),sys.argv[2])
