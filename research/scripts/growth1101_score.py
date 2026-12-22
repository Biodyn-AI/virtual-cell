"""Keep the full historical 1087 bank, then compare the rare-pair sampling rules."""
from itertools import combinations
import json
from pathlib import Path
import sys
import numpy as np
from scripts import growth1101 as fit
from scripts.growth1101 import ROOT,checked,lock,digest,write
from scripts.growth1087_score import old,previous,base

PLAN = '398a011821fe8c59a429d570c359010d35d9009bea1351cf3d1c7cca20ef2a95'
PRIMARY = '41c559ef78b1e823ee911c13da62cb35e50747c821570e85835dce00eb66dc8d'
VERIFIED = 'ea05f1c6bcc486d1dcd8c86c3fe2009d3f8f6ed927d5b30d6377f5f166521a7f'
AUDIT = '83d7135775876bb360d646e37f656af9efb893a443cc5dd28876e320c3a06cd0'
KEYS = ['previous_purged','previous_six','purged','six','all','new']
REF = ['direct','stack','conditional','gate']
FIXED = list(range(5))+list(range(15,19))


def authenticate(root,pin):
    checked(fit.PLAN,PLAN)
    receipt = json.loads(checked(root/'issued.json',pin).read_text())
    assert receipt['plan']==PLAN and receipt['study']==1101 and receipt['parent']==fit.PARENT
    assert receipt['names']==fit.NAMES and receipt['fits']==fit.FITS
    lock(root,'issue',receipt['lock'])
    for name,value in receipt['files'].items():
        checked(root/name,value)
    main = json.loads(checked(ROOT/'scores/summary.json',PRIMARY).read_text())
    review = json.loads(checked(ROOT/'verification.json',VERIFIED).read_text())
    assert main['issued']==fit.PARENT and main['outcomes']==old.SCORED
    assert review['main_verified'] and review['scores']==PRIMARY
    assert json.loads(checked(ROOT/'audit.json',AUDIT).read_text())['verified']==VERIFIED
    return main,review


def references():
    values = []
    for path,pin in [(ROOT,fit.PARENT),(ROOT/'conditional',json.loads(checked(ROOT/'verification.json',VERIFIED).read_text())['conditional'])]:
        proof = json.loads(checked(path/'issued.json',pin).read_text())
        with np.load(checked(path/'predictions.npz',proof['files']['predictions.npz'])) as f:
            if values:
                np.testing.assert_array_equal(ids,f['ids'])
            ids = f['ids']
            values.extend(f['values'][:,proof['names'].index(k)] for k in REF if k in proof['names'])
    return ids,np.column_stack(values)


def bank(x,past):
    pairs = list(combinations(range(5),2))
    names = fit.NAMES[:5]+[fit.NAMES[i]+'+'+fit.NAMES[j] for i,j in pairs]+REF+fit.NAMES[-1:]
    return names,np.column_stack([x[:,:5],*[(x[:,i]+x[:,j])/2 for i,j in pairs],past,x[:,-1]])


def earlier(a,b,complete):
    strict = np.minimum(a[:,:45].min(1),b.min(1))
    return np.column_stack([strict,np.minimum(strict,a[:,45:54].min(1)),np.minimum(complete,b[:,4])])


def fields(values,past):
    local = values[:,:15].min(1,keepdims=True)
    return np.column_stack([past[:,:2],np.minimum(past,local),local])


def panel(root,key,rows,y,p,labels,main,review):
    tag = 'experiment' if key.endswith('experiment') else 'date'
    tags,w = old.omissions(rows,tag)
    nd = len(tags)
    loss = abs(p-y[:,None])
    sampled = np.vstack([w@loss,*(z@loss for z in old.draws(rows,tag,2048))])
    del w
    name = key+'.npz'
    with np.load(checked(ROOT/'scores'/name,main['files'][name])) as f, np.load(
             checked(ROOT/'conditional'/name,review['files'][name])) as h:
        assert tags==f['omissions'].tolist()==h['omissions'].tolist()
        assert h['groups'][5]=='all'
        a,b = f['sampled'],h['sampled']
        np.testing.assert_allclose(sampled[:,15:19],np.column_stack([a[:,1],b[:,[0,4,1]]]),rtol=0.,atol=2.e-10)
        before = earlier(a,b,b[:,4]+h['gains'][:,5])
        old_names = f['names'].tolist()[:45]+h['names'].tolist()
        costs = np.r_[a[0,:45],b[0]]
        six_names = old_names+f['names'].tolist()[45:54]
        six_costs = np.r_[costs,a[0,45:54]]
    prior_winners = [old_names[costs.argmin()],six_names[six_costs.argmin()]]
    prior_winners += [review['panels'][key]['groups']['all']['winner'] if before[0,2]<b[0,4] else 'conditional']
    new = labels[sampled[0,:15].argmin()]
    chosen = fields(sampled,before)
    winners = prior_winners[:2]+[prior_winners[i] if before[0,i]<=chosen[0,5] else new for i in range(3)]+[new]
    winners += [labels[i] for i in FIXED]
    deltas = np.column_stack([chosen,sampled[:,FIXED]])-sampled[:,[-1]]
    err = loss[:,FIXED]-loss[:,[-1]]
    draws = np.vstack([z@err for z in old.draws(rows,tag,32768)])
    keys = KEYS+[labels[i] for i in FIXED]
    report = dict(wells=len(rows),pairs=rows.pair.nunique(),mae=sampled[0,-1],omissions=nd-1,
                  draws=len(sampled)-nd,fixed_draws=len(draws),groups={},screen={})
    for j,key_j in enumerate(keys):
        cost = sampled[0,-1]+deltas[0,j]
        item = dict(mae=cost,pct=100*deltas[0,j]/cost,winner=winners[j],**previous.describe(deltas[:,j],nd))
        if j>=6:
            item['fixed_ci'] = old.stats(draws[:,j-6])
        report['groups'][key_j] = item
    for j,label in enumerate(labels[:15]):
        report['screen'][label] = dict(mae=sampled[0,j],
            **{k:previous.describe(before[:,i]-sampled[:,j],nd) for i,k in enumerate(KEYS[:2])})
    np.savez_compressed(root/'scores'/name,sampled=sampled,gains=deltas,fixed_draws=draws,
                        omissions=tags,names=labels,groups=keys)
    print(key,report['mae'],winners[:5],deltas[0,:6],flush=True)
    return report


def run(root,issued,score_lock):
    lock(root,'score',score_lock)
    main,review = authenticate(root,issued)
    ids,past = references()
    with np.load(root/'predictions.npz') as f:
        np.testing.assert_array_equal(f['ids'],ids)
        labels,p = bank(f['values'],past)
    folder = root/'scores'
    folder.mkdir()
    reader = base.release('nci_unmeasured_scored',old.SCORED,manifest='release.sha256')
    panels,start = {},0
    for site in ('FF','FG'):
        rows = base.roster(site,'held')
        sl = slice(start,start+len(rows))
        start += len(rows)
        np.testing.assert_array_equal(rows.center,ids[sl])
        with np.load(reader('held/'+site+'_outcomes.npz')) as f:
            np.testing.assert_array_equal(f['ids'],rows.center)
            y = f['values']
        count = rows.groupby('pair').line.transform('nunique').to_numpy()
        for view,j in [('date',count>0),('experiment',count>0),('single',count==1),('multiple',count>1)]:
            k = site+'_'+view
            panels[k] = panel(root,k,rows[j],y[j],p[sl][j],labels,main,review)
    def passes(keys,interval):
        return all(item['negative']==0 and item[interval]['0.975'][0]>0
                   for k in keys for s in ('FF_date','FG_date') for item in [panels[s]['groups'][k]])
    files = {f.name:digest(f) for f in sorted(folder.glob('*.npz'))}
    write(folder/'summary.json',dict(study=1101,issued=issued,lock=score_lock,prior=VERIFIED,outcomes=old.SCORED,
          files=files,panels=panels,passed=passes(['purged','six'],'ci'),matched=passes(['direct','sham'],'fixed_ci')))


if __name__=='__main__':
    run(Path(sys.argv[1]),*sys.argv[2:])
