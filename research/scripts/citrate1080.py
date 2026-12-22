"""Reciprocal paired coverage model for conditional citrate compositions."""
import json
from pathlib import Path
import sys
import numpy as np
from scripts import citrate1056 as base
from scripts import citrate1072 as parent
from scripts.systems_citrate_auxiliary_test import checked, record, extend

PIN='c4319acf629d6233df610612d595b513aec2236b2bef1a3c0801689bdd108a47'


def precursor(x):
    return np.column_stack([x[:,0]+x[:,1]/3,2*(x[:,1]+x[:,2])/3,x[:,2]/3+x[:,3]])


def constrained(a,b,m):
    """Solve (1-sa)(1-sb)=1-m in positive masses, using the smaller root."""
    u,v=a[:,1:].sum(1),b[:,1:].sum(1)
    if np.any(u+v<=0) or np.any(m<=0) or np.any(m>1):
        raise ValueError('Unidentified mixture')
    scale=2*m/(u+v+np.sqrt((u-v)**2+4*u*v*(1-m)))
    first,second=a*scale[:,None],b*scale[:,None]
    first[:,0]=np.maximum(0,1-scale*u)
    second[:,0]=np.maximum(0,1-scale*v)
    z=np.zeros((len(a),7))
    for k in range(3):
        z[:,k:k+5]+=first[:,[k]]*second
    np.testing.assert_allclose(z[:,1:].sum(1),m,atol=1.e-12)
    return z[:,1:],scale


def chemical(x,mode):
    # Reverse the existing fixed 0.02 pedestal, keeping the flat-signal flag.
    profiles=[]
    for group in np.split(x,[4,9,15,19,24,30],axis=1):
        positive=.02*(group[:,:-1]/group[:,[-1]])**2
        profiles.append(np.c_[np.maximum(0.,1-positive.sum(1)),positive])
    def pair(j):
        a,b=profiles[j],profiles[j+3]
        if mode=='primary':
            return a
        if mode=='both':
            return (a+b)/2
        return np.where(b[:,[0]]<1.,(a+b)/2,a)
    m=profiles[-1][:,1]
    result,_=constrained(precursor(pair(0)),pair(1),m)
    return result/m[:,None]


def transfer(packets,labels,target):
    sites=base.sources(target)
    if target not in parent.SITES or set(labels)!=set(sites):
        raise ValueError('Only other-program measurements may be used for training')
    test=packets[target]
    train={k:np.concatenate([packets[s][k] for s in sites]) for k in test}
    counts=np.concatenate([np.equal.outer(packets[s]['d'],packets[s]['d']).sum(1) for s in sites])
    weights=train['m']/counts
    weights/=weights.sum()
    y=np.concatenate([labels[s] for s in sites])/train['m'][:,None]
    np.testing.assert_allclose(y.sum(1),1.,atol=1.e-9)
    a,b=np.sqrt(train['known']),np.sqrt(test['known'])
    pole=np.full((1,6),1/np.sqrt(6.))
    truth=base.transport(a,pole,base.logmap(a,np.sqrt(y)))
    matrices=[]
    for kernel in ['linear','gaussian']:
        gram=base.paired(train['t'],train['r'],train['t'],train['r'],kernel)
        cross=base.paired(test['t'],test['r'],train['t'],train['r'],kernel)
        matrices.append(base.ridge(gram,cross,weights,np.eye(len(y))))
    def prior(packet,mode):
        if mode=='unscaled':
            x,z=packet['chemistry'],packet['chemistry']-packet['contrast']
        else:
            x,z=chemical(packet['t'],mode),chemical(packet['r'],mode)
        if mode=='rotate':
            x,z=np.roll(x,1,1),np.roll(z,1,1)
        root=np.sqrt(z.clip(0))
        return base.transport(root,pole,base.logmap(root,np.sqrt(x.clip(0))))
    def change(vec):
        return base.expmap(b,base.transport(pole,b,vec))
    predictions={'direct':chemical(test['t'],'adaptive')}
    for name,mode,strength in [('no_chem','adaptive',0.),('full','adaptive',1.),
                               ('unscaled','unscaled',.5),('rotate','rotate',.5),
                               ('primary','primary',.5),('both','both',.5),
                               ('dilution1080','adaptive',.5)]:
        reference,query=prior(train,mode),prior(test,mode)
        if name=='full':
            predictions['no_residual']=change(query)
        residual=truth-strength*reference
        predictions[name]=np.mean([change(strength*query+k@residual) for k in matrices],axis=0)
    return {name:x*test['m'][:,None] for name,x in predictions.items()}


def issue(root):
    folder=root/'isotopes'
    folder.mkdir(exist_ok=True)
    visible,labels,roster={},{},{}
    for site in parent.SITES:
        visible[site],labels[site],roster[site]=base.load(root,site)
    meta={}
    for site in parent.SITES:
        source={s:labels[s] for s in base.sources(site)}
        bank=transfer(visible,source,site)
        pred=np.stack(list(bank.values()))
        assert np.isfinite(pred).all() and pred.min()>=0
        np.testing.assert_allclose(pred.sum(2)-visible[site]['m'],0.,atol=1.e-10)
        path=folder/(site+'.npz')
        with path.open('xb') as f:
            np.savez_compressed(f,rows=roster[site],names=list(bank),pred=pred)
        meta[site]=dict(sha256=parent.digest(path),training=list(source))
    with (folder/'issued.json').open('x') as out:
        json.dump(dict(sites=meta,code=parent.digest(Path(__file__))),out,indent=2)


def score(root):
    folder=root/'isotopes'
    previous=root.parent/'2026-12-21-citrate-1072'
    prior=record(previous/'issued.json',PIN)
    receipt=json.loads((folder/'issued.json').read_text())
    assert receipt['code']==parent.digest(Path(__file__))
    report={}
    for site in parent.SITES:
        packet,y,rows=base.load(root,site)
        with np.load(checked(previous/(site+'_pred.npz'),prior['sites'][site]['sha256'])) as old:
            np.testing.assert_equal(rows,old['rows'])
            np.testing.assert_equal(old['names'],parent.NAMES)
            earlier=old['pred']
        with np.load(checked(folder/(site+'.npz'),receipt['sites'][site]['sha256'])) as new:
            np.testing.assert_equal(rows,new['rows'])
            names=list(parent.NAMES)+list(new['names'])
            errors=np.vstack([earlier,new['pred']]).transpose(1,0,2)-y[:,None,:]
        methods,loss,group=extend(packet['d'],[],names,errors)
        incumbent,old_loss,_=extend(packet['d'],[],list(parent.NAMES),errors[:,:len(parent.NAMES)])
        assert methods[-1]=='dilution1080'
        avg=loss.mean(0)
        leader=group['eligible'][avg[group['eligible']].argmin()]
        wins={}
        for name in ['no_chem','calibrate1072','unscaled',methods[leader]]:
            rival=loss[:,methods.index(name)]
            idx=np.random.default_rng(1080).integers(len(rival),size=(65536,len(rival)))
            gain=1-loss[idx,-1].mean(1)/rival[idx].mean(1)
            wins[name]=dict(point=1-avg[-1]/rival.mean(),paired_975_fixed=np.quantile(gain,[.0125,.9875]).tolist())
        report[site]=dict(people=len(loss),tumors=len(rows),full_count=len(group['eligible']),
                          historical_minimum=old_loss.mean(0).min(),historical_count=len(incumbent),
                          historical_name=incumbent[old_loss.mean(0).argmin()],
                          full_winner=methods[leader],full_minimum=avg[leader],
                          single_errors={k:avg[methods.index(k)] for k in names},comparisons=wins)
        np.savez_compressed(folder/(site+'_loss.npz'),methods=methods,loss=loss)
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    {'issue':issue,'score':score}[sys.argv[1]](Path(sys.argv[2]))
