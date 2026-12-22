"""Forecast RPE1 programs from temporally aligned and reporter-matched historical tracks."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor
from scipy.spatial.distance import cdist
from superiority_time_fit import simplex_weights,mix
from superiority_time_rpe import units,normalize_history
from superiority_time_release import expected_curves,adapt
from superiority_time_replication import add_mixtures


def observations(x):
    return np.column_stack((x[:,2],x[:,2]-x[:,1],x[:,2]-x[:,0]))


def historical(donor,q,cal,obs):
    x,y,g=donor
    target_mid,target_scale=units(q); query=observations((q-target_mid)/target_scale)
    z=np.empty_like(x);state=np.empty_like(y);delta=np.empty_like(y)
    for condition in np.unique(g):
        take=g==condition;mid,scale=units(x[take])
        u=observations((x[take]-mid)/scale)
        z[take]=u-np.median(u,axis=0)
        values=(y[take]-mid)/scale;changes=(y[take]-x[take,2:3])/scale
        state[take]=values-np.nanmedian(values,axis=0);delta[take]=changes-np.nanmedian(changes,axis=0)
    query-=np.median(query,axis=0)
    full={}
    for name,response in [('level',state),('change',delta)]:
        members={k:[] for k in ('ridge','trees','neighbors')}
        for j in range(2):
            good=np.isfinite(response[:,j]);a=z[good];t=response[good,j]
            ridge=Ridge(alpha=4.).fit(a,t)
            tree=ExtraTreesRegressor(n_estimators=64,min_samples_leaf=3,random_state=31211,n_jobs=1).fit(a,t)
            near=np.argsort(cdist(query,a,'sqeuclidean'),axis=1)[:,:8]
            for k,v in [('ridge',ridge.predict(query)),('trees',tree.predict(query)),('neighbors',np.median(t[near],axis=1))]:
                pred=v*target_scale+(q[:,2] if name=='change' else target_mid)
                members[k].append(pred+np.nanmedian(obs[:,j]-pred[cal]))
        for k,values in members.items():full[name+'_'+k]=np.column_stack(values)
    return full


def local(q,cal,obs):
    v=q[:,2:3]+(q[:,2:3]-q[:,:1])/4*np.array([3.,6.])
    full={'velocity':v,'corrected_velocity':v+np.nanmedian(obs-v[cal],0),
          'persistence':np.repeat(q[:,2:3],2,axis=1),'recipient_median':np.broadcast_to(np.nanmedian(obs,0),(len(q),2))}
    full['recipient_drift']=full['persistence']+np.nanmedian(obs-q[cal,2:3],axis=0)
    mid,scale=units(q);x=observations((q-mid)/scale)
    for name in ('level','change'):
        for method in ('ridge','nearest'):
            p=[]
            for j in range(2):
                valid=np.isfinite(obs[:,j]);ref=np.flatnonzero(cal)[valid]
                t=obs[valid,j]-(q[ref,2] if name=='change' else 0)
                c=np.median(x[ref],0);s=np.maximum(x[ref].std(0),.05)
                a,b=(x[ref]-c)/s,(x-c)/s
                if method=='ridge':pred=Ridge(alpha=4).fit(a,t).predict(b)
                else:pred=np.median(t[np.argsort(cdist(b,a),axis=1)[:,:3]],axis=1)
                p.append(pred+(q[:,2] if name=='change' else 0))
            full['recipient_'+name+'_'+method]=np.column_stack(p)
    return full


def members(hist,arm,q,cal,obs):
    groups=hist['groups']
    same=np.array([g.split('/')[0]==arm.split('/')[0] for g in groups])
    full=local(q,cal,obs)
    for name,take in [('shared',np.ones(len(groups),bool)),('aligned',same if same.any() else np.ones(len(groups),bool))]:
        for k,v in historical((hist['x'][take],hist['y'][take],groups[take]),q,cal,obs).items():
            full[name+'_'+k]=v
    return full


def fit(history):
    rows=[];truth=[];groups=[]
    for arm in np.unique(history['groups']):
        take=history['groups']==arm
        donor={k:history[k][~take] for k in ('x','y','groups')}
        q,y,ids=(history[k][take] for k in ('x','y','ids'))
        ordered=sorted(range(len(q)),key=lambda i:hashlib.sha256(ids[i].encode()).digest())
        for i in range(min(4,(len(q)-1)//6)):
            cal=np.zeros(len(q),bool);cal[ordered[i*6:i*6+6]]=True
            test=~cal&np.isfinite(y).all(1)
            if not test.any() or np.isfinite(y[cal]).sum(0).min()<2:continue
            bank=members(donor,arm,q,cal,y[cal])
            # Scale loss per arm to prevent brighter fluorophores dominating model selection.
            _,scale=units(q)
            rows.append({k:v[test]/scale for k,v in bank.items()})
            truth.append(y[test]/scale);groups.extend([arm]*test.sum())
    full={k:np.concatenate([row[k] for row in rows]) for k in rows[0]}
    truth=np.concatenate(truth);groups=np.array(groups);w={}
    controls=['recipient_median','recipient_level_ridge','recipient_change_ridge','velocity']
    for name,keys in [('aligned_stack',controls+['aligned_level_ridge','aligned_change_ridge']),
                      ('shared_stack',controls+['shared_level_ridge','shared_change_ridge']),
                      ('recipient_stack',[k for k in full if k.startswith('recipient_') or k in ('persistence','velocity','corrected_velocity')])]:
        w[name]=simplex_weights({k:full[k] for k in keys},truth,groups)
    return w


def run(folder,tests):
    history=np.load(folder/'phase_history.npz')
    wx=folder/'phase_weights.json'
    if not wx.exists():wx.write_text(json.dumps(fit(history),indent=2)+'\n')
    weights=json.loads(wx.read_text())
    apc=normalize_history(np.load(folder/'apc_multi_history.npz'))
    old_weights=json.loads((folder/'rpe_multi_weights.json').read_text())
    for panel in tests:
        inputs,refs=(np.load(folder/f'{panel}_{piece}.npz') for piece in ('pilots','reference'))
        ids,groups,x,cal=(inputs[k] for k in ('ids','groups','x','cal'))
        np.testing.assert_array_equal(ids[cal],refs['ids']);np.testing.assert_array_equal(groups[cal],refs['groups'])
        full={}
        for arm in np.unique(groups):
            same=groups==arm;q=x[same];ref=cal[same];obs=refs['y'][refs['groups']==arm]
            if np.isfinite(obs).sum(0).min()<2:raise ValueError('Insufficient receiving reference outcomes '+arm)
            bank=members(history,arm,q,ref,obs)
            for k,w in weights.items():bank[k]=mix(bank,w)
            mid,scale=units(q)
            early=(q-mid)/scale
            curves,shapes=expected_curves(apc['x'],apc['y'],apc['groups'],early,None)
            previous=add_mixtures(adapt(early,ref,(obs-mid)/scale,curves,shapes),old_weights)
            bank['mitogen_clock_stack']=mid+scale*previous['conditional_horizon']
            for k,v in bank.items():full.setdefault(k,np.empty((len(x),2)))[same]=v
        names=sorted(full);path=folder/f'{panel}_predictions.npz'
        np.savez_compressed(path,ids=ids[~cal],groups=groups[~cal],methods=names,p=np.stack([full[k][~cal] for k in names]))
        receipt={'predictions':hashlib.sha256(path.read_bytes()).hexdigest(),'n':int((~cal).sum()),'methods':len(names)}
        (folder/f'{panel}_seal.json').write_text(json.dumps(receipt,indent=2)+'\n');print(panel,receipt,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('folder',type=Path);parser.add_argument('panels',nargs='+')
    a=parser.parse_args();run(a.folder,a.panels)
