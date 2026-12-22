"""Cross-assay tissue and protein-covariance transfer with untouched antibody-pilot recipients."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import sys

import numpy as np
from scipy import linalg, optimize, special, stats

from multitask_protein import base_forecasts, bootstrap, choose_weights, order_accuracy, sha


def split_new(names):
    order = sorted(range(len(names)), key=lambda i: hashlib.sha256(
        f'superiority-protein-rppa-v1/{names[i]}'.encode()).digest())
    panel = np.full(len(names), 'B', dtype='U1')
    panel[order[::2]] = 'A'
    return panel


def historical_anchor(y, tissue, query, strength):
    mean = np.nanmean(y, axis=0)
    ans = np.tile(mean, (len(query), 1))
    for label in np.intersect1d(tissue, query):
        rows = y[tissue == label]
        ans[query == label] = (np.nansum(rows, axis=0) + strength * mean) / (np.isfinite(rows).sum(0) + strength)
    return ans


def orthogonal_shrink(value, basis, weights):
    return ((value @ basis) * weights) @ basis.T


def registry(source):
    import pandas as pd
    meta = pd.read_csv(source/'Model.csv')
    meta = meta[meta.EngineeredModel.isna() & (meta.ModelType == 'Cell Line')].dropna(
        subset=['CCLEName', 'SangerModelID', 'PatientID', 'OncotreeLineage'])
    meta = meta.drop_duplicates('CCLEName', keep=False).drop_duplicates('SangerModelID', keep=False)
    mapping = pd.read_csv(source/'procan-metadata.tsv', sep='\t')
    meta = meta.merge(mapping, left_on='SangerModelID', right_on='SIDM', validate='one_to_one')
    return meta.sort_values('ModelID').drop_duplicates('PatientID')


def dia_rows(path, projects, targets):
    """Select named rows before converting any numbers, including at the later scoring stage."""
    import csv
    index = {x:i for i,x in enumerate(projects)}
    if len(index) != len(projects):
        raise ValueError('Repeated original DIA model')
    values = np.full((len(index), len(targets)), np.nan)
    seen = set()
    with path.open() as stream:
        r = csv.reader(stream, delimiter='\t')
        headers = [x.split(';')[0] for x in next(r)]
        pos = [headers.index(k) for k in targets]
        for row in r:
            key = row[0]
            if key in index:
                if key in seen: raise ValueError('Duplicate original DIA row')
                seen.add(key)
                values[index[key]] = [float(row[j]) if row[j] not in ('','NA','NaN') else np.nan for j in pos]
    if seen != set(index): raise ValueError('DIA model absent')
    return values


def prepare(folder, old, mode):
    import pandas as pd
    meta = registry(old/'source')
    previous = pd.read_csv(old/'cohort.tsv',sep='\t')
    rppa = pd.read_csv(folder/'source/CCLE_RPPA_20181003.csv',index_col=0)
    paired = meta[meta.CCLEName.isin(rppa.index)]
    before = paired.PatientID.isin(previous.PatientID)
    new = paired[~before].copy()
    new['panel'] = split_new(new.PatientID.values)
    extra = meta[~meta.PatientID.isin(set(previous.PatientID) | set(paired.PatientID))]
    original = np.load(old/'training_inputs.npz')
    t0 = original['targets']
    mode_dir = folder/mode
    mode_dir.mkdir(exist_ok=True)
    if mode == 'rppa':
        annotation = pd.read_csv(folder/'source/CCLE_RPPA_Ab_info_20181226.csv')
        if set(rppa.columns) != set(annotation.Antibody_Name):
            raise ValueError('Incomplete antibody annotation')
        antigen = set(re.findall(r'[A-Za-z0-9._-]+', ' '.join(annotation.Target_Genes.dropna().astype(str)).upper()))
        uni = pd.read_csv(folder/'source/uniprot_human.tsv',sep='\t',dtype=str).dropna()
        mapping = dict(zip(uni.iloc[:,0], uni.iloc[:,1].str.upper()))
        targets = np.asarray([a for a in t0 if a in mapping and mapping[a] not in antigen])
        train = paired[before].copy()
        train['panel'] = 'historical'
        table = pd.concat((train, new))
        features = rppa.loc[train.CCLEName].to_numpy(dtype=float)
        mu, sd = features.mean(axis=0), features.std(axis=0)
        _,_,columns = linalg.qr((features-mu)/np.maximum(sd,1e-8), mode='economic',pivoting=True)
        pilots = rppa.columns.to_numpy(dtype=str)[columns[:64]]
        x = features[:,columns[:64]]
        xnew = rppa.loc[new.CCLEName,pilots].to_numpy(dtype=float)
        y = dia_rows(old/'source/procan8498.tsv',train.Project_Identifier.tolist(),targets)
        batches = train.PatientID.to_numpy(dtype=str)
        held_batch = new.PatientID.to_numpy(dtype=str)
        held_panel = new.panel.to_numpy(dtype=str)
        order = sorted(range(len(batches)),key=lambda i: hashlib.sha256(('protein-history/'+batches[i]).encode()).digest())
        folds = np.empty(len(batches),dtype=int)
        folds[order] = np.arange(len(order)) % 4
        tissue = train.OncotreeLineage.to_numpy(dtype=str)
        held_tissue = new.OncotreeLineage.to_numpy(dtype=str)
        donors = new.PatientID.to_numpy(dtype=str)
        history_donors = batches
        yids = new.Project_Identifier.to_numpy(dtype=str)
        table[['ModelID','PatientID','Project_Identifier','OncotreeLineage','panel']].to_csv(mode_dir/'cohort.tsv',sep='\t',index=False)
    else:
        targets, pilots = t0, original['landmarks']
        x,y,xnew,tissue,held_tissue,folds,batches,held_batch,donors,history_donors = (
            original[k] for k in ('x','y','xtest','tissue','test_tissue','folds','batches','test_batches','test_groups','groups'))
        lookup = dict(zip(meta.PatientID, meta.Project_Identifier))
        yids = [lookup[k] for k in donors]
        held_panel = np.full(len(donors),'old')
    if set(extra.PatientID) & (set(donors) | set(history_donors)): raise ValueError('Extra history overlaps recipients')
    if mode == 'rppa':
        lookup_antigen = dict(zip(annotation.Antibody_Name, annotation.Target_Genes))
        selected_antigens = set(re.findall(r'[A-Za-z0-9._-]+', ' '.join(str(lookup_antigen[k]) for k in pilots).upper()))
        import csv
        with (old/'source/procan8498.tsv').open() as stream:
            available = [k.split(';')[0] for k in next(csv.reader(stream, delimiter='\t'))[1:]]
        bridge = np.array([a for a in available if mapping.get(a, '') in selected_antigens and a not in targets])
        hprojects = train.Project_Identifier.tolist()
    else:
        bridge = pilots
        hprojects = [lookup[k] for k in history_donors]
    z = dia_rows(old/'source/procan8498.tsv',hprojects,bridge)
    az = dia_rows(old/'source/procan8498.tsv',extra.Project_Identifier.tolist(),bridge)
    eligible = (np.isfinite(z).mean(0) >= .6) & (np.nanstd(z,axis=0) > .05)
    z, az, bridge = z[:,eligible],az[:,eligible],bridge[eligible]
    ay = dia_rows(old/'source/procan8498.tsv',extra.Project_Identifier.tolist(),targets)
    np.savez_compressed(mode_dir/'inputs.npz', x=x,y=y, xt=xnew, t=tissue,tt=held_tissue,
                        folds=folds, batches=batches, tb=held_batch, donor=donors, history=history_donors,
                        ay=ay, at=extra.OncotreeLineage.to_numpy(dtype=str), aux=extra.PatientID.to_numpy(dtype=str),
                        z=z,az=az,bridge=bridge,panel=held_panel, project=np.array(yids), target=targets, pilot=pilots)
    print(mode, x.shape, y.shape, ay.shape, xnew.shape,flush=True)


def normalized_pilots(x,q,rank):
    center = np.nanmedian(x,axis=0)
    train = np.where(np.isfinite(x),x,center)
    new = np.where(np.isfinite(q),q,center)
    if rank:
        xx, qq = [], []
        for j in range(x.shape[1]):
            s = np.sort(train[:,j])
            def transform(z):
                quantile = (np.searchsorted(s,z,'left') + np.searchsorted(s,z,'right'))/(2*len(s))
                return special.ndtri(np.clip(quantile,.5/len(s),1-.5/len(s)))
            xx.append(transform(train[:,j])); qq.append(transform(new[:,j]))
        return np.array(xx).T, np.array(qq).T
    mean, sd = train.mean(0),np.maximum(train.std(0),1e-8)
    return (train-mean)/sd,(new-mean)/sd


def normal_response(all_y):
    finite=np.isfinite(all_y).sum(axis=0)
    r=stats.rankdata(all_y,axis=0,method='average',nan_policy='omit')
    fitted=special.ndtri((r-.5)/finite)
    sort=np.sort(all_y,axis=0)
    def inverse(pred):
        p=special.ndtr(np.clip(pred,-6,6))
        i=np.clip(p*finite-.5,0,finite-1)
        lo=np.floor(i).astype(int); hi=np.ceil(i).astype(int)
        return np.take_along_axis(sort,lo,axis=0)*(1-i+lo)+np.take_along_axis(sort,hi,axis=0)*(i-lo)
    return fitted,inverse


def store_forest(forest, basis, state, leaf):
    state['basis']=basis
    trees=[tree.tree_ for tree in forest.estimators_]
    offsets=np.cumsum([0]+[tree.node_count for tree in trees[:-1]])
    prefix=f'trees{leaf}_'
    state[prefix+'roots']=offsets
    for name in ('feature','threshold','children_left','children_right','value'):
        arrays=[]
        for offset,tree in zip(offsets,trees):
            field=getattr(tree,name)
            if name.startswith('children_'):
                field=np.where(field>=0,field+offset,-1)
            if name=='value':field=field[:,:,0]
            arrays.append(field)
        state[prefix+name]=np.concatenate(arrays)


def forest_prediction(features,state,leaf):
    prefix=f'trees{leaf}_'
    roots=state[prefix+'roots']
    field=state[prefix+'feature'];threshold=state[prefix+'threshold']
    left=state[prefix+'children_left'];right=state[prefix+'children_right']
    value=state[prefix+'value']
    # sklearn checks split thresholds against float32 features during prediction.
    x=features.astype(np.float32)
    rows=np.arange(len(x))
    totals=np.zeros((len(x),value.shape[1]))
    for root in roots:
        nodes=np.full(len(x),root)
        active=left[nodes]>=0
        while active.any():
            pos=nodes[active]
            go_left=x[rows[active],field[pos]]<=threshold[pos]
            nodes[active]=np.where(go_left,left[pos],right[pos])
            active=left[nodes]>=0
        totals+=value[nodes]
    return (totals/len(roots))@state['basis'].T


def banks(x,y,t,q,tt,ay,at,z,az,forest_state=None,capture=None):
    all_y=np.vstack([y,ay]); all_t=np.r_[t,at]
    scale=np.maximum(np.nanstd(y,axis=0),1e-8)
    bank={k:v for k,v in base_forecasts(x,y,t,q,tt).items()}
    bank['extra_tissue']=historical_anchor(all_y,all_t,tt,8)
    for rank in (False,True):
        xx,qq=normalized_pilots(x,q,rank)
        k=xx@xx.T/xx.shape[1]; kq=qq@xx.T/xx.shape[1]
        d=np.maximum(0,np.diag(k)[:,None]+np.diag(k)-2*k)
        dq=np.maximum(0,np.mean(qq**2,axis=1)[:,None]+np.diag(k)-2*kq)
        width=np.median(d[np.triu_indices(len(k),1)])
        rr,rrq=np.exp(-d/width),np.exp(-dq/width)
        same=(t[:,None]==t); sameq=(tt[:,None]==t)
        def smoother(kernel,new,penalty):
            return linalg.solve(kernel+penalty*np.eye(len(k)),new.T,assume_a='pos').T
        maps={}
        for family,k1,k2 in [('linear',k,kq),('gauss',rr,rrq),
                ('tissue',k+.5*same,kq+.5*sameq),
                ('interaction',.5*k+.5*rr+.35*same+.35*k*same,.5*kq+.5*rrq+.35*sameq+.35*kq*sameq)]:
            for penalty in (1,5):
                maps[f'{family}_{penalty}']=smoother(k1,k2,penalty)
        if not rank:
            for extended in (False,True):
                sy, st, sz = (all_y, all_t, np.vstack((z,az))) if extended else (y,t,z)
                # Center both assays by lineage. Learn the route from external landmarks
                # to internal landmarks on pairs, then the native-proteome map on history.
                ab = historical_anchor(sz,st,st,8)
                aa = historical_anchor(sy,st,st,8)
                sdz = np.maximum(np.nanstd(sz,axis=0),.05)
                zz = np.nan_to_num((sz-ab)/sdz)
                zz /= np.maximum(np.isfinite(sz).mean(0),.5)
                yz = np.nan_to_num(sy-aa)/np.maximum(np.isfinite(sy).mean(0),.5)
                znew = maps['interaction_1'] @ zz[:len(x)]
                prior = historical_anchor(sy,st,tt,8)
                for penalty in (1,5):
                    coef=linalg.solve(zz.T@zz+np.eye(zz.shape[1])*zz.shape[1]*penalty,zz.T@yz,assume_a='pos')
                    bank[f"bridge_{'extra' if extended else 'paired'}_{penalty}"]=prior+znew@coef
        for transform in (False,True):
            if transform:
                outcome, inverse = normal_response(all_y)
                s=np.ones(y.shape[1])
            else:
                outcome=all_y
                inverse=lambda v:v
                s=scale
            # Auxiliary cells supply the cross-protein covariance and a lineage anchor.
            # Only paired cells contribute the regression between pilot and residual.
            anchor=historical_anchor(outcome,all_t,all_t,8)
            receiving=historical_anchor(outcome,all_t,tt,8)
            residual=np.nan_to_num((outcome-anchor)/s)
            coverage=np.maximum(.5,np.isfinite(outcome[:len(y)]).mean(0))
            residual[:len(y)]/=coverage
            gram=residual@residual.T
            count=min(64,len(residual)-1)
            eig, vec=linalg.eigh(gram,subset_by_index=[len(gram)-count,len(gram)-1])
            basis=(residual.T@vec[:,::-1])/np.sqrt(np.maximum(eig[::-1],1e-8))
            if not rank and not transform:
                cross=xx.T@residual[:len(y)]
                cov=cross@cross.T
                _, components=linalg.eigh(cov)
                for dim in (8,24,48):
                    v=components[:,-dim:]
                    proj=xx@v
                    beta=linalg.solve(proj.T@proj + 8*np.eye(dim),proj.T@residual[:len(y)],assume_a='pos')
                    bank[f'pls_svd_{dim}']=receiving+(qq@v@beta)*s
                from sklearn.ensemble import ExtraTreesRegressor
                categories=np.unique(t)
                features=np.c_[xx, t[:,None]==categories]
                receiving_features=np.c_[qq,tt[:,None]==categories]
                for leaf in (2,8):
                    if forest_state is not None:
                        contribution=forest_prediction(receiving_features,forest_state,leaf)
                    else:
                        forest=ExtraTreesRegressor(n_estimators=96,min_samples_leaf=leaf,max_features=.8,n_jobs=2,random_state=20261206)
                        latent=residual[:len(y)]@basis
                        forest.fit(features,latent)
                        if capture is not None: store_forest(forest,basis,capture,leaf)
                        contribution=forest.predict(receiving_features)@basis.T
                    bank[f'extra_trees_{leaf}']=receiving+contribution*s
            for name,m in maps.items():
                direct=m@residual[:len(y)]
                prefix=('rankx' if rank else 'rawx')+('_normy' if transform else '_rawy')
                bank[f'{prefix}_{name}']=inverse(receiving+direct*s)
                if name in ('interaction_1','interaction_5','tissue_1','gauss_1'):
                    for axes in (12,48):
                        projected=orthogonal_shrink(direct,basis[:,:axes],np.ones(axes))
                        bank[f'{prefix}_{name}_latent{axes}']=inverse(receiving+(.25*direct+.75*projected)*s)
    return {k:np.asarray(v,np.float32) for k,v in bank.items()}


def weights_mae(p,y,scale):
    """Learn a convex mixture on an equal-probability reproducible subsample of finite coordinates."""
    y=y.reshape(-1); ids=np.flatnonzero(np.isfinite(y))
    rng=np.random.default_rng(74621)
    ids=rng.choice(ids,min(len(ids),24000),replace=False)
    coord=ids % len(scale)
    e=(p.reshape(len(p),-1)[:,ids]-y[ids])/scale[coord]
    e=np.asarray(e,dtype=float)
    start=np.ones(len(p))/len(p)
    def value(w):
        r=w@e
        smooth=np.sqrt(r*r+.04**2)
        return smooth.mean()+.0005*(w@w), e@(r/smooth)/len(r)+.001*w
    opt=optimize.minimize(value,start,jac=True,method='SLSQP',bounds=[(0,1)]*len(p),
          constraints={'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones_like(w)},
          options={'ftol':1e-8,'maxiter':160})
    if not opt.success:raise RuntimeError(opt.message)
    w=np.maximum(opt.x,0)
    return w/w.sum()


def train(bundle, output):
    a=np.load(bundle,allow_pickle=False)
    x,y,t,q,tt,ay,at,folds=(a[k] for k in ('x','y','t','xt','tt','ay','at','folds'))
    z,az=a["z"],a["az"]
    full=banks(x,y,t,q,tt,ay,at,z,az)
    names=list(full); count=len(names)
    oof=np.empty((count,len(y),y.shape[1]),np.float32)
    for f in np.unique(folds):
        mask=folds==f
        predictions=banks(x[~mask],y[~mask],t[~mask],x[mask],t[mask],ay,at,z[~mask],az)
        for i,key in enumerate(names):oof[i,mask]=predictions[key]
        print('historical fold',int(f),'complete',file=sys.stderr,flush=True)
    oldnames=list(base_forecasts(x,y,t,q[:1],tt[:1]))
    indices=[names.index(k) for k in oldnames]
    ow,aw=choose_weights(oof[indices],y)
    oldbank=np.stack([full[k] for k in oldnames])
    from vhcell.landmark_transfer import fit_landmark_transfer
    full['shared_landmark']=fit_landmark_transfer(x,y,a['batches']).predict(q).astype(np.float32)
    full['previous_specialist']=np.einsum('m,mnt->nt',ow,oldbank).astype(np.float32)
    full['previous_adaptive']=np.einsum('mt,mnt->nt',aw,oldbank).astype(np.float32)
    sd=np.maximum(np.nanstd(y,axis=0),1e-8)
    # A full bank over 100 regressions would be redundant; retain each historical
    # representation's two best penalties/projections and all prior baseline families.
    loss=np.asarray([np.nanmean(np.abs(part-y)/sd) for part in oof])
    families={}
    for i,k in enumerate(names):
        if k.startswith(('rankx','rawx')):
            family='-'.join(k.split('_')[:3])+('-latent' if 'latent' in k else '-direct')
        else:family='original-'+k.split('_')[0]
        families.setdefault(family,[]).append(i)
    short=sorted({i for ix in families.values() for i in sorted(ix,key=lambda j:loss[j])[:2]})
    w=weights_mae(oof[short],y,sd)
    full['transfer_stack']=sum(wi*full[names[i]] for wi,i in zip(w,short)).astype(np.float32)
    # A like-for-like directly augmented comparator uses the identical training set
    # and same fitting loss, without response gaussianization or latent shrinkage.
    control=[i for i in short if not ('normy' in names[i] or 'latent' in names[i])]
    cw=weights_mae(oof[control],y,sd)
    full['augmented_direct_stack']=sum(wi*full[names[i]] for wi,i in zip(cw,control)).astype(np.float32)
    # Report every raw specialist irrespective of its historical rank.
    np.savez_compressed(output,**full, **{'weight_names':np.array([names[i] for i in short]),
        'weight_values':w,'direct_names':np.array([names[i] for i in control]),'direct_values':cw})


def score(folder,old,mode):
    d=folder/mode
    seal=json.loads((d/'seal.json').read_text())
    for k,v in seal.items():
        if sha(d/k)!=v:raise ValueError(f'Sealed artifact changed: {k}')
    a=np.load(d/'inputs.npz'); f=np.load(d/'forecasts.npz')
    sd=np.nanstd(a['y'],axis=0)
    truth=dia_rows(old/'source/procan8498.tsv',a['project'].tolist(),a['target'])
    np.savez_compressed(d/'held.npz',y=truth,project=a['project'],target=a['target'])
    metadata={'weight_names','weight_values','direct_names','direct_values'}
    names=[k for k in f.files if k not in metadata]
    loss=np.stack([np.nanmean(abs(f[k]-truth)/sd,axis=1) for k in names])
    report={}
    for panel in sorted(set(a['panel'])):
        take=a['panel']==panel; losses=loss[:,take]; tt=a['tt'][take]
        central=losses.mean(axis=1); idx=names.index('transfer_stack')
        rivals=[i for i in range(len(names)) if i!=idx]
        metrics={k:float(v) for k,v in zip(names,central)}
        best=min(rivals,key=lambda i:central[i]); direct=names.index('augmented_direct_stack')
        oldidx=names.index('previous_specialist')
        preds=f['transfer_stack'][take]
        group=a['tb'][take]
        perm=np.arange(take.sum()); exchange=np.zeros(len(perm),bool)
        for lineage in np.unique(tt):
            ids=np.flatnonzero(tt==lineage)
            if len(ids)>1:perm[ids]=np.roll(ids,1);exchange[ids]=True
        swaps=np.nanmean(abs(preds[perm]-truth[take])/sd,axis=1)
        report[panel]=dict(n=int(take.sum()),measurements=int(np.isfinite(truth[take]).sum()),
           tissues=len(set(tt)),strongest=names[best],errors=metrics,
           gain_old=float(central[oldidx]-central[idx]),gain_direct=float(central[direct]-central[idx]),
           gain_strongest=float(central[best]-central[idx]),
           interval_strongest=bootstrap(losses,group,idx,rivals),
           interval_old=bootstrap(losses,group,idx,[oldidx]),interval_direct=bootstrap(losses,group,idx,[direct]),
           interval_tissue_strongest=bootstrap(losses,tt,idx,rivals),
           same_tissue_order=order_accuracy(preds,truth[take],tt),
           shuffled_minus_matched=float((swaps-losses[idx])[exchange].mean()),
           strongest_within_tissue_order=order_accuracy(f[names[best]][take],truth[take],tt))
    record=dict(mode=mode,history=len(a['x']),additional=len(a['ay']),targets=len(sd),
                inputs=len(a['pilot']),native_bridge=len(a['bridge']),method_count=len(names),arms=report,
                positive_weights={k:float(v) for k,v in zip(f['weight_names'],f['weight_values']) if v>1e-5})
    (d/'scores.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    print(mode,[(k,r['n'],r['errors']['transfer_stack'],r['strongest'],r['gain_strongest'],r['interval_strongest']) for k,r in report.items()])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['prepare','train','stream','trees','trees-stream','seal','score'])
    p.add_argument('folder',type=Path,nargs='?')
    p.add_argument('--old',type=Path)
    p.add_argument('--mode',choices=['rppa','tmt'],default='rppa')
    args=p.parse_args()
    if args.stage=='stream':
        train(io.BytesIO(sys.stdin.buffer.read()),sys.stdout.buffer)
    elif args.stage in ('trees','trees-stream'):
        if args.stage=='trees-stream':
            a=np.load(io.BytesIO(sys.stdin.buffer.read()));dest=sys.stdout.buffer
        else:
            d=args.folder/args.mode
            a=np.load(d/'inputs.npz');dest=d/'trees.npz'
        state={}
        banks(a['x'],a['y'],a['t'],a['xt'][:1],a['tt'][:1],a['ay'],a['at'],a['z'],a['az'],capture=state)
        np.savez_compressed(dest,**state)
    elif args.stage=='prepare':prepare(args.folder,args.old,args.mode)
    elif args.stage=='train':train(args.folder/args.mode/'inputs.npz',args.folder/args.mode/'forecasts.npz')
    elif args.stage=='seal':
        d=args.folder/args.mode
        (d/'seal.json').write_text(json.dumps({k:sha(d/k) for k in ('inputs.npz','forecasts.npz')},indent=2)+'\n')
    else:score(args.folder,args.old,args.mode)
