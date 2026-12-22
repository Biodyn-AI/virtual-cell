"""Learn an endpoint-specific combination of protein and drug input views on historical batches."""
import argparse
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
from scipy import optimize
from multitask_joint import align, blocks, score_loss
from multitask_protein import base_forecasts as protein_bases, bootstrap, order_accuracy, sha


def selections(names, endpoint):
    views=('protein','drug','both')
    primary=[n for n in names if 'tissue' not in n]
    # The historical median is identical across all three views.
    distinct=lambda nm: not nm.endswith('/median') or nm=='protein/median'
    bank={'adaptive_views':[n for n in primary if distinct(n)],
          'joint_views':[n for n in names if n.endswith('/joint_shared')]}
    for view in views:
        bank[view+'/specialist']=[n for n in primary if n.startswith(view+'/')]
    if endpoint=='protein':
        bank['tissue_adaptive_views']=[n for n in names if distinct(n) and not (n.endswith('/tissue_shrink8') and n!='protein/tissue_shrink8')]
    return bank


def aggregate(weights):
    return [float(sum(w for n,w in weights.items() if n.startswith(view+'/'))) for view in ('protein','drug','both')]


def combine_new(bank, weights):
    return sum(weight*bank[name] for name,weight in weights.items() if weight>0)


def protein_weights(bank, y, names):
    # Accumulate the small method covariance one donor at a time to avoid storing
    # a second dense copy of the complete method-by-donor-by-protein array.
    sd=np.nanstd(y,axis=0)
    gram=np.zeros((len(names),len(names)))
    for i, row in enumerate(y):
        good=np.isfinite(row)
        e=np.stack([(bank[n][i,good]-row[good])/sd[good] for n in names])
        gram+=e@e.T
    gram/=np.isfinite(y).sum()
    start=np.ones(len(names))/len(names)
    fit=optimize.minimize(lambda w:w@gram@w,start,jac=lambda w:2*gram@w,method='SLSQP',
                          bounds=[(0.,1.)]*len(names),constraints={'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones_like(w)},
                          options={'ftol':1e-10,'maxiter':450})
    if not fit.success:
        raise RuntimeError(fit.message)
    w=np.maximum(fit.x,0)
    return w/w.sum()


def base_bank(x,y,group,t,query,qt,nx,ny):
    from multitask_drug import base_forecasts as drug_bases
    from vhcell.landmark_transfer import fit_landmark_transfer
    out={'protein':{},'drug':{}}
    for view,features in blocks(x,nx).items():
        new=blocks(query,nx)[view]
        joint=fit_landmark_transfer(features,y,group).predict(new)
        p=protein_bases(features,y[:,:ny],t,new,qt)
        p['separate_shared']=fit_landmark_transfer(features,y[:,:ny],group).predict(new)
        d=drug_bases(features,y[:,ny:],t,group,new,qt,bounded=True)
        d['separate_shared']=d.pop('shared_landmark')
        p['joint_shared']=joint[:,:ny]; d['joint_shared']=joint[:,ny:]
        for endpoint,preds in [('protein',p),('drug',d)]:
            out[endpoint].update({view+'/'+name:np.asarray(v,dtype='float32') for name,v in preds.items()})
    return out


def train(a):
    x,y,t,groups,folds=(a[n] for n in ('x','y','tissue','batches','folds'))
    nx=len(a['protein_pilots']); ny=len(a['protein_targets'])
    final=base_bank(x,y,groups,t,a['xtest'],a['test_tissue'],nx,ny)
    oof={'protein':{},'drug':{}}
    for f in np.unique(folds):
        mask=folds==f
        bank=base_bank(x[~mask],y[~mask],groups[~mask],t[~mask],x[mask],t[mask],nx,ny)
        for endpoint,q in bank.items():
            for n,v in q.items():
                if n not in oof[endpoint]:
                    oof[endpoint][n]=np.empty((len(x),v.shape[1]),np.float32)
                oof[endpoint][n][mask]=v
    from multitask_drug import blend_weights
    selected={}
    for endpoint,outcome in [('protein',y[:,:ny]),('drug',y[:,ny:])]:
        pool=oof[endpoint]
        selected[endpoint]={}
        for method,names in selections(list(pool),endpoint).items():
            if endpoint=='protein':
                w=protein_weights(pool,outcome,names)
            else:
                w=blend_weights(np.stack([pool[n] for n in names]).astype(float),outcome)
            weights={n:float(v) for n,v in zip(names,w) if v>1e-10}
            total=sum(weights.values());weights={n:v/total for n,v in weights.items()}
            selected[endpoint][method]=weights
            final[endpoint][method]=combine_new(final[endpoint],weights).astype('float32')
    return {e+'__'+n:v for e,out in final.items() for n,v in out.items()},selected


def prepare(root,joint,protein,drug):
    import pandas as pd
    initial=np.load(joint/'training_inputs.npz')
    pr=np.load(protein/'training_inputs.npz')
    h=pd.read_csv(protein/'cohort.tsv',sep='\t')
    h=h[h.group=='train']
    if list(h.PatientID)!=list(pr['groups']):
        raise ValueError('Protein subject axis differs')
    dr=np.load(drug/'held_pilots.npz')
    p={'models':h.ModelID.to_numpy(dtype=str),'patients':pr['groups'],'tissue':pr['tissue']}
    d={'models':dr['models'],'patients':dr['patients'],'tissue':dr['tissues']}
    pi,di=align(p,d)
    prev=set(initial['patients'])|set(initial['test_patients'])
    if prev & set(pr['groups'][pi]):
        raise ValueError('Reserve donor overlaps a previous joint group')
    if not np.array_equal(dr['pilots'],initial['drug_pilots']):
        raise ValueError('Drug panel changed')
    query=np.column_stack([pr['x'][pi],dr['X'][di]])
    combined=dict(initial)
    combined['xtest']=np.vstack([query,initial['xtest']])
    for key,extra in [('batches',pr['batches'][pi]),('patients',pr['groups'][pi]),('models',p['models'][pi]),('tissue',pr['tissue'][pi])]:
        combined['test_'+key]=np.concatenate([extra,initial['test_'+key]])
    combined['arm']=np.concatenate([np.repeat('reserve',len(pi)),initial['arm']])
    np.savez_compressed(root/'training_inputs.npz',**combined)
    pd.DataFrame({'patient':pr['groups'][pi],'model':p['models'][pi],'batch':pr['batches'][pi],'tissue':pr['tissue'][pi],'protein_row':pi,'drug_row':di}).to_csv(root/'reserve.tsv',sep='\t',index=False)
    print('Reserve',len(pi),'patients',len(set(pr['tissue'][pi])),'tissues',len(set(pr['batches'][pi])),'batches',
          len(set(pr['batches'][pi])&set(initial['batches'])),'overlapping training batches')


def measure(root,joint,protein,drug):
    import pandas as pd
    from multitask_joint import measurements
    if not (root/'seal.json').exists():
        raise ValueError('Freeze fitted forecasts before receiving outcomes')
    r=pd.read_csv(root/'reserve.tsv',sep='\t')
    prev=np.load(joint/'held_measurements.npz')['y']
    pr=np.load(protein/'training_inputs.npz');d=np.load(drug/'held_outcomes.npz')
    if list(pr['groups'][r.protein_row])!=list(r.patient) or list(d['patients'][r.drug_row])!=list(r.patient):
        raise ValueError('Reserve endpoint patient order mismatch')
    y=np.column_stack([pr['y'][r.protein_row],d['Y'][r.drug_row]])
    np.savez_compressed(root/'held_measurements.npz',y=np.vstack([y,prev]))


def score(root):
    for n,h in json.loads((root/'seal.json').read_text()).items():
        if sha(root/n)!=h:
            raise ValueError('Frozen forecasts changed')
    a=np.load(root/'training_inputs.npz')
    obs=np.load(root/'held_measurements.npz')['y']
    fc=np.load(root/'forecasts.npz')
    weights=json.loads((root/'weights.json').read_text())
    out={'historical_patients':len(a['x']),'historical_batches':len(set(a['batches'])),
         'view_weight_order':['protein','drug','both'],
         'weights':{e:{s:aggregate(w) for s,w in modes.items()} for e,modes in weights.items()},'arms':{}}
    for arm in ('reserve','primary','secondary'):
        keep=a['arm']==arm
        b,t=a['test_batches'][keep],a['test_tissue'][keep]
        moves=np.arange(sum(keep)); valid=np.zeros(sum(keep),dtype=bool)
        for tissue in np.unique(t):
            rows=np.where(t==tissue)[0]
            if len(rows)>1:
                moves[rows]=np.roll(rows,1);valid[rows]=True
        item={'patients':int(keep.sum()),'batches':len(set(b)),'training_batches_represented':len(set(b)&set(a['batches'])),
              'tissues':len(set(t)),'exchangeable':int(valid.sum()),'outcomes':{}}
        ny=len(a['protein_targets'])
        for e,col in [('protein',slice(None,ny)),('drug',slice(ny,None))]:
            y=obs[keep,col]
            sd=np.nanstd(a['y'][:,col],axis=0) if e=='protein' else np.ones(y.shape[1])
            bank={k.split('__',1)[1]:fc[k][keep] for k in fc if k.startswith(e+'__')}
            names=list(bank)
            mat=np.stack([score_loss(bank[n],y,sd) for n in names])
            mae=mat.mean(1)
            primary=names.index('adaptive_views')
            comparators={'uniform_both_joint':['both/joint_shared'],'joint_view_mix':['joint_views'],
                         'best_single_view':[n for n in names if n.endswith('/specialist')],
                         'best_raw_specialist':[n for n in names if '/' in n and 'tissue' not in n and not n.endswith(('/specialist','/joint_shared','/separate_shared'))],
                         'all_pilot_only':[n for n in names if 'tissue' not in n and n!='adaptive_views'],
                         'median':['both/median']}
            reports={}
            for comparison,raw in comparators.items():
                idx=[names.index(n) for n in raw]
                best=min(idx,key=lambda i:mae[i])
                reports[comparison]={'competitor':names[best],'gain':float(mae[best]-mae[primary]),
                                     'ci95':bootstrap(mat,b,primary,idx),'wins':int((mat[primary]<mat[best]).sum())}
            p=bank['adaptive_views']; displaced=score_loss(p[moves],y,sd)
            item['outcomes'][e]={'measurements':int(np.isfinite(y).sum()),'all_mae':{n:float(v) for n,v in zip(names,mae)},
                                 'comparisons':reports,'order_accuracy':order_accuracy(p,y,t),
                                 'derangement_gain':float((displaced-mat[primary])[valid].mean()),
                                 'derangement_ci95':bootstrap(np.stack([mat[primary,valid],displaced[valid]]),b[valid],0,[1])}
        out['arms'][arm]=item
    (root/'scores.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['prepare','stream-fit','measure','seal','score'])
    parser.add_argument('root',type=Path,nargs='?')
    for s in ('joint','protein','drug'):
        parser.add_argument('--'+s,type=Path)
    opt=parser.parse_args();root=opt.root
    if opt.stage=='stream-fit':
        a=np.load(io.BytesIO(sys.stdin.buffer.read()));f,w=train(a)
        out=io.BytesIO()
        with zipfile.ZipFile(out,'w') as archive:
            stream=io.BytesIO();np.savez_compressed(stream,**f);archive.writestr('forecasts.npz',stream.getvalue())
            archive.writestr('weights.json',json.dumps(w,indent=2)+'\n')
        sys.stdout.buffer.write(out.getvalue());return
    if opt.stage=='prepare':
        prepare(root,opt.joint,opt.protein,opt.drug)
    elif opt.stage=='measure':
        measure(root,opt.joint,opt.protein,opt.drug)
    elif opt.stage=='seal':
        h={n:sha(root/n) for n in ('frozen_plan.md','training_inputs.npz','reserve.tsv','forecasts.npz','weights.json')}
        (root/'seal.json').write_text(json.dumps(h,indent=2)+'\n')
    else:
        score(root)


if __name__=='__main__':
    main()
