"""Fit one landmark model to ProCan abundance and GDSC2 drug response."""
import argparse
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
from multitask_protein import base_forecasts as protein_bases, bootstrap, choose_weights, order_accuracy, sha


def align(protein, drug):
    keys = list(zip(drug['models'], drug['patients']))
    if len(set(keys)) != len(keys) or len(set(protein['patients'])) != len(protein['patients']):
        raise ValueError('Expected unique physical models and patients')
    d = {key:i for i,key in enumerate(keys)}
    pairs = [(i,d[(m,p)]) for i,(m,p) in enumerate(zip(protein['models'],protein['patients'])) if (m,p) in d]
    for i,j in pairs:
        if protein['tissue'][i] != drug['tissue'][j]:
            raise ValueError('Conflicting tissue metadata for matched cell models')
    return tuple(np.asarray(x,dtype=int) for x in zip(*pairs))


def blocks(x, nprotein):
    return {'protein':x[:,:nprotein],'drug':x[:,nprotein:],'both':x}


def score_loss(predicted, actual, scale):
    return np.nanmean(np.abs(predicted-actual)/scale,axis=1)


def prepare(root, protein, drug):
    import pandas as pd
    from vhcell.landmark_transfer import group_folds
    pr=np.load(protein/'training_inputs.npz')
    cohort=pd.read_csv(protein/'cohort.tsv',sep='\t')
    state={}
    for role,info in [('train',''),('held','test_')]:
        sub=cohort.loc[cohort.group==role]
        assert list(sub.PatientID)==list(pr[info+'groups'])
        state[('p',role)]={'models':sub.ModelID.to_numpy(dtype=str),'patients':pr[info+'groups'],
                           'tissue':pr[info+'tissue'],'batches':pr[info+'batches'],
                           'X':pr['x' if role=='train' else 'xtest']}
    for role,path in [('train','history'),('held','held_pilots')]:
        s=np.load(drug/(path+'.npz'))
        state[('d',role)]={k:s[k] for k in ('models','patients','X','targets','pilots')}
        state[('d',role)]['tissue']=s['tissues']
    rows={}
    cohorts=[]
    for arm,pr_role,d_role in [('train','train','train'),('primary','held','held'),('secondary','held','train')]:
        p,d=state['p',pr_role],state['d',d_role]
        pi,di=align(p,d)
        rows[arm]=(pi,di)
        frame=pd.DataFrame({k:p[k][pi] for k in ('patients','models','tissue','batches')})
        frame['arm']=arm
        frame['protein_row']=pi
        frame['drug_row']=di
        cohorts.append(frame)
    cohort=pd.concat(cohorts,ignore_index=True)
    if cohort.patients.duplicated().any() or cohort.models.duplicated().any():
        raise ValueError('Patient or model shared between historical and held cohorts')
    train=cohort.arm=='train'
    if set(cohort.batches[train]) & set(cohort.batches[~train]):
        raise ValueError('Historical CCLE multiplex exposed in held group')
    if not np.array_equal(state['d','train']['targets'],state['d','held']['targets']) or not np.array_equal(state['d','train']['pilots'],state['d','held']['pilots']):
        raise ValueError('Drug endpoints or pilots disagree')
    inp=[]
    for arm,pr_role,d_role in [('train','train','train'),('primary','held','held'),('secondary','held','train')]:
        pi,di=rows[arm]
        inp.append(np.column_stack([state['p',pr_role]['X'][pi],state['d',d_role]['X'][di]]))
    pidx,didx=rows['train']
    with np.load(drug/'history.npz') as dh:
        y=np.column_stack([pr['y'][pidx],dh['Y'][didx]])
    if not np.isfinite(y).any(axis=0).all():
        raise ValueError('Unmeasured historical target')
    axes={'protein_pilots':pr['landmarks'],'drug_pilots':state['d','train']['pilots'],
          'protein_targets':pr['targets'],'drug_targets':state['d','train']['targets']}
    inputs={'x':inp[0],'xtest':np.vstack(inp[1:]),'y':y,**axes}
    for key in ('tissue','batches','models','patients'):
        inputs[key]=cohort.loc[train,key].to_numpy(dtype=str)
        inputs['test_'+key]=cohort.loc[~train,key].to_numpy(dtype=str)
    inputs['folds']=group_folds(inputs['batches'])
    inputs['arm']=cohort.loc[~train,'arm'].to_numpy(dtype=str)
    root.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(root/'training_inputs.npz',**inputs)
    cohort.to_csv(root/'cohort.tsv',sep='\t',index=False)
    (root/'axes.json').write_text(json.dumps({k:v.tolist() for k,v in axes.items()},indent=2)+'\n')
    print(cohort.groupby('arm').agg({'patients':'count','batches':'nunique','tissue':'nunique'}))


def measurements(root, protein, drug):
    import pandas as pd
    cohort=pd.read_csv(root/'cohort.tsv',sep='\t')
    a=np.load(root/'training_inputs.npz')
    obs=np.load(protein/'withheld_measurements.npz')
    pmeta=pd.read_csv(protein/'cohort.tsv',sep='\t').query('group=="held"').reset_index(drop=True)
    pieces=[]
    for arm,source in [('primary','held_outcomes'),('secondary','history')]:
        s=cohort.loc[cohort.arm==arm]
        with np.load(drug/(source+'.npz')) as dz:
            if list(dz['patients'][s.drug_row])!=list(s.patients) or list(pmeta.PatientID.iloc[s.protein_row])!=list(s.patients):
                raise ValueError('Receiving observations differ from frozen row map')
            if not np.array_equal(dz['targets'],a['drug_targets']):
                raise ValueError('Drug target axis differs')
            pieces.append(np.column_stack([obs['y'][s.protein_row],dz['Y'][s.drug_row]]))
    np.savez_compressed(root/'held_measurements.npz',y=np.vstack(pieces))


def combined_forecasts(a):
    from multitask_drug import base_forecasts as drug_bases, blend_weights
    from vhcell.landmark_transfer import fit_landmark_transfer
    cut=len(a['protein_targets']); xparts=blocks(a['x'],len(a['protein_pilots'])); qparts=blocks(a['xtest'],len(a['protein_pilots']))
    yp,yd=a['y'][:,:cut],a['y'][:,cut:]
    train_t,test_t,group,folds=a['tissue'],a['test_tissue'],a['batches'],a['folds']
    allpred={}; joint_model=None
    for budget,x in xparts.items():
        new=qparts[budget]
        joint=fit_landmark_transfer(x,a['y'],group)
        curve=joint.predict(new)
        if budget=='both':
            joint_model=joint
        # The separate fits see identical historical lines and use the exact same group assignment.
        protein=protein_bases(x,yp,train_t,new,test_t)
        drug=drug_bases(x,yd,train_t,group,new,test_t,bounded=True)
        pnames=list(protein)
        dnames=[n for n in drug if n not in ('tissue_median','shared_logit')]
        poof=np.empty((len(pnames),len(x),yp.shape[1]),dtype='float32')
        doof=np.empty((len(dnames),len(x),yd.shape[1]))
        for fold in np.unique(folds):
            hold=folds==fold
            pp=protein_bases(x[~hold],yp[~hold],train_t[~hold],x[hold],train_t[hold])
            dp=drug_bases(x[~hold],yd[~hold],train_t[~hold],group[~hold],x[hold],train_t[hold])
            for i,n in enumerate(pnames):
                poof[i,hold]=pp[n]
            for i,n in enumerate(dnames):
                doof[i,hold]=dp[n]
        pw,_=choose_weights(poof,yp)
        dw=blend_weights(doof,yd)
        protein['protein_stack_pool']=np.einsum('m,mnt->nt',pw,np.stack([protein[n] for n in pnames]))
        drug['drug_adapted']=np.einsum('m,mnt->nt',dw,np.stack([drug[n] for n in dnames]))
        # Derive a tissue-aware, equal-budget ridge drug comparator using the same kernels as proteomics.
        d_with_tissue=protein_bases(x,yd,train_t,new,test_t)
        drug.update({n:v for n,v in d_with_tissue.items() if n.startswith('ridge_tissue')})
        protein['separate_shared']=fit_landmark_transfer(x,yp,group).predict(new)
        drug['separate_shared']=drug.pop('shared_landmark')
        protein['joint_shared']=curve[:,:cut];drug['joint_shared']=curve[:,cut:]
        for endpoint,preds in [('protein',protein),('drug',drug)]:
            for name,v in preds.items():
                allpred[budget+'__'+endpoint+'__'+name]=v.astype('float32')
    return allpred,joint_model


def stream_fit():
    a=np.load(io.BytesIO(sys.stdin.buffer.read()))
    preds, model=combined_forecasts(a)
    output=io.BytesIO()
    with zipfile.ZipFile(output,'w') as archive:
        for name,write in [('forecasts.npz',lambda stream:np.savez_compressed(stream,**preds)),('shared_joint_model.npz',model.save)]:
            buf=io.BytesIO();write(buf);archive.writestr(name,buf.getvalue())
    sys.stdout.buffer.write(output.getvalue())


def evaluate(root):
    a=np.load(root/'training_inputs.npz')
    f=np.load(root/'forecasts.npz')
    obs=np.load(root/'held_measurements.npz')['y']
    cut=len(a['protein_targets'])
    report={'training':len(a['x']),'axes':[len(a[k]) for k in ('protein_pilots','drug_pilots','protein_targets','drug_targets')],'arms':{}}
    for arm in ('primary','secondary'):
        keep=a['arm']==arm
        b,t=a['test_batches'][keep],a['test_tissue'][keep]
        moves=np.arange(sum(keep)); valid=np.zeros(sum(keep),dtype=bool)
        for group in np.unique(t):
            rows=np.where(t==group)[0]
            if len(rows)>1:
                moves[rows]=np.roll(rows,1);valid[rows]=True
        summary={'donors':int(sum(keep)),'batches':len(set(b)),'tissues':len(set(t)),'exchangeable':int(valid.sum()),
                 'same_tissue_pairs':sum(int(sum(t==g)*(sum(t==g)-1)//2) for g in set(t)),'outcomes':{}}
        for endpoint,cols in [('protein',slice(None,cut)),('drug',slice(cut,None))]:
            y=obs[keep,cols]
            sd=np.nanstd(a['y'][:,cols],axis=0) if endpoint=='protein' else np.ones(y.shape[1])
            bank={k.replace('__'+endpoint+'__','/'):f[k][keep] for k in f if '__'+endpoint+'__' in k}
            names=list(bank)
            mat=np.stack([score_loss(bank[n],y,sd) for n in names])
            mae=mat.mean(1)
            idx=lambda key:names.index(key)
            def interval(i,js):
                return bootstrap(mat,b,i,js)
            joint=idx('both/joint_shared')
            dedicated=idx('both/separate_shared')
            best=lambda subset:min(subset,key=lambda i:mae[i])
            baselines=[i for i,n in enumerate(names) if not n.endswith('joint_shared') and not n.endswith('separate_shared')]
            matched=[i for i in baselines if names[i].startswith('both/')]
            # Only these competitor families consume tissue metadata.
            equal=[i for i in matched if not any(term in names[i] for term in ('tissue','protein_stack_pool'))]
            unimodal=[i for i,n in enumerate(names) if not n.startswith('both/')]
            med=idx('both/median')
            s={'observations':int(np.isfinite(y).sum()),'all_mae':{n:float(v) for n,v in zip(names,mae)},
               'best_all':names[best(list(range(len(names))))],'best_80_baseline':names[best(matched)],'best_80_pilot_only_baseline':names[best(equal)],
               'best_single_budget':names[best(unimodal)],'joint_gain_ci95':{
                   'median':interval(joint,[med]),'dedicated':interval(joint,[dedicated]),'any_80_baseline':interval(joint,matched),
                   'pilot_only_80_baseline':interval(joint,equal),'any_unimodal':interval(joint,unimodal),
                   'best_joint_unimodal':interval(joint,[idx('drug/joint_shared'),idx('protein/joint_shared')])}}
            s['individuality']={}
            for n in sorted(set(['both/joint_shared','protein/joint_shared','drug/joint_shared',names[best(matched)]])):
                v=bank[n]; original=score_loss(v,y,sd); displaced=score_loss(v[moves],y,sd)
                s['individuality'][n]={'order_accuracy':order_accuracy(v,y,t),
                                       'swap_error_increase':float((displaced-original)[valid].mean()),
                                       'swap_ci95':bootstrap(np.stack([original[valid],displaced[valid]]),b[valid],0,[1])}
            summary['outcomes'][endpoint]=s
        report['arms'][arm]=summary
    (root/'scores.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['prepare','stream-fit','measure','score','seal'])
    parser.add_argument('root',type=Path,nargs='?')
    parser.add_argument('--protein',type=Path)
    parser.add_argument('--drug',type=Path)
    args=parser.parse_args()
    if args.stage=='stream-fit':
        stream_fit();return
    root=args.root
    if args.stage=='prepare':
        prepare(root,args.protein,args.drug)
    elif args.stage=='seal':
        h={n:sha(root/n) for n in ('training_inputs.npz','cohort.tsv','axes.json','frozen_plan.md','forecasts.npz','shared_joint_model.npz')}
        (root/'seal.json').write_text(json.dumps(h,indent=2)+'\n')
    elif args.stage=='measure':
        if not (root/'seal.json').exists():
            raise ValueError('Freeze numerical predictions first')
        measurements(root,args.protein,args.drug)
    else:
        for n,h in json.loads((root/'seal.json').read_text()).items():
            if sha(root/n)!=h:
                raise ValueError(f'Frozen digest differs for {n}')
        evaluate(root)


if __name__=='__main__':
    main()
