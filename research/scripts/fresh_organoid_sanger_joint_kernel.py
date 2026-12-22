"""Complete the retrospective two-by-two Sanger source ablation using only historical measurements for fitting."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from fresh_organoid_sanger_fit import add_forests,historical_weights,local_components
from fresh_organoid_sanger_score import digest,family_gain
from organoid_trplet_score import axis_map
from pancrispr_landmark import group_folds
from pancrispr_sanger_kernel import predict_kernels


def train(source,dest,tag,panel):
    dest.mkdir(exist_ok=True,parents=True);path=dest/f'{tag}_{panel}.npz';receipt=dest/f'{tag}_{panel}_seal.json'
    if path.exists() or receipt.exists():raise ValueError('This retrospective forecast has already been archived')
    with np.load(source/'inputs.npz') as inputs,np.load(source/'forest_axis.npz') as axis,np.load(source/'native_bank.npz') as native,np.load(source/'refit.npz') as refit:
        genes=native['primary'] if panel=='primary' else native['genes'];ids=inputs['ids'];p=axis_map(inputs['pilot'],axis['pilot'])
        x=inputs['train_x'][:,p];q=inputs['query'][:,p];y=inputs['train_y'][:,axis_map(inputs['genes'],genes)];folds=group_folds(inputs['development_tissue'])
        features=axis['features'][axis_map(axis['genes'],genes)];bank=native['pred'][:,axis_map(native['genes'],genes)];ri=axis_map(refit['genes'],genes);ro=refit['oof'][:,ri];rq=refit['query'][:,ri]
    oof,forward=local_components(x,y,q,features,folds);add_forests(oof,forward,bank,ro,rq,y,folds)
    for fold in np.unique(folds):
        held=folds==fold
        for name,value in predict_kernels(x[~held],y[~held],x[held]).items():
            if name not in oof:oof[name]=np.empty(y.shape,dtype='f4')
            oof[name][held]=value
    forward.update(predict_kernels(x,y,q));names=list(oof)
    if set(names)!=set(forward):raise ValueError('Historical and query component families differ')
    pooled,quartiles,bins=historical_weights(np.stack([oof[k] for k in names]),y,max_iterations=1000)
    query=np.stack([forward[k] for k in names]);values=np.stack([np.einsum('m,mig->ig',pooled,query),np.einsum('gm,mig->ig',quartiles[bins],query)]).astype('f4')
    if not np.isfinite(values).all():raise ValueError('Incomplete combination bank')
    np.savez_compressed(path,methods=['joint_kernel_pooled','joint_kernel_quartiles'],values=values,genes=genes,ids=ids,components=names,pooled_weights=pooled,quartile_weights=quartiles,bins=bins)
    report={'utc':datetime.now(timezone.utc).isoformat(),'retrospective':True,'tag':tag,'panel':panel,'training':len(x),'receiving':len(q),'targets':len(genes),'components':names,
            'inputs':{k:digest(source/k) for k in ('inputs.npz','forest_axis.npz','native_bank.npz','refit.npz')},'forecast_sha256':digest(path)}
    receipt.write_text(json.dumps(report,indent=2)+'\n')


def source_contrasts(loss):
    contrasts={}
    for pooling in ('pooled','quartiles'):
        for key,new,old in [('kernels_with_forests','joint_kernel','joint'),('kernels_without_forests','augmented','local'),('forests_with_kernels','joint_kernel','augmented'),('forests_without_kernels','joint','local')]:
            a=new+'_'+pooling;b=old+'_'+pooling;contrasts[key+'_'+pooling]=family_gain({a:loss[a],b:loss[b]},a)
    all_quartiles='joint_kernel_quartiles';all_pooled='joint_kernel_pooled';contrasts['quartile_granularity_with_both']=family_gain({a:loss[a] for a in (all_quartiles,all_pooled)},all_quartiles)
    return contrasts


def score(source,previous,dest,tag,panel):
    key=f'{tag}_{panel}';old_file=source/f'forecast_{panel}.npz';kernel_file=previous/f'{key}.npz';new_file=dest/f'{key}.npz'
    expected=[json.loads((source/'forecast_seal.json').read_text())['files'][old_file.name],json.loads((previous/f'{key}_seal.json').read_text())['forecast_sha256'],json.loads((dest/f'{key}_seal.json').read_text())['forecast_sha256']]
    paths=[old_file,kernel_file,new_file];loss={};all_mean={}
    with np.load(new_file) as cfg,np.load(source/'held.npz') as original:
        genes=cfg['genes'];ids=cfg['ids'];y=original['fitness'][np.ix_(axis_map(original['ids'],ids),axis_map(original['genes'],genes))]
    for path,sha in zip(paths,expected):
        if digest(path)!=sha:raise ValueError('A source family has changed since its receipt')
        with np.load(path) as bank:
            np.testing.assert_equal(bank['ids'],ids);np.testing.assert_equal(bank['genes'],genes)
            for k,v in zip(bank['methods'],bank['values']):
                if k in loss:raise ValueError('Ambiguous named comparator')
                loss[k]=np.nanmean(np.abs(y-v),axis=1).tolist();all_mean[k]=float(np.mean(loss[k]))
    candidates=['joint_kernel_quartiles','joint_kernel_pooled','joint_quartiles','augmented_quartiles','local_quartiles']
    out=dict(tag=tag,panel=panel,retrospective=True,patients=len(ids),genes=len(genes),measured=int(np.isfinite(y).sum()),ids=ids.tolist(),
             ranking=sorted(loss,key=all_mean.get),mae=all_mean,by_donor=loss,against_all={k:family_gain(loss,k) for k in candidates},factorial=source_contrasts(loss),bank_sha256=expected)
    (dest/f'{key}_scores.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['train','score']);p.add_argument('source',type=Path);p.add_argument('dest',type=Path);p.add_argument('tag',choices=['ky','avana']);p.add_argument('panel',choices=['primary','native']);p.add_argument('--previous',type=Path);args=p.parse_args()
    with threadpool_limits(limits=1):
        if args.stage=='train':train(args.source,args.dest,args.tag,args.panel)
        else:score(args.source,args.previous,args.dest,args.tag,args.panel)
