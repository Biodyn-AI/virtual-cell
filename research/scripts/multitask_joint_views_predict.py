"""NumPy serving implementation for the frozen history-weighted multimodal predictor."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import tarfile

import numpy as np
from multitask_joint_predict import labels, read_input
from vhcell.landmark_transfer import LandmarkTransfer, fit_landmark_transfer


def expit(x):
    return 1/(1+np.exp(-np.clip(x,-700,700)))


def logit(y):
    val=np.clip(y,1e-4,1-1e-4)
    return np.log(val/(1-val))


def view_inputs(x,n):
    return {'protein':x[:,:n],'drug':x[:,n:],'both':x}


def squared_distance(z,x):
    return np.maximum((z*z).sum(1)[:,None]+(x*x).sum(1)-2*z@x.T,0)


def compile_bases(x,y,members,endpoint):
    # Compile only constituents given positive weight in the frozen ensemble.
    center=np.nanmean(x,axis=0) if endpoint=='protein' else np.nanmedian(x,axis=0)
    scale=np.maximum(np.nanstd(x,axis=0),1e-8)
    z=np.nan_to_num((x-center)/scale)
    info={'center':center,'scale':scale,'x':z,'mean':np.nanmean(y,axis=0),'median':np.nanmedian(y,axis=0)}
    if endpoint=='protein':
        residual=np.nan_to_num(y-info['mean'])/np.maximum(np.isfinite(y).mean(0),.5)
        if any(n.startswith('neighbors_') for n in members):
            info['neighbors_y']=residual
        d=squared_distance(z,z)/z.shape[1]
        info['bandwidth']=np.median(d[np.triu_indices(len(z),1)])
        for n in members:
            if n.startswith('ridge_a'):
                a=float(n.split('_a')[1])
                info[n]=np.linalg.solve(z.T@z+np.eye(z.shape[1])*z.shape[1]*a,z.T@residual)
            elif n.startswith('gaussian_'):
                w,a=map(float,n[9:].split('_a'))
                k=np.exp(-d/(w*info['bandwidth']))
                info[n]=np.linalg.solve(k+np.eye(len(k))*a,residual)
            elif not n.startswith('neighbors_') and n!='median':
                raise ValueError(f'Unsupported protein component {n}')
    else:
        if any(n.startswith('knn_') for n in members):
            info['neighbors_y']=y
        for n in members:
            if n.startswith('logit_'):
                a=float(n.split('_')[1]); beta=np.empty((z.shape[1],y.shape[1]));offset=np.empty(y.shape[1])
                for j in range(y.shape[1]):
                    ok=np.isfinite(y[:,j]); xj=z[ok]; yj=logit(y[ok,j])
                    mean=xj.mean(0); dev=xj-mean
                    beta[:,j]=np.linalg.solve(dev.T@dev+np.eye(z.shape[1])*a,dev.T@(yj-yj.mean()))
                    offset[j]=yj.mean()-mean@beta[:,j]
                info[n]=beta;info[n+'_offset']=offset
            elif not n.startswith('knn_') and n!='median':
                raise ValueError(f'Unsupported drug component {n}')
    return info


def predict_base(m,x,method,endpoint):
    q=np.nan_to_num((x-m['center'])/m['scale'])
    if method=='median':
        return np.broadcast_to(m['median'],(len(q),len(m['median'])))
    if method.startswith('ridge_'):
        return m['mean']+q@m[method]
    if method.startswith('gaussian_'):
        w=float(method[9:].split('_a')[0])
        kernel=np.exp(-squared_distance(q,m['x'])/(q.shape[1]*w*m['bandwidth']))
        return m['mean']+kernel@m[method]
    if method.startswith('logit_'):
        return expit(q@m[method]+m[method+'_offset'])
    if method.startswith(('knn_','neighbors_')):
        k=int(method.split('_')[1])
        d=squared_distance(q,m['x'])
        near=np.argsort(d,axis=1)[:,:k]
        y=m['neighbors_y'][near]
        if endpoint=='protein':
            return m['mean']+y.mean(1)
        w=1/np.maximum(np.sqrt(np.take_along_axis(d,near,axis=1)),1e-4)
        counts=(w[:,:,None]*np.isfinite(y)).sum(1)
        fallback=np.broadcast_to(m['median'],(len(q),len(m['median']))).copy()
        return np.divide(np.nansum(y*w[:,:,None],axis=1),counts,out=fallback,where=counts>0)
    raise ValueError(f'Unknown fixed component {method}')


def forecast(pack,x):
    weights=json.loads((pack/'weights.json').read_text())
    axes=json.loads((pack/'axes.json').read_text());cut=len(axes['protein_targets'])
    views=view_inputs(x,len(axes['protein_pilots']))
    out={}
    joint_cache={}
    for endpoint,ws in weights.items():
        fixed={}
        for name,coefficient in ws.items():
            view,method=name.split('/')
            q=views[view]
            if method=='joint_shared':
                if view not in joint_cache:
                    joint_cache[view]=LandmarkTransfer.load(pack/f'{view}_joint.npz').predict(q)
                raw=joint_cache[view][:,:cut] if endpoint=='protein' else joint_cache[view][:,cut:]
            elif method=='shared_logit':
                raw=expit(LandmarkTransfer.load(pack/f'{view}_logit_shared.npz').predict(q))
            elif method=='separate_shared':
                raw=LandmarkTransfer.load(pack/f'{view}_{endpoint}_shared.npz').predict(q)
            else:
                if view not in fixed:
                    with np.load(pack/f'{view}_{endpoint}_bases.npz') as params:
                        fixed[view]=dict(params)
                raw=predict_base(fixed[view],q,method,endpoint)
            out[endpoint]=out.get(endpoint,0)+coefficient*np.asarray(raw,dtype='float32')
    return np.column_stack([out['protein'],out['drug']])


def export(root,joint):
    pack=root/'portable'
    (pack/'vhcell').mkdir(exist_ok=True,parents=True)
    (pack/'vhcell/__init__.py').write_text('')
    repo=Path(__file__).resolve().parents[1]
    shutil.copyfile(repo/'src/vhcell/landmark_transfer.py',pack/'vhcell/landmark_transfer.py')
    for s in ('multitask_joint_views_predict.py','multitask_joint_predict.py'):
        shutil.copyfile(repo/'scripts'/s,pack/s)
    shutil.copyfile(joint/'axes.json',pack/'axes.json')
    axes=json.loads((pack/'axes.json').read_text())
    a=np.load(root/'training_inputs.npz'); cut=len(a['protein_targets'])
    weights={e:allw['adaptive_views'] for e,allw in json.loads((root/'weights.json').read_text()).items()}
    (pack/'weights.json').write_text(json.dumps(weights,indent=2)+'\n')
    for view,features in view_inputs(a['x'],len(a['protein_pilots'])).items():
        for endpoint,ys in [('protein',a['y'][:,:cut]),('drug',a['y'][:,cut:])]:
            names=[n.split('/')[1] for n in weights[endpoint] if n.startswith(view+'/')]
            if 'joint_shared' in names:
                fit_landmark_transfer(features,a['y'],a['batches']).save(pack/f'{view}_joint.npz')
            if 'shared_logit' in names:
                fit_landmark_transfer(features,logit(ys),a['batches']).save(pack/f'{view}_logit_shared.npz')
            if 'separate_shared' in names:
                fit_landmark_transfer(features,ys,a['batches']).save(pack/f'{view}_{endpoint}_shared.npz')
            fixed=[n for n in names if n not in ('joint_shared','shared_logit','separate_shared')]
            if fixed:
                np.savez_compressed(pack/f'{view}_{endpoint}_bases.npz',**compile_bases(features,ys,fixed,endpoint))
    with (pack/'example.tsv').open('w',newline='') as stream:
        writer=csv.writer(stream,delimiter='\t',lineterminator='\n')
        writer.writerow(['sample_id',*labels(axes,'pilot')]);writer.writerow(['example',*a['xtest'][0]])
    with np.load(root/'forecasts.npz') as fc:
        frozen=np.column_stack([fc['protein__adaptive_views'],fc['drug__adaptive_views']])
    fresh=forecast(pack,a['xtest'])
    diff=abs(fresh-frozen)
    if diff.max()>3e-6:
        raise ValueError(f'Compiled forecaster differs by {diff.max()}')
    receipt={'lines':len(frozen),'forecasts':int(frozen.size),'maximum_absolute_error':float(diff.max()),
             'mean_absolute_error_of_replay':float(diff.mean())}
    (pack/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
    (pack/'README.md').write_text(
        '# One protein and drug-response predictor with outcome-specific input weights\n\n'
        'Run `python multitask_joint_views_predict.py predict . example.tsv estimates.tsv` after extraction using Python 3.11+ and NumPy. '
        'Inputs are 64 UniProt accessions prefixed CCLE: on the Gygi normalized TMT scale and 16 numeric compound IDs prefixed '
        'CTRP: on the Broad CTRPv2.2 curve-area scale. Use at least 58 protein and 12 drug measurements. '
        'The two output groups are 3,606 ProCan DIA abundances and 170 distinct GDSC2 curve AUCs in the original study units. '
        'Training used 85 historical human cancer cell-line models. The 34-patient reserve shared 20 historical multiplexes. '
        'All numerical weights are frozen in this package, and inference requires no fitting, tissue annotations or outcome data.\n')
    with tarfile.open(root/'multitask_joint_views_predictor.tar.gz','w:gz') as archive:
        for path in sorted(pack.rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts:
                archive.add(path,arcname=path.relative_to(pack),recursive=False)
    print(json.dumps(receipt))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='operation',required=True)
    exp=sub.add_parser('export')
    exp.add_argument('root',type=Path);exp.add_argument('joint',type=Path)
    p=sub.add_parser('predict')
    p.add_argument('pack',type=Path);p.add_argument('input',type=Path);p.add_argument('output',type=Path)
    opt=parser.parse_args()
    if opt.operation=='export':
        export(opt.root,opt.joint);return
    axes=json.loads((opt.pack/'axes.json').read_text())
    ids,x=read_input(opt.input,axes)
    pred=forecast(opt.pack,x)
    with opt.output.open('w',newline='') as stream:
        writer=csv.writer(stream,delimiter='\t',lineterminator='\n'); writer.writerow(['sample_id',*labels(axes,'target')])
        for name,row in zip(ids,pred):
            writer.writerow([name,*row])


if __name__=='__main__':
    main()
