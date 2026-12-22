"""Estimate unmeasured Chronos effects with a frozen library-specific calibration."""
import argparse
from pathlib import Path
import numpy as np
from predict_pancrispr_landmark import align_query, predict


def libraries(labels,known,n):
    labels=np.asarray(labels).astype(str);standard=list(known)
    if labels.shape!=(n,):raise ValueError('Provide one library name per sample')
    if set(labels)-set(standard):raise ValueError('Unknown library: '+str(sorted(set(labels)-set(standard))))
    return np.array([standard.index(label) for label in labels])


def shift_available(values,observed,offset):
    return np.where(observed,np.asarray(values)-offset,values).astype('f4')


def infer(model,cal,incoming,mode):
    if mode not in ('components','control_fitted','project__both_shifts','control_pooled','control_equal','control_local_mean'):raise ValueError('Unknown calibration mode')
    np.testing.assert_array_equal(model['genes'],cal['genes']);np.testing.assert_array_equal(model['pilot'],cal['pilot'])
    ids,x,observed=align_query(incoming,model['pilot'],model['fill'])
    labels=libraries(incoming['library'],cal['libraries'],len(x))
    output={} if mode=='components' else np.empty((len(x),len(cal['genes'])),dtype='f4')
    for start in range(0,len(ids),16):
        sub=slice(start,start+16);q=x[sub];indexes=labels[sub];shift=cal['shift'][indexes]
        adjusted=shift_available(q,observed[sub],cal['input_shift'][indexes])
        def source(query,components):
            return predict(model,dict(ids=ids[sub],pilot=cal['pilot'],fitness=query),components)[2]
        changed=source(adjusted,mode!='project__both_shifts')
        if mode=='project__both_shifts':
            output[sub]=changed['project']+shift;continue
        raw=source(q,True);parts={}
        for name,key in [('source_project','project'),('source_ridge100','ridge_100'),('source_pc8','pc8'),('source_median','median')]:
            parts[name]=raw[key];parts[name+'_output_shift']=raw[key]+shift;parts[name+'_both_shifts']=changed[key]+shift
        for ilib in np.unique(indexes):
            rows=indexes==ilib;prefix=str(ilib)+'_';normalized=np.clip((q[rows]-cal[prefix+'mean_x'])/cal[prefix+'sd'],-6,6)
            cross=normalized@cal[prefix+'z'].T/len(cal['pilot'])
            local={'local_mean':cal[prefix+'mean_y'],'local_median':cal[prefix+'center']}
            for r in (.25,4.,16.):local['local_ridge_'+str(r)]=local['local_mean']+cross@cal[prefix+'dual_'+str(r)]
            for key,values in local.items():
                if key not in parts:parts[key]=np.empty((len(q),len(cal['genes'])),dtype='f4')
                parts[key][rows]=values
        stacked=np.stack([parts[n] for n in cal['components']]).astype('f4')
        if mode=='components':
            for name in cal['components']:
                if name not in output:output[name]=np.empty((len(x),len(cal['genes'])),dtype='f4')
                output[name][sub]=parts[name]
        elif mode=='control_fitted':output[sub]=np.einsum('gm,mig->ig',cal['weights'][cal['bins']],stacked)
        elif mode=='control_pooled':output[sub]=np.einsum('m,mig->ig',cal['pooled'],stacked)
        elif mode=='control_equal':output[sub]=stacked.mean(0)
        else:output[sub]=parts['local_mean']
    return ids,output,observed


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('parameters','calibration','query','destination'):p.add_argument(name,type=Path)
    p.add_argument('--mode',choices=('control_fitted','project__both_shifts','control_pooled','control_equal','control_local_mean'),default='control_fitted')
    args=p.parse_args()
    if args.destination.exists():raise FileExistsError(args.destination)
    with np.load(args.parameters) as base,np.load(args.calibration) as c,np.load(args.query) as query:
        model={k:base[k] for k in base.files};cal={k:c[k] for k in c.files}
        ids,fit,seen=infer(model,cal,query,args.mode)
        np.savez_compressed(args.destination,ids=ids,genes=model['genes'],symbols=model['symbols'],fitness=fit,pilot=model['pilot'],measured_pilot=seen,eligible=cal['eligible'],mode=args.mode)
