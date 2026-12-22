"""Fit frozen-control calibrations and assemble donor-excluded Avana forecast banks."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

from pancrispr_control_fit import fit_weights
from pancrispr_independent_refit import hash_file
from pancrispr_landmark_score import output_fit
from pancrispr_symmetric import samples,P
from pancrispr_clean_refit import write_json


def restricted_fit(x,y,eligible):
    # Preserve complete inference coverage but estimate shrinkage for the primary
    # targets using their own prespecified, donor-restricted support panel.
    full=output_fit(x,y);within=output_fit(x[:,eligible],y[:,eligible])
    for key in full:full[key][eligible]=within[key]
    return full


def affine(x,settings):
    return (settings['center_y']+settings['slope']*(x-settings['center_x'])).astype('f4')


def build_sources(root,study):
    a=study/'clean_refit'
    with np.load(a/'development.npz') as u,np.load(a/'authored_forecasts.npz') as old,np.load(root/'analyses'/P/'global_forecasts.npz') as panel,np.load(a/'query_calibration.npz') as qcal,np.load(a/'query_raw_historical.npz') as trained:
        genes=u['genes'];pilot=u['pilot'];registered=np.isin(genes,panel['genes']);eligible=registered&(u['coverage']>=.95)&qcal['coverage']
        y=u['y'];non=u['noncontrol'];bins=trained['bins']
        calibrators={}
        for name in ('authored','authored_native_units'):
            for tag,labels in [('control',y[non]),('query',y)]:
                fit=restricted_fit(old[tag+'_historic_'+name],labels,eligible)
                for k,v in fit.items():calibrators[tag+'_'+name+'_'+k]=v
        for tag in ('control','query'):
            with np.load(a/(tag+'_calibration.npz')) as cal,np.load(a/(tag+'_rf.npz')) as rf,np.load(a/(tag+'_raw_historical.npz')) as r,np.load(a/(tag+'_adjusted_historical.npz')) as shifted:
                np.testing.assert_equal(rf['genes'],genes);np.testing.assert_equal(rf['ids'],np.tile(cal['ids'],2))
                import hashlib
                query_hash=hashlib.sha256(np.ascontiguousarray(np.r_[cal['raw'],cal['adjusted']]).tobytes()).hexdigest()
                if str(rf['query_sha256'])!=query_hash:raise ValueError('Wrong modern forest query')
                raw={};adj={};parts=dict(zip(r['names'],r['forecasts']));sparts=dict(zip(shifted['names'],shifted['forecasts']))
                for label,key in [('source_project','project'),('source_ridge100','ridge_100'),('source_pc8','pc8'),('source_median','median')]:
                    raw[label]=parts[key];adj[label]=sparts[key]
                raw['modern_RF'],adj['modern_RF']=np.split(rf['predictions'],2)
                for name in ('authored','authored_native_units'):
                    # The target-side adapter is fit without reference patients for
                    # the symmetric calibration, including its out-of-fold controls.
                    fit={k:calibrators['control_'+name+'_'+k] for k in ('center_x','center_y','slope')}
                    for side,bank in [('raw',raw),('adjusted',adj)]:
                        forecasts=old[tag+'_'+side+'_'+name];bank[name+'_native']=forecasts;bank[name+'_affine40']=affine(forecasts,fit)
                labs=u['clibs'] if tag=='control' else u['qlibs'];people=u['cpatients'] if tag=='control' else u['qpatients']
                common=dict(genes=genes,pilot=pilot,ids=cal['ids'],patients=people,library=labs,names=list(raw),raw=np.stack(list(raw.values())),eligible=eligible,registered_panel=registered,bins=bins)
                dest=a/(tag+'_sources.npz')
                np.savez_compressed(dest,**common)
                write_json(a/(tag+'_sources_seal.json'),dict(utc=datetime.now(timezone.utc).isoformat(),forecast_sha256=hash_file(dest),patients=len(cal['ids']),sources=list(raw),development_sha256=hash_file(a/'development.npz')))
                np.savez_compressed(a/(tag+'_shifted_sources.npz'),genes=genes,ids=cal['ids'],names=list(adj),forecasts=np.stack(list(adj.values())))
    np.savez_compressed(a/'output_calibrators.npz',genes=genes,eligible=eligible,registered_panel=registered,**calibrators)


def load_components(a,tag):
    with np.load(a/(tag+'_sources.npz')) as r,np.load(a/(tag+'_shifted_sources.npz')) as s,np.load(a/(tag+'_calibration.npz')) as c:
        names=r['names'];raw=dict(zip(names,r['raw']));adj=dict(zip(s['names'],s['forecasts']));shift=c['shift'];liblocal=dict(zip(c['local_names'],c['local']))
        shared={n:liblocal[n] for n in ('local_median','local_mean','local_ridge_0.25','local_ridge_4.0','local_ridge_16.0')}
        for n in ('source_project','source_ridge100','source_pc8','source_median'):
            shared[n]=raw[n];shared[n+'_output_shift']=raw[n]+shift;shared[n+'_both_shifts']=adj[n]+shift
    return shared,raw,adj,shift


def freeze(root,study):
    a=study/'clean_refit';receipt=a/'clean_forecast_seal.json'
    if receipt.exists():raise FileExistsError(receipt)
    c,cr,ct,cs=load_components(a,'control');q,qr,qt,qs=load_components(a,'query')
    with np.load(a/'development.npz') as u,np.load(a/'query_sources.npz') as so,np.load(a/'control_calibration.npz') as sc:
        genes=u['genes'];bins=so['bins'];ids=u['qids'];patients=u['qpatients'];tissues=u['qtissues'];library=u['qlibs'];primary=u['qprimary'];eligible=so['eligible'];registered=so['registered_panel'];y=u['cvalues'][:,len(u['pilot']):];r,j=samples(y,bins,sc['votes']);omit=u['omitted']
    # The full set of frozen source/model families has a known width. Write each
    # forecast directly to external research storage to avoid a second large RAM copy.
    temporary=a/'clean_forecast_matrix.npy';cube=np.lib.format.open_memmap(temporary,mode='w+',dtype='f4',shape=(142,len(ids),len(genes)));names=[];budgets=[];per_hash={};weights={}
    import hashlib
    def save(name,values,budget):
        if name in names or values.shape!=(len(ids),len(genes)) or not np.isfinite(values).all():raise ValueError('Invalid forecast '+name)
        ix=len(names);cube[ix]=values;per_hash[name]=hashlib.sha256(np.ascontiguousarray(cube[ix]).tobytes()).hexdigest();names.append(name);budgets.append(budget)
    def extend(name,raw,trans):
        save(name,raw,'historical');save(name+'__output_shift',raw+qs,'matched_library');save(name+'__both_shifts',trans+qs,'matched_library');save(name+'__half_local',(trans+qs+q['local_median'])*.5,'matched_library')
    for n in ('local_ridge_0.25','local_ridge_4.0','local_ridge_16.0','local_median'):save(n,q[n],'matched_library')
    with np.load(a/'query_raw_historical.npz') as rb,np.load(a/'query_adjusted_historical.npz') as ab:
        for name,raw,shifted in zip(rb['names'],rb['forecasts'],ab['forecasts']):extend(name,raw,shifted)
    with np.load(a/'authored_forecasts.npz') as pub,np.load(a/'output_calibrators.npz') as params:
        for name in ('authored','authored_native_units'):
            raw=pub['query_raw_'+name];adjusted=pub['query_adjusted_'+name];fit={k:params['query_'+name+'_'+k] for k in ('center_x','center_y','slope','offset')}
            for suffix,x,z in [('native',raw,adjusted),('offset',raw+fit['offset'],adjusted+fit['offset']),('affine40',affine(raw,fit),affine(adjusted,fit))]:extend('goloco_'+name+'_'+suffix,x,z)
    extend('refit_published_RF',qr['modern_RF'],qt['modern_RF'])
    def learned(label,ctrl,test):
        keys=list(ctrl);sample=np.stack([ctrl[n][r,j] for n in keys],axis=1);w,g=fit_weights(sample,y,r,j,bins);design=np.stack([test[n] for n in keys]).astype('f4')
        fitted=np.einsum('gm,mig->ig',w[bins],design).astype('f4');pooled=np.einsum('m,mig->ig',g,design).astype('f4')
        weights[label]=dict(components=keys,by_bin=w.tolist(),pooled=g.tolist())
        if label=='replayed_project':
            for n,v in [('control_fitted',fitted),('control_pooled',pooled),('control_equal',design.mean(0)),('control_local_mean',q['local_mean'])]:save(n,v,'matched_library')
        save('symmetric_'+label+'_fitted',fitted,'symmetric');save('symmetric_'+label+'_pooled',pooled,'symmetric')
    learned('replayed_project',c,q);fullc=dict(c);fullq=dict(q)
    for n in ('modern_RF','authored_native','authored_affine40','authored_native_units_native','authored_native_units_affine40'):
        ac=dict(c);aq=dict(q)
        for suf,train,pred in [('',cr[n],qr[n]),('_output_shift',cr[n]+cs,qr[n]+qs),('_both_shifts',ct[n]+cs,qt[n]+qs)]:
            ac['source_project'+suf]=train;aq['source_project'+suf]=pred;fullc[n+suf]=train;fullq[n+suf]=pred
        learned(n,ac,aq)
    for label,valid in [('local_only',lambda n:n.startswith('local_')),('shared_no_project',lambda n:not n.startswith('source_project'))]:
        learned(label,{n:c[n] for n in c if valid(n)},{n:q[n] for n in q if valid(n)})
    learned('unrestricted',fullc,fullq)
    for label,prefix in [('without_project','source_project'),('without_modern','modern_RF'),('without_public','authored'),('without_local','local_')]:
        learned(label,{n:fullc[n] for n in fullc if not n.startswith(prefix)},{n:fullq[n] for n in fullq if not n.startswith(prefix)})
    if len(names)!=142:raise ValueError('Wrong number of frozen methods')
    cube.flush();dest=a/'clean_forecasts.npz';np.savez(dest,genes=genes,ids=ids,patients=patients,tissues=tissues,library=library,primary=primary,eligible=eligible,registered_panel=registered,methods=names,budgets=budgets,forecasts=cube)
    del cube;temporary.unlink()  # The uncompressed NPZ contains the identical matrix.
    write_json(a/'clean_weights.json',weights)
    write_json(receipt,dict(utc=datetime.now(timezone.utc).isoformat(),forecast_sha256=hash_file(dest),methods=len(names),samples=len(ids),genes=len(genes),eligible=int(eligible.sum()),registered=int(registered.sum()),omitted_patients=len(omit),source_hashes={f.name:hash_file(f) for f in [a/'development_seal.json',a/'native_bridges.npz',a/'control_sources_seal.json',a/'query_sources_seal.json',a/'control_rf.npz',a/'query_rf.npz',a/'authored_receipt.json',a/'clean_weights.json']},per_method_float32_sha256=per_hash,exposure='All historical responses from the registered excluded patients omitted before numeric parsing.'))
    print('Frozen clean bank',len(names),len(ids),eligible.sum(),hash_file(dest),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['sources','freeze']);p.add_argument('root',type=Path);p.add_argument('study',type=Path);args=p.parse_args()
    with threadpool_limits(3):{'sources':build_sources,'freeze':freeze}[args.stage](args.root,args.study)
