"""Predict new landmark profiles with the frozen project, local and published forest mixture."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path
import zipfile

import numpy as np
from threadpoolctl import threadpool_limits

from pancrispr_forest_reader import predict_one
from pancrispr_independent_refit import fit_one, hash_file, PARAMS
from predict_pancrispr_landmark import align_query, predict as historical
from predict_pancrispr_library import infer, libraries, shift_available


def append_source(components,name,predictions,shift):
    raw,adjusted=np.split(predictions,2)
    components[name]=raw.astype('f4');components[name+'_output_shift']=(raw+shift).astype('f4')
    components[name+'_both_shifts']=(adjusted+shift).astype('f4')


def start_worker(archive):
    # Each worker gets its own ZIP file descriptor. Numerical training and query
    # arrays are inherited read-only from the parent through copy-on-write.
    global ZIP
    ZIP=zipfile.ZipFile(archive)


def generate(i):
    used=FEATURES[i];used=used[used>=0]
    modern=None if OMIT_MODERN else fit_one(TRAIN,Y[:,i],Q,used,GENES[i],{**PARAMS,'n_estimators':int(TREES[i])})
    raw=ZIP.read('ceres-infer/L200_models/model_rd10_'+str(SYMBOLS[i])+'.pkl')
    combined=np.r_[Q[:,used],NATIVE_Q[:,used]]
    older,converted=np.split(predict_one(raw,combined),2)
    return i,modern,older.astype('f4'),converted.astype('f4')


def predict(directory,incoming,archive,workers=4,rf_cache=None,make_rf_job=None,targets=None,all_methods=False):
    global TRAIN,Y,GENES,FEATURES,TREES,Q,NATIVE_Q,SYMBOLS,OMIT_MODERN
    if workers<1:raise ValueError('Workers must be positive')
    manifest=json.loads((directory/'parameters.json').read_text())
    for name in ('parameters.npz','calibration.npz','union.npz','refit_author_query.npz'):
        if hash_file(directory/name)!=manifest['files'][name]:raise ValueError('Changed model file '+name)
    with np.load(directory/'parameters.npz') as z:base={k:z[k] for k in z.files}
    with np.load(directory/'calibration.npz') as z:cal={k:z[k] for k in z.files}
    with np.load(directory/'union.npz') as z:settings={k:z[k] for k in z.files}
    np.testing.assert_array_equal(settings['genes'],base['genes'])
    ids,x,known=align_query(incoming,base['pilot'],base['fill']);labels=libraries(incoming['library'],cal['libraries'],len(x))
    adjusted=shift_available(x,known,cal['input_shift'][labels]);Q=np.r_[x,adjusted]
    NATIVE_Q=(settings['target']+settings['slope']*(Q-settings['source'])).astype('f4')
    # The published code uses full precision for externally supplied converted pilots;
    # predict_one casts the final query matrix to float32 for each tree's split.
    ix={g:i for i,g in enumerate(base['genes'])}
    if targets is not None and (len(set(targets))!=len(targets) or not set(targets)<=set(ix)):raise ValueError('Unknown or repeated target Entrez identifier')
    positions=np.array([ix[k] for k in targets],dtype=int) if targets is not None else np.arange(len(ix))
    with np.load(directory/'refit_author_query.npz') as r:
        np.testing.assert_array_equal(r['genes'],base['genes']);np.testing.assert_array_equal(r['pilot'],base['pilot'])
        GENES=r['genes'][positions];TRAIN=r['train'];Y=r['y'][:,positions];FEATURES=r['features'][positions];TREES=r['tree_counts'][positions]
    SYMBOLS=base['symbols'][positions];schema=dict(genes=GENES,ids=np.tile(ids,2),variants=np.repeat(['raw','paired'],len(ids)))
    if make_rf_job:
        if make_rf_job.exists():raise FileExistsError(make_rf_job)
        np.savez_compressed(make_rf_job,**schema,train=TRAIN,y=Y,features=FEATURES,tree_counts=TREES,query=Q);return None
    if archive is None:raise ValueError('Supply the publisher archive with --archive')
    digest=hashlib.md5()
    with archive.open('rb') as src:
        for chunk in iter(lambda:src.read(4*1024**2),b''):digest.update(chunk)
    if digest.hexdigest()!=manifest['authors_md5']:raise ValueError('Original goloco archive differs from publisher MD5')
    OMIT_MODERN=rf_cache is not None
    banks={name:np.empty((len(Q),len(GENES)),dtype='f4') for name in ('modern_RF','authored','authored_native_units')}
    if rf_cache:
        with np.load(rf_cache) as cache:
            for name,expected in schema.items():np.testing.assert_array_equal(expected,cache[name])
            if 'query_sha256' not in cache or str(cache['query_sha256'])!=hashlib.sha256(np.ascontiguousarray(Q).tobytes()).hexdigest():raise ValueError('Cached modern forest belongs to a different query')
            banks['modern_RF'][:]=cache['predictions']
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('fork'),initializer=start_worker,initargs=(archive,)) as pool:
        for i,modern,older,converted in pool.map(generate,range(len(GENES)),chunksize=12):
            if modern is not None:banks['modern_RF'][:,i]=modern
            banks['authored'][:,i]=older;banks['authored_native_units'][:,i]=converted
    _,shared,_=infer(base,cal,incoming,'components');parts={k:v[:,positions] for k,v in shared.items()};shift=cal['shift'][labels][:,positions]
    append_source(parts,'modern_RF',banks['modern_RF'],shift)
    for name in ('authored','authored_native_units'):
        b=banks[name];append_source(parts,name+'_native',b,shift)
        cy,cx,slope=[settings[name+'_'+k][positions] for k in ('center_y','center_x','slope')]
        append_source(parts,name+'_affine40',cy+slope*(b-cx),shift)
    design=np.stack([parts[k] for k in settings['components']]);w=settings['weights'][base['bins'][positions]]
    result=dict(ids=ids,genes=GENES,symbols=SYMBOLS,pilot=base['pilot'],measured_pilot=known,eligible=cal['eligible'][positions],
                fitness=np.einsum('gm,mig->ig',w,design).astype('f4'),
                pooled=np.einsum('m,mig->ig',settings['pooled'],design).astype('f4'))
    if all_methods:
        # Keep the canonical 1,009-patient output calibration and the matched
        # 939-patient-only post-hoc calibration as separately labeled methods.
        cube={};budgets={}
        def save(n,v,budget):
            if n in cube:raise ValueError('Duplicate method '+n)
            cube[n]=v.astype('f4');budgets[n]=budget
        def extend(name,raw,translated):
            save(name,raw,'historical');save(name+'__output_shift',raw+shift,'matched_library')
            save(name+'__both_shifts',translated+shift,'matched_library');save(name+'__half_local',(translated+shift+parts['local_median'])*.5,'matched_library')
        for n in ('local_ridge_0.25','local_ridge_4.0','local_ridge_16.0','local_median'):save(n,parts[n],'matched_library')
        source=historical(base,incoming,True)[2];converted=historical(base,dict(ids=ids,pilot=base['pilot'],fitness=adjusted),True)[2]
        for n,raw in source.items():extend(n,raw[:,positions],converted[n][:,positions])
        for name in ('authored','authored_native_units'):
            original=banks[name];get=lambda k:settings[name+'_full_'+k][positions]
            for label,converted_values in [('native',original),('offset',original+get('offset')),('affine40',get('center_y')+get('slope')*(original-get('center_x')))]:
                first,second=np.split(converted_values,2);extend('goloco_'+name+'_'+label,first,second)
        extend('refit_published_RF',*np.split(banks['modern_RF'],2))
        component=np.stack([parts[n] for n in cal['components']]);groups=cal['bins'][positions]
        save('control_fitted',np.einsum('gm,mig->ig',cal['weights'][groups],component),'matched_library')
        save('control_pooled',np.einsum('m,mig->ig',cal['pooled'],component),'matched_library')
        save('control_equal',component.mean(0),'matched_library');save('control_local_mean',parts['local_mean'],'matched_library')
        for label,recipe in json.loads(str(settings['recipes'])).items():
            branch_recipe=recipe['components'];lookup={}
            # A single-backbone trial substitutes its three forecasts in the
            # original registered positions. Full and ablated recipes already
            # use the explicit source names from the union.
            for n in branch_recipe:
                original_name=n
                if label in ('modern_RF','authored_native','authored_affine40','authored_native_units_native','authored_native_units_affine40') and n.startswith('source_project'):
                    original_name=label+n[len('source_project'):]
                lookup[n]=parts[original_name]
            matrix=np.stack([lookup[n] for n in branch_recipe])
            weights=np.asarray(recipe['weights'])[groups];pooled=np.asarray(recipe['pooled'])
            save('symmetric_'+label+'_fitted',np.einsum('gm,mig->ig',weights,matrix),'post_unblinding')
            save('symmetric_'+label+'_pooled',np.einsum('m,mig->ig',pooled,matrix),'post_unblinding')
        result.update(methods=np.array(list(cube)),budgets=np.array(list(budgets.values())),forecasts=np.stack(list(cube.values())))
    for key in ('library','patients','tissues','primary'):
        if key in incoming:
            values=np.asarray(incoming[key])
            if values.shape!=ids.shape:raise ValueError('Sample metadata shape differs: '+key)
            result[key]=values
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('model',type=Path);p.add_argument('query',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--archive',type=Path);p.add_argument('--workers',type=int,default=4);p.add_argument('--targets',nargs='+')
    p.add_argument('--all-methods',action='store_true');p.add_argument('--rf-cache',type=Path);p.add_argument('--make-rf-job',action='store_true');args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    with np.load(args.query) as z,threadpool_limits(1):
        output=predict(args.model,z,args.archive,args.workers,args.rf_cache,args.output if args.make_rf_job else None,args.targets,args.all_methods)
    if output is not None:np.savez_compressed(args.output,**output)
