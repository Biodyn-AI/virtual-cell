"""Predict unmeasured Sanger knockout effects from 190 landmarks with local, forest and kernel sources."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import zipfile

import numpy as np
from threadpoolctl import threadpool_limits

from fresh_organoid_sanger_predict import read_landmarks


def selected_targets(genes,requested):
    if requested is None:return np.arange(len(genes))
    position={g:i for i,g in enumerate(genes)}
    if not requested or len(set(requested))!=len(requested) or set(requested)-set(position):
        raise ValueError('Requested targets must be distinct symbols in targets.tsv')
    return np.array([position[g] for g in requested])


def calibrate(model, stem, raw, selected):
    offset,cy,cx,slope=[model[stem+'_'+k][selected] for k in ('offset','center_y','center_x','slope')]
    return {stem+'_offset':raw+offset,stem+'_affine40':cy+slope*(raw-cx)}


def initialize_workers(archive,model,query,mapped):
    global ARCHIVE,MODELS,QUERY,MAPPED
    ARCHIVE=zipfile.ZipFile(archive);MODELS=model;QUERY=query;MAPPED=mapped


def single_forest(index):
    from pancrispr_forest_reader import predict_one
    from sanger_refit import fit_one,PARAMS
    model=MODELS;indices=model['features'][index];used=indices[indices>=0];gene=model['genes'][index]
    entry=ARCHIVE.getinfo('ceres-infer/L200_models/model_rd10_'+gene+'.pkl')
    if entry.CRC!=model['archive_crc'][index] or entry.file_size!=model['archive_size'][index]:
        raise ValueError('The authored forest does not match the published archive for '+gene)
    original=predict_one(ARCHIVE.read(entry),MAPPED[:,used]).astype('f4')
    params=dict(PARAMS,n_estimators=int(model['trees'][index]))
    modern=fit_one(model['x'],model['y'][:,index],QUERY,indices,model['entrez'][index],params)
    return original,modern


def assemble(model,query,selected,original,modern):
    from sanger_joint_kernels import component_forecasts,predict_kernels
    y=model['y'][:,selected];x=model['x'];query=np.asfortranarray(query)
    parts=component_forecasts(x,y,query,model['features'][selected]);parts.update(predict_kernels(x,y,query))
    parts.update(goloco_native=original,local_refit=modern);parts.update(calibrate(model,'goloco',original,selected));parts.update(calibrate(model,'local_refit',modern,selected))
    pred=np.stack([parts[n] for n in model['components']]);w=model['weights'][model['bins'][selected]]
    return np.einsum('gm,mig->ig',w,pred).astype('f4')


def predict(model,query,selected,archive,workers):
    from sanger_joint_kernels import quantile_transfer
    if workers<1:raise ValueError('The worker count must be positive')
    query=np.asfortranarray(query);mapped=quantile_transfer(model['x'],model['reference'],query)
    if workers==1:
        initialize_workers(archive,model,query,mapped)
        try:forest=[single_forest(i) for i in selected]
        finally:ARCHIVE.close()
    else:
        methods=multiprocessing.get_all_start_methods();context=multiprocessing.get_context('fork' if 'fork' in methods else 'spawn')
        with ProcessPoolExecutor(max_workers=workers,mp_context=context,initializer=initialize_workers,initargs=(archive,model,query,mapped)) as pool:
            forest=list(pool.map(single_forest,selected,chunksize=8))
    original,modern=(np.stack(v,axis=1) for v in zip(*forest))
    return assemble(model,query,selected,original,modern)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('landmarks',type=Path);parser.add_argument('output',type=Path);parser.add_argument('--archive',type=Path,required=True,help='Published ceres-infer.zip (Zenodo 14251390)')
    parser.add_argument('--parameters',type=Path,default=Path(__file__).with_name('parameters.npz'));parser.add_argument('--targets',nargs='+',help='Optional subset of symbols in targets.tsv');parser.add_argument('--workers',type=int,default=1);args=parser.parse_args()
    with np.load(args.parameters) as src,args.landmarks.open() as stream:
        model={k:src[k] for k in src.files};ids,x=read_landmarks(stream,model['pilot'])
    ix=selected_targets(model['genes'],args.targets)
    with threadpool_limits(limits=1):scores=predict(model,x,ix,args.archive,args.workers)
    with args.output.open('w',newline='') as stream:
        writer=csv.writer(stream,delimiter='\t',lineterminator='\n');writer.writerow(['gene_symbol',*ids]);writer.writerows([g,*[format(float(v),'.9g') for v in row]] for g,row in zip(model['genes'][ix],scores.T))


if __name__=='__main__':main()
