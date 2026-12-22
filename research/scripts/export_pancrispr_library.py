"""Build the portable library calibration from the frozen source and matched development controls."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import warnings

import numpy as np

from pancrispr_independent import official_matrix
from pancrispr_independent_refit import hash_file
from predict_pancrispr_library import infer


PRIMARY='2026-12-05-pancrispr-landmark'
SECOND='2026-12-05-pancrispr-second'


def export(root):
    study=root/'analyses'/PRIMARY;new=study/'portable-library';new.mkdir(exist_ok=True)
    old=study/'portable';sources=root/'source-archives'/PRIMARY
    controls=list(csv.DictReader((study/'paired_controls_roster.csv').open()))
    source_base=old/'parameters.npz';control_file=study/'control_fit_equal_votes.npz';paired=study/'paired_parameters.npz'
    sources_checked={}
    for path,expected in [(source_base,json.loads((old/'verification.json').read_text())['files']['parameters.npz']),
            (control_file,json.loads((study/'control_fit_equal_votes_seal.json').read_text())['forecast_sha256']),
            (paired,json.loads((study/'paired_query.json').read_text())['parameters_sha256'])]:
        if hash_file(path)!=expected:raise ValueError('Changed frozen input '+str(path))
        sources_checked[path.name]=expected
    with np.load(source_base) as f,np.load(control_file) as w,np.load(paired) as c,np.load(study/'history.npz') as h:
        model={k:f[k] for k in f.files};geo=model['genes'];pilot=model['pilot'];shared=np.r_[pilot,geo]
        np.testing.assert_array_equal(geo,c['genes']);np.testing.assert_array_equal(geo,w['genes'])
        held_ids=w['ids'];expected={n:v for n,v in zip(w['methods'],w['predictions'])}
        cal={k:c[k] for k in ('genes','pilot','libraries','shift','input_shift','eligible')}
        cal.update({k:w[k] for k in ('components','weights','pooled')});cal['bins']=model['bins']
        donors={r['PatientID'] for r in controls}
        train=~np.isin(h['patients'],list(donors));col={g:i for i,g in enumerate(h['targets'])};k=[col[g] for g in geo]
        fallback=np.r_[np.nanmedian(h['train_pilot'][train],axis=0),np.nanmedian(h['train_y'][train][:,k],axis=0)]
    cut=len(pilot)
    for i,lib in enumerate(cal['libraries']):
        ids=[r['ScreenID'] for r in controls if r['Library']==lib]
        directory=sources/('paired-controls-'+lib);values,_=official_matrix(directory,ids,shared);values=values.astype('f4')
        sources_checked[directory.name]=hash_file(directory/'requests.json')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning);med=np.nanmedian(values,axis=0)
        med=np.where(np.isfinite(med),med,fallback)
        imputed=np.where(np.isfinite(values),values,med)
        # Match the author's original contiguous NumPy reductions on separate pilot/target arrays.
        x=np.ascontiguousarray(imputed[:,:cut]);y=np.ascontiguousarray(imputed[:,cut:])
        sx=np.maximum(x.std(0),.035);mx=x.mean(0);my=y.mean(0);z=np.clip((x-mx)/sx,-6,6);kernel=z@z.T/cut
        prefix=str(i)+'_';cal.update({prefix+'mean_x':mx,prefix+'sd':sx,prefix+'z':z,prefix+'mean_y':my,prefix+'center':med[cut:]})
        for strength in (.25,4.,16.):cal[prefix+'dual_'+str(strength)]=np.linalg.solve(kernel+strength*np.eye(len(x)),y-my)
    output=new/'calibration.npz';np.savez_compressed(output,**cal)
    with np.load(study/'paired_project.npz') as b:
        np.testing.assert_array_equal(held_ids,b['ids']);paired_project=b['forecasts'][b['names'].tolist().index('project')]
    results={};ids_list=held_ids.tolist();libs=cal['libraries'].tolist();example=None
    for cohort in (PRIMARY,SECOND):
        folder=root/'analyses'/cohort;roster={r['ScreenID']:r['Library'] for r in csv.DictReader((folder/'roster.csv').open())}
        with np.load(folder/'inputs.npz') as b:
            ids=b['ids'];values=np.where(b['measured_pilot'],b['test_pilot'],np.nan);query=dict(ids=ids,pilot=pilot[::-1],fitness=values[:,::-1],library=np.array([roster[x] for x in ids]))
        if example is None:example={k:(v if k=='pilot' else v[:2]) for k,v in query.items()}
        pos=[ids_list.index(s) for s in ids]
        target={name:v[pos] for name,v in expected.items()};target['project__both_shifts']=paired_project[pos]+cal['shift'][[libs.index(v) for v in query['library']]]
        results[cohort]={}
        for mode,truth in target.items():
            seen,out,mask=infer(model,cal,query,mode);np.testing.assert_array_equal(seen,ids)
            error=np.abs(out-truth);results[cohort][mode]={'max':float(error.max()),'mean':float(error.mean()),'predictions':int(out.size)}
            if error.max()>1e-4:raise ValueError(f'Portable predictor differs for {cohort}/{mode}: {error.max()}')
    np.savez_compressed(new/'example_query.npz',**example)
    scripts=Path(__file__).parent
    for f in ('predict_pancrispr_landmark.py','predict_pancrispr_library.py'):shutil.copyfile(scripts/f,new/f)
    shutil.copyfile(scripts.parent/'docs/predict_pancrispr_library.md',new/'README.md')
    # The base weights are shared with the historical model. Include them once in the distributable archive.
    archive=new/'l200_library_predictor.tar.gz';members={n:new/n for n in ('README.md','calibration.npz','example_query.npz','predict_pancrispr_library.py','predict_pancrispr_landmark.py')}
    members['parameters.npz']=source_base;members['pilot.tsv']=old/'pilot.tsv'
    with tarfile.open(archive,'w:gz',compresslevel=2) as tar:
        for name,path in members.items():tar.add(path,arcname=name)
    with tarfile.open(archive) as tar:
        for member in tar:
            h=hashlib.sha256()
            with tar.extractfile(member) as f:
                for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
            if h.hexdigest()!=hash_file(members[member.name]):raise ValueError('Packed file changed')
    report=dict(sources=sources_checked,member_hashes={k:hash_file(v) for k,v in members.items()},reproduction=results,
                archive_sha256=hash_file(archive),archive_bytes=archive.stat().st_size)
    (new/'verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report['reproduction']),report['archive_bytes'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);args=p.parse_args();export(args.root)
