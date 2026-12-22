"""Refit project-only landmark forecasts with paired Avana/Humagne donors removed."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import io

import numpy as np
from threadpoolctl import threadpool_limits

from organoid_adherent_transfer import MATRIX_URL, download
from organoid_trplet_score import axis_map
from pancrispr_clean_refit import censored_csv, impute, learn_mix, write_json
from pancrispr_control_fit import control_folds, fit_weights, local_components
from pancrispr_independent import official_matrix
from pancrispr_independent_refit import hash_file
from pancrispr_landmark import component_forecasts
from pancrispr_symmetric import P, samples

STUDY = '2026-12-05-pancrispr-paired-libraries'


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def permitted_controls(roster, allowed, excluded_patients, excluded_models, held_screens):
    selected = [r for r in roster if r['PatientID'] in allowed - excluded_patients and r['ModelID'] not in excluded_models]
    if held_screens & {r['ScreenID'] for r in selected}:
        raise ValueError('A held screen survived the reference donor and model exclusions')
    return selected


def opposite_library(libraries):
    other = {'Avana':'Humagne-CD','Humagne-CD':'Avana'}
    if set(libraries) - set(other):
        raise ValueError('Unknown receiving library in paired comparison')
    return np.array([other[name] for name in libraries])


def study_folders(root):
    study = root/'analyses'/STUDY
    work = study/'clean_refit'
    work.mkdir(parents=True, exist_ok=True)
    return study, work


def prepare(root):
    study, work = study_folders(root)
    if (work/'development_seal.json').exists():
        raise FileExistsError('Restricted development data already frozen')
    historical = root/'analyses'/P
    roster_seal = json.loads((study/'roster_seal.json').read_text())
    if hash_file(study/'roster.csv') != roster_seal['roster_sha256'] or hash_file(study/'refit_training.json') != roster_seal['refit_training_sha256']:
        raise ValueError('Registry changed after freezing')
    manifest = json.loads((study/'refit_training.json').read_text())
    roster = rows(study/'roster.csv')
    held = {r['PatientID'] for r in roster}
    excluded = set(manifest['historical_excluded_patients']) | held
    excluded_models = set(manifest['excluded_models'])
    admitted = set(manifest['training_patients'])
    if excluded & admitted:
        raise ValueError('Held donor present in training manifest')
    with np.load(historical/'history.npz') as prev, np.load(historical/'project_all.npz') as registry:
        # Only identities, endpoint names and original public feature-selection indices.
        original_lines, pilot = prev['lines'], prev['pilot']
        genes, features = registry['genes'], registry['features']
    metadata_path = root/'source-archives/2026-12-05-broad-organoid-cohort-metadata/depmap_model_metadata.json'
    meta = json.loads(metadata_path.read_text())
    line_map = {line:meta['PatientID'][line] for line in original_lines if meta['PatientID'][line] in admitted and line not in excluded_models}
    if set(original_lines) - set(line_map) != set(manifest['historical_excluded_lines']) or set(line_map.values()) != admitted:
        raise ValueError('Historical molecule-reader allowlist does not match the independent manifest')
    tissue = {}
    for line, donor in line_map.items():
        tissue.setdefault(donor, meta['OncotreeLineage'].get(line) or 'Unknown')
    controls = permitted_controls(rows(historical/'paired_controls_roster.csv'), admitted, excluded, excluded_models, {r['ScreenID'] for r in roster})
    ctrl_ids = np.array([r['ScreenID'] for r in controls]); ctrl_donors = np.array([r['PatientID'] for r in controls]); ctrl_libs = np.array([r['Library'] for r in controls])
    if set(ctrl_ids) != set(manifest['allowed_control_ids']) or set(ctrl_donors) != set(manifest['allowed_control_patients']):
        raise ValueError('Reference selection differs from the independent donor-and-alias manifest')
    if len(set(ctrl_ids)) != len(ctrl_ids):
        raise ValueError('Duplicate calibration screen')
    axis = np.r_[pilot, genes]
    raw_csv = root/'source-archives/organoid-fitness-published/depmap24q4/CRISPRGeneEffect.csv'
    patients, raw, used_lines = censored_csv(raw_csv, line_map, axis)
    if set(used_lines) != set(line_map) or set(patients) != admitted:
        raise ValueError('Missing source line or source donor')
    cut = len(pilot); noncontrol = ~np.isin(patients, ctrl_donors)
    if (set(patients) | set(ctrl_donors)) & excluded:
        raise ValueError('Forbidden donor in fit')
    target = np.empty((len(ctrl_ids), len(axis)), dtype='f4'); files = {}
    for lib in sorted(set(ctrl_libs)):
        take = ctrl_libs == lib; screens = ctrl_ids[take].tolist()
        dest = root/'source-archives'/STUDY/('permitted-controls-'+lib)
        # The older mixed archive contains receiving screens. Only ask the source
        # for permitted samples, then independently align and check the response IDs.
        downloaded = download(dest, screens, [{'id':g} for g in axis], MATRIX_URL)
        target[take], _ = official_matrix(dest, screens, axis)
        np.testing.assert_array_equal(target[take], downloaded.astype('f4'))
        files[lib] = hash_file(dest/'requests.json')
    raw_path = work/'admitted_train.npz'
    np.savez_compressed(raw_path, genes=genes, pilot=pilot, x=raw[:,:cut], y=raw[:,cut:], patients=patients,
                        tissues=[tissue[p] for p in patients], features=features, noncontrol=noncontrol,
                        cids=ctrl_ids, cpatients=ctrl_donors, clibs=ctrl_libs, cvalues=target, cold=raw[axis_map(patients,ctrl_donors)])
    write_json(work/'development_seal.json', dict(utc=datetime.now(timezone.utc).isoformat(), training_sha256=hash_file(raw_path), excluded_patients=sorted(excluded),
               historical_patients=patients.tolist(), permitted_control_patients=ctrl_donors.tolist(), permitted_control_screens=ctrl_ids.tolist(), control_request_hashes=files,
               retained_lines=used_lines, manifest_sha256=hash_file(study/'refit_training.json'), roster_sha256=hash_file(study/'roster.csv'), source_csv_sha256=hash_file(raw_csv)))
    print('Restricted dataset:', len(patients), 'historical patients;', len(controls), 'calibration screens', flush=True)


def learn(source, tag, dest):
    with np.load(source) as u:
        use = u['noncontrol'] if tag == 'control' else np.ones(len(u['patients']),bool)
        names,bins,weights,pooled = learn_mix(u['x'][use],u['y'][use],u['tissues'][use],u['features'])
        np.savez_compressed(dest,names=names,bins=bins,weights=weights,pooled=pooled,patients=u['patients'][use])


def adapted_forecasts(u, pilot, lib, fresh, mix):
    use = np.ones(len(u['patients']), bool) if fresh else u['noncontrol']
    hx, hy = u['x'][use], u['y'][use]
    np.testing.assert_array_equal(mix['patients'], u['patients'][use])
    k = len(u['pilot']); current, old, libraries = u['cvalues'], u['cold'], u['clibs']
    folds, votes = control_folds(u['cpatients']); available = np.isfinite(pilot)
    query = impute(hx, pilot); translated = query.copy(); shift = np.empty((len(query),hy.shape[1]),'f4'); local = {}
    fallback = np.nanmedian(np.c_[hx,hy], axis=0)
    for library in sorted(set(lib)):
        for fold in ([-1] if fresh else np.unique(folds)):
            take = lib == library
            if not fresh:
                take &= folds == fold
            if not take.any():
                continue
            train = (libraries == library) & (folds != fold)
            if not train.any() or (not fresh and set(u['cpatients'][train]) & set(u['cpatients'][take])):
                raise ValueError('Invalid reference donor fold')
            baselines, translated[take], shift[take] = local_components(current[train],old[train],query[take],available[take],k,fallback)
            for name, estimates in baselines.items():
                local.setdefault(name,np.empty_like(shift))[take] = estimates
    predictions = []
    historical_x = impute(hx,hx)
    for inputs in (query,translated):
        bank = component_forecasts(historical_x,hy,inputs,u['features'])
        stack = np.stack([bank[name] for name in mix['names']])
        bank['project'] = np.einsum('gm,mig->ig',mix['weights'][mix['bins']],stack).astype('f4')
        bank['global'] = np.einsum('m,mig->ig',mix['pooled'],stack).astype('f4'); bank['equal'] = stack.mean(0)
        predictions.append(bank)
    raw, translated = predictions
    components = dict(local)
    for name in ['project','ridge_100','pc8','median']:
        n='source_'+('ridge100' if name=='ridge_100' else name)
        components[n] = raw[name]; components[n+'_output_shift'] = raw[name]+shift; components[n+'_both_shifts'] = translated[name]+shift
    return components, raw, translated, shift, local, votes


def freeze(root):
    study, work = study_folders(root); seal=work/'paired_forecast_seal.json'
    if seal.exists():
        raise FileExistsError(seal)
    source=work/'admitted_train.npz'; train_record=json.loads((work/'development_seal.json').read_text())
    if hash_file(source)!=train_record['training_sha256']:
        raise ValueError('Permitted training snapshot changed')
    with np.load(source) as loader:
        u={k:loader[k] for k in loader.files}
    pilot_record=json.loads((study/'pilot_seal.json').read_text())
    if hash_file(study/'inputs.npz')!=pilot_record['input_sha256'] or hash_file(study/'roster.csv')!=pilot_record['roster_sha256']:
        raise ValueError('Held pilot or roster changed after freezing')
    with np.load(study/'inputs.npz') as incoming:
        ids, patients, libraries = incoming['ids'], incoming['patients'], incoming['library']; pilot = incoming['fitness']
        np.testing.assert_array_equal(incoming['pilot'],u['pilot'])
    if set(patients) & set(u['patients']) or set(ids) & set(u['cids']):
        raise ValueError('Calibration/receiving split broken')
    roster=rows(study/'roster.csv'); registered={r['ScreenID']:(r['PatientID'],r['Library']) for r in roster}
    if registered != {i:(p,l) for i,p,l in zip(ids,patients,libraries)}:
        raise ValueError('Receiving pilot sample identities changed')
    cut=len(u['pilot']); observed=u['cvalues'][:,cut:]
    with np.load(work/'control_mix.npz') as cfit, np.load(work/'query_mix.npz') as qfit:
        c,_,_,_,_,votes=adapted_forecasts(u,u['cvalues'][:,:cut],u['clibs'],False,cfit)
        q,raw,translated,shift,local,_=adapted_forecasts(u,pilot,libraries,True,qfit)
        if list(c)!=list(q):raise ValueError('Reference and receiving components differ')
        bins=qfit['bins'];r,j=samples(observed,bins,votes)
        weights,pooled=fit_weights(np.stack([v[r,j] for v in c.values()],axis=1),observed,r,j,bins)
        basis=np.stack(list(q.values()));forecasts=dict(control_fitted=np.einsum('gm,mig->ig',weights[bins],basis),control_pooled=np.einsum('m,mig->ig',pooled,basis),control_equal=basis.mean(0),**local)
        wrong,_,_,_,_,_=adapted_forecasts(u,pilot,opposite_library(libraries),True,qfit)
        forecasts['wrong_library__control_fitted']=np.einsum('gm,mig->ig',weights[bins],np.stack([wrong[n] for n in q]))
        forecasts['wrong_library__project_both_shifts']=wrong['source_project_both_shifts']
    for name in raw:
        forecasts[name]=raw[name]; forecasts[name+'__output_shift']=raw[name]+shift
        forecasts[name+'__both_shifts']=translated[name]+shift
        forecasts[name+'__half_local']=(translated[name]+shift+local['local_median'])*.5
    genes=u['genes'];coverage=np.isfinite(u['y']).mean(0)
    local_coverage=np.min([np.isfinite(observed[u['clibs']==l]-u['cold'][u['clibs']==l,cut:]).mean(0) for l in set(libraries)],axis=0)
    with np.load(root/'analyses'/P/'global_forecasts.npz') as previous:
        panel=np.isin(genes,previous['genes'])
    eligibility=panel&(coverage>=.95)&(local_coverage>=.5)
    cube=np.stack(list(forecasts.values())).astype('f4');out=work/'paired_forecasts.npz'
    if not np.isfinite(cube).all():raise ValueError('Nonfinite forecast')
    np.savez_compressed(out,methods=list(forecasts),ids=ids,patients=patients,library=libraries,genes=genes,registered_panel=panel,eligible=eligibility,
                        eligible_local90=panel&(coverage>=.95)&(local_coverage>=.90),forecasts=cube,components=list(q),weights=weights,pooled=pooled,bins=bins)
    write_json(seal,dict(utc=datetime.now(timezone.utc).isoformat(),forecast_sha256=hash_file(out),matrix_shape=list(cube.shape),
               primary_genes=int(eligibility.sum()),stricter_local90_genes=int((panel&(coverage>=.95)&(local_coverage>=.90)).sum()), methods=list(forecasts),
               inputs={p.name:hash_file(p) for p in [source,study/'inputs.npz',work/'development_seal.json',work/'control_mix.npz',work/'query_mix.npz']},
               historical_patients=len(u['patients']),control_donors=len(set(u['cpatients'])),control_screens=len(u['cids']),test_donors=len(set(patients))))
    print(out, cube.shape, int(eligibility.sum()), hash_file(out), flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=['prepare','control','query','remote-control','remote-query','freeze']);parser.add_argument('root',type=Path,nargs='?');args=parser.parse_args()
    with threadpool_limits(3):
        if args.stage.startswith('remote-'):
            buf=io.BytesIO();learn(io.BytesIO(sys.stdin.buffer.read()),args.stage.split('-')[1],buf);sys.stdout.buffer.write(buf.getvalue())
        elif args.stage=='prepare':prepare(args.root)
        elif args.stage=='freeze':freeze(args.root)
        else:
            _,work=study_folders(args.root);learn(work/'admitted_train.npz',args.stage,work/(args.stage+'_mix.npz'))
