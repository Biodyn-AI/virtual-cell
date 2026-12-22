"""Reconstruct independently assayed knockout effects across the Broad and Sanger laboratories."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from organoid_recipient_calibration_score import weighted_correlation
from organoid_trplet import digest
from organoid_trplet_score import axis_map
from organoid_weke_score import paired
from pancrispr_landmark import component_forecasts, convex_weights, group_folds
from pancrispr_landmark_data import STUDY
from pancrispr_landmark_score import calibrations, output_fit

PHYSICAL = '2026-12-05-pancrispr-physical'
LABS = ('broad', 'sanger')


def selected_rows(path, cells, gene_names):
    """Parse only whitelisted numeric rows. Preserve the requested donor and gene order."""
    wanted = set(gene_names)
    if len(wanted) != len(gene_names):
        raise ValueError('Duplicate requested gene')
    rows = {}
    with path.open(newline='') as stream:
        reader = csv.reader(stream)
        header = next(reader)
        indexes = [header.index(cell) for cell in cells]
        for row in reader:
            if row[0] in wanted:
                if row[0] in rows:
                    raise ValueError('Repeated experimental target')
                rows[row[0]] = [float(row[i]) if row[i] not in ('', 'NA') else np.nan for i in indexes]
    return np.asarray([rows[g] for g in gene_names], dtype=float).T


def development_targets(path, cells, symbols):
    frame = pd.read_csv(path, usecols=['gene', *cells], index_col='gene')
    return frame.loc[symbols, cells].to_numpy(dtype=float).T


def fit_components(x, y, query, features, tissue):
    """Fit the same 16-component mixture with all weight selection inside the historical tissues."""
    folds = group_folds(tissue)
    row, col = np.where(np.isfinite(y))
    oof = None
    for fold in np.unique(folds):
        held = np.flatnonzero(folds == fold)
        training = folds != fold
        bank = component_forecasts(x[training], y[training], x[held], features)
        names = [name for name in bank if name != 'published_features_ridge']
        if oof is None:
            oof = np.empty((len(row), len(names)), dtype='f4')
        subset = np.flatnonzero(folds[row] == fold)
        indices = np.searchsorted(held, row[subset])
        for i, name in enumerate(names):
            oof[subset, i] = bank[name][indices,col[subset]]
    observed = y[row, col]
    spread = np.nanstd(y,axis=0)
    bins = np.searchsorted(np.quantile(spread, [.25,.5,.75]), spread)
    global_weights = convex_weights(oof, observed)
    group_weights = []
    for group in range(4):
        subset = bins[col] == group
        group_weights.append(.75 * convex_weights(oof[subset], observed[subset]) + .25 * global_weights)
    bank = component_forecasts(x, y, query, features)
    stacked = np.stack([bank[name] for name in names])
    bank['project'] = np.einsum('gm,mig->ig', np.array(group_weights)[bins], stacked)
    bank['global'] = np.einsum('m,mig->ig', global_weights, stacked)
    bank['equal'] = stacked.mean(axis=0)
    return bank


def prepare(root):
    study = root/'analyses'/PHYSICAL
    study.mkdir(exist_ok=True)
    old = root/'analyses/2026-11-30-fitness-transfer'
    primary = root/'analyses'/STUDY
    with np.load(old/'inputs.npz') as roster, np.load(primary/'inputs.npz') as reference, np.load(primary/'project_all.npz') as model:
        # Only metadata are read from the previous paired-screen experiment.
        cells, patients, tissues, dev = (roster[key] for key in ('cells','patients','tissues','development'))
        pilot = reference['pilot']
        reference_median = np.median(reference['train_pilot'], axis=0)
        genes, symbols, features = (model[key] for key in ('genes','symbols','features'))
    if len(set(patients)) != len(cells) or set(tissues[dev]) & set(tissues[~dev]):
        raise ValueError('Historical split leaks patients or tissues')
    labels = pd.read_csv(root/'source-archives'/STUDY/'PC9SKMELCOLO_L200_CERES_Features.csv').feature
    by_id = {re.search(r'\((\d+)\)', label)[1]: label.split(' (')[0] for label in labels}
    available = set.intersection(*(set(pd.read_csv(old/(lab+'.csv'), usecols=['gene']).gene) for lab in LABS))
    shared = np.array([by_id[k] in available for k in pilot])
    columns = np.flatnonzero(shared)
    pilot_symbols = [by_id[k] for k in pilot[shared]]
    mask = np.array([s in available and s not in set(by_id.values()) for s in symbols])
    mask &= np.all((features < 0) | shared[np.maximum(features,0)], axis=1)
    genes, symbols, features = genes[mask], symbols[mask], features[mask]
    features = np.where(features < 0, -1, np.searchsorted(columns, features))
    if len(columns) != 183 or len(genes) < 5000:
        raise ValueError('Unexpected common pilot or target coverage')
    query_panels = []
    for source, target in (LABS, LABS[::-1]):
        pilot_matrix = selected_rows(old/(source+'.csv'), cells, pilot_symbols)
        median = np.nanmedian(pilot_matrix[dev], axis=0)
        pilot_matrix = np.where(np.isfinite(pilot_matrix),pilot_matrix,median)
        truth = development_targets(old/(target+'.csv'), cells[dev], symbols)
        bank = fit_components(pilot_matrix[dev],truth,pilot_matrix[~dev],features,tissues[dev])
        path = study/(source+'_project.npz')
        np.savez_compressed(path, genes=genes, symbols=symbols, names=list(bank), predictions=np.stack(list(bank.values())).astype('f4'),
                            dev=dev, cells=cells, tissues=tissues, patients=patients)
        expanded = np.tile(reference_median,(len(cells),1))
        expanded[:,columns] = pilot_matrix
        query_panels.append(expanded)
    query_path = study/'forest_query.npz'
    np.savez_compressed(query_path, pilot=pilot, test_pilot=np.vstack(query_panels))
    info = dict(patients=len(patients), dev=int(dev.sum()), holdout=int((~dev).sum()), pilot=len(columns), targets=len(genes),
                project_hashes={lab:digest(study/(lab+'_project.npz')) for lab in LABS}, forest_query_sha256=digest(query_path))
    (study/'project_freeze.json').write_text(json.dumps(info,indent=2)+'\n')


def assemble(root):
    study = root/'analyses'/PHYSICAL
    old = root/'analyses/2026-11-30-fitness-transfer'
    lock = json.loads((study/'project_freeze.json').read_text())
    forest = json.loads((study/'authored.json').read_text())
    if forest['forecast_sha256'] != digest(study/'authored.npz') or forest['input_sha256'] != lock['forest_query_sha256'] or digest(study/'forest_query.npz') != lock['forest_query_sha256']:
        raise ValueError('Archived forest or its input changed')
    hashes = {}
    for i, (source,target) in enumerate((LABS,LABS[::-1])):
        project = study/(source+'_project.npz')
        if digest(project) != lock['project_hashes'][source]:
            raise ValueError('Project forecasts changed')
        with np.load(project) as a, np.load(study/'authored.npz') as forest:
            ids,genes,symbols,dev = (a[k] for k in ('cells','genes','symbols','dev'))
            bank = dict(zip(a['names'],a['predictions']))
            forest_scores = forest['predictions'][i*len(ids):(i+1)*len(ids),axis_map(forest['genes'],genes)]
            training = development_targets(old/(target+'.csv'),ids[dev],symbols)
            for name, forecasts in calibrations(forest_scores[~dev],output_fit(forest_scores[dev],training)).items():
                bank['goloco_'+name] = forecasts
            dest = study/(source+'_frozen.npz')
            np.savez_compressed(dest,genes=genes,symbols=symbols,cells=ids[~dev],patients=a['patients'][~dev],tissues=a['tissues'][~dev],
                                methods=list(bank),predictions=np.stack(list(bank.values())).astype('f4'))
            hashes[source] = digest(dest)
    (study/'forecast_seal.json').write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),hashes=hashes),indent=2)+'\n')


def score(root):
    study = root/'analyses'/PHYSICAL
    old = root/'analyses/2026-11-30-fitness-transfer'
    hashes = json.loads((study/'forecast_seal.json').read_text())['hashes']
    for lab in LABS:
        if digest(study/(lab+'_frozen.npz')) != hashes[lab]:
            raise ValueError('Frozen forecasts changed')
    reports = {}
    for source,target in (LABS,LABS[::-1]):
        with np.load(study/(source+'_frozen.npz')) as bank:
            y = selected_rows(old/(target+'.csv'),bank['cells'],bank['symbols'])
            tissue = bank['tissues']
            w = np.ones((1,len(y)))
            methods = {}
            losses = {}
            for name,p in zip(bank['methods'],bank['predictions']):
                losses[name] = np.nanmean(np.abs(y-p),axis=1)
                methods[name] = dict(mae=float(losses[name].mean()),by_donor=losses[name].tolist(),
                                     centered=float(weighted_correlation(y,p,np.zeros(len(y)),w)[0]),
                                     within_tissue=float(weighted_correlation(y,p,tissue,w)[0]))
            competitors = [name for name in methods if name!='project']
            draws = np.random.default_rng(81572).integers(0,len(y),(10000,len(y)))
            reports[source+'_to_'+target] = dict(genes=y.shape[1],patients=bank['patients'].tolist(),tissues=tissue.tolist(),
                measured=int(np.isfinite(y).sum()),methods=methods,
                vs_best=paired(losses['project'],np.stack([losses[n] for n in competitors]),draws),
                vs_published=paired(losses['project'],np.stack([losses[n] for n in competitors if n.startswith('goloco')]),draws))
    (study/'scores.json').write_text(json.dumps(reports,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare','assemble','score'])
    parser.add_argument('root',type=Path)
    args = parser.parse_args()
    folder = args.root/'analyses'/PHYSICAL
    output = {'prepare':'project_freeze.json','assemble':'forecast_seal.json','score':'scores.json'}[args.stage]
    if (folder/output).exists():
        raise FileExistsError('Stage already archived')
    with threadpool_limits(3):
        {'prepare':prepare,'assemble':assemble,'score':score}[args.stage](args.root)
