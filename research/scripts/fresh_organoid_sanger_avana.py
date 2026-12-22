"""Use only a Sanger experiment to predict a separately produced Broad Avana screen of the same line."""
import argparse
import csv
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fresh_organoid_sanger_score import digest, score, seal
from fresh_organoid_sanger_ky import STUDY as SANGER
from organoid_adherent_transfer import MATRIX_URL, download
from organoid_trplet_score import axis_map

STUDY = '2026-12-05-fresh-sanger-avana'
META = '2026-12-05-broad-organoid-cohort-metadata'
RELEASE = '2026-12-05-broad-nextgen-index'
PANELS = ('primary', 'native')
UNIT = 'Broad 26Q3 Avana individual-screen Chronos gene effect'


def load(path):
    return json.loads(path.read_text())


def write(path, document):
    path.write_text(json.dumps(document, indent=2, allow_nan=False) + '\n')


def exact_avana(rows, passports, sanger_ids, engineered, screens, conditions, released):
    accepted = []
    for row in rows:
        broad = passports[row['sid']]['BROAD_ID']
        if not broad or engineered.get(broad) or sanger_ids.get(broad) != row['sid']:
            continue
        matches = []
        for screen, model in screens['ModelID'].items():
            if model != broad or screen not in released or screens['Library'][screen] != 'Avana':
                continue
            if (screens['CanInclude'][screen], screens['QCStatus'][screen], screens['ScreenType'][screen]) != ('True', 'PASS', '2DS'):
                continue
            condition = screens['ModelConditionID'][screen]
            if not conditions['PrescreenTreatmentDrug'].get(condition) and not conditions['AnchorDrug'].get(condition):
                matches.append(screen)
        if matches:
            accepted.append({**{k: row[k] for k in ('sid', 'sp', 'cell', 'tissue')}, 'broad': broad, 'screen': min(matches)})
    return accepted


def register(root):
    study = root/'analyses'/STUDY
    study.mkdir(exist_ok=True, parents=True)
    if (study/'roster_seal.json').exists():
        raise ValueError('Cross-laboratory roster already registered')
    sanger = root/'analyses'/SANGER
    metadata = root/'source-archives'/META
    release = root/'source-archives'/RELEASE
    roster = load(sanger/'roster_seal.json')
    with (root/'analyses/2026-11-30-fitness-transfer/models.csv').open() as stream:
        passports = {p['model_id']: p for p in csv.DictReader(stream)}
    screens = load(metadata/'screen_metadata.json')
    conditions = load(metadata/'modelcondition_metadata.json')
    aliases = load(metadata/'model_alias_metadata.json')['SangerModelID']
    engineered = load(metadata/'depmap_model_metadata.json')['EngineeredModel']
    released = {s['id'] for s in load(release/'screen-samples.json')}
    groups = {k: exact_avana(roster[k], passports, aliases, engineered, screens, conditions, released) for k in ('development','primary')}
    if {r['sp'] for r in groups['primary']} & {r['sp'] for r in groups['development']}:
        raise ValueError('Shared patient across training and receiving sets')
    if len(groups['development']) != 146 or len(groups['primary']) != 14:
        raise ValueError('Direct physical model crosswalk differs from the metadata audit')
    features = {str(f['id']) for f in load(release/'screen-features.json')}
    with np.load(sanger/'native_bank.npz') as native:
        gene_ids = {g: str(e) for g, e in zip(native['genes'],native['entrez']) if str(e) in features}
    if len(set(gene_ids.values())) != len(gene_ids):
        raise ValueError('Ambiguous gene identifiers')
    write(study/'roster_seal.json', {**groups, 'genes': gene_ids, 'broad_held_numeric_measurements_opened': 0,
                                     'utc': datetime.now(timezone.utc).isoformat(), 'original_sanger_roster_sha256': digest(sanger/'roster_seal.json')})


def historic(root):
    study = root/'analyses'/STUDY
    sanger = root/'analyses'/SANGER
    source = root/'source-archives'/STUDY
    roster = load(study/'roster_seal.json')
    if (study/'inputs.npz').exists() or (study/'forecast_seal.json').exists():
        raise ValueError('The historical cross-laboratory inputs are already frozen')
    history = roster['development']; held = roster['primary']
    train_ids = [r['screen'] for r in history]; held_ids = [r['screen'] for r in held]
    if set(train_ids) & set(held_ids):
        raise ValueError('An Avana training request would include a held donor')
    genes = np.array(list(roster['genes'])); ids = np.array(list(roster['genes'].values()))
    y = download(source/'historical-Avana', train_ids, [{'id': i} for i in ids], MATRIX_URL)
    keep = np.isfinite(y).mean(axis=0) >= .95
    genes, ids, y = genes[keep], ids[keep], y[:,keep]
    with np.load(sanger/'inputs.npz') as source_inputs:
        np.testing.assert_array_equal(source_inputs['development'], [r['cell'] for r in history])
        selected = axis_map(source_inputs['ids'], [r['cell'] for r in held])
        np.savez_compressed(study/'inputs.npz', genes=genes, pilot=source_inputs['pilot'], train_x=source_inputs['train_x'],
                            query=source_inputs['query'][selected], train_y=y, development=source_inputs['development'],
                            development_tissue=source_inputs['development_tissue'], patients=[r['sp'] for r in held],
                            tissues=[r['tissue'] for r in held], ids=held_ids)
    with np.load(sanger/'forest_axis.npz') as axis:
        i = axis_map(axis['genes'], genes)
        np.savez_compressed(study/'forest_axis.npz', genes=genes, entrez=ids, features=axis['features'][i],
                            fold=axis['fold'], pilot=axis['pilot'], safe_targets=genes)
    with np.load(sanger/'native_bank.npz') as native:
        i = axis_map(native['genes'], genes); n = len(history)
        k = np.r_[np.arange(2*n), 2*n+selected]
        eligible = set(genes)
        primary = np.array([g for g in native['primary'] if g in eligible])
        np.savez_compressed(study/'native_bank.npz', genes=genes, entrez=ids, trees=native['trees'][i], primary=primary, pred=native['pred'][np.ix_(k,i)])
    write(study/'inputs.json', {'utc': datetime.now(timezone.utc).isoformat(), 'training':len(history), 'held':len(held),
                                'matched_targets':len(genes), 'primary_targets':len(primary), 'source_request_sha256':digest(source/'historical-Avana/requests.json'),
                                'inputs_sha256': digest(study/'inputs.npz'), 'receiving_Broad_inputs':0})


def recover(root):
    study = root/'analyses'/STUDY; source = root/'source-archives'/STUDY
    receipt=load(study/'forecast_seal.json'); roster=load(study/'roster_seal.json')
    for name,want in receipt['files'].items():
        if digest(study/name)!=want:
            raise ValueError('A cross-laboratory forecast or input changed')
    with np.load(study/'forecast_native.npz') as bank:
        genes=bank['genes']; ids=bank['ids']
    np.testing.assert_array_equal(ids,[r['screen'] for r in roster['primary']])
    features=[{'id':roster['genes'][g]} for g in genes]
    y=download(source/'held-Avana',ids.tolist(),features,MATRIX_URL)
    np.savez_compressed(study/'held.npz',genes=genes,ids=ids,fitness=y)


def response_matrix(folder, identifiers):
    """Rebuild the original API dictionaries by labeled row and column, independent of the downloader's matrix alignment."""
    manifest = load(folder/'requests.json')
    names = {i:g for g,i in identifiers.items()}
    blocks = []
    for block in manifest['blocks']:
        path = folder/block['name']
        if digest(path) != block['sha256']:
            raise ValueError('Original API response changed')
        frame = pd.DataFrame.from_dict(json.loads(gzip.decompress(path.read_bytes())), orient='index')
        if set(frame.columns) != set(manifest['samples']):
            raise ValueError('Original API response has unexpected samples')
        blocks.append(frame)
    matrix = pd.concat(blocks)
    if not matrix.index.is_unique or not set(matrix.index) <= set(names):
        raise ValueError('Duplicate or unregistered original response genes')
    return matrix.rename(index=names)


def replay(root):
    from fresh_organoid_sanger_replay import audit_matrix
    study = root/'analyses'/STUDY
    source = root/'source-archives'/STUDY
    receipt = load(study/'forecast_seal.json')
    roster = load(study/'roster_seal.json')
    observed = response_matrix(source/'held-Avana',roster['genes'])
    historical = response_matrix(source/'historical-Avana',roster['genes'])
    with np.load(study/'inputs.npz') as inputs:
        expected = historical.loc[inputs['genes'], [r['screen'] for r in roster['development']]].to_numpy().T
        np.testing.assert_array_equal(expected,inputs['train_y'])
    output = {'utc':datetime.now(timezone.utc).isoformat(),'verified_historical_entries':expected.size,
              'historical_request_sha256':digest(source/'historical-Avana/requests.json'),
              'receiving_request_sha256':digest(source/'held-Avana/requests.json'),'panels':{}}
    write(study/'independent_replay.json',audit_matrix(study,observed,receipt,output))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=['register','historic','seal','recover','replay',*PANELS]);parser.add_argument('root',type=Path);args=parser.parse_args()
    if args.stage in ('register','historic','recover','replay'):
        {'register':register,'historic':historic,'recover':recover,'replay':replay}[args.stage](args.root)
    elif args.stage=='seal':seal(args.root/'analyses'/STUDY,PANELS)
    else:score(args.root/'analyses'/STUDY,args.stage,UNIT)
