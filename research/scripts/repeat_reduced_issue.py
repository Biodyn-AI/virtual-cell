"""Issue family 218 or predict six proteins from one participant's reduced panel."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from scripts import repeat_reduced_model as model
from scripts import repeat_short_controls as controls
from scripts import repeat_short_issue as short
from scripts.repeat_additional_keys import INPUTS, SITES, TARGETS
from scripts.repeat_panel_holdout import digest
from scripts.repeat_reduced_packets import design as check_design, inventory, rosters, signed, stage
from scripts.repeat_reduced_score import NOMINEE, check_names
from scripts.repeat_sparse_issue import checked
from scripts.repeat_sparse_score import load_forecast, participants
from scripts.repeat_surface_evaluate import verify_stage
from scripts.repeat_surface_network import GRID


METHODS = [*short.METHODS, 'fixed16', 'marker16', 'sparsity16', NOMINEE]


def adapt(sample, field, fit):
    experts = {name:field[name] for name in model.EXPERTS}
    additions = model.predict(sample['x'], sample['y'], sample['query'], experts, fit)
    return controls.checked(additions, METHODS[-4:])


def predict(folder, path, target):
    """No public forecast files, historical cell archive or other participants are needed."""
    if target.exists():
        raise FileExistsError(target)
    sample = short.read(path)
    neural, learned = short.personalized(short.load_state(folder), sample)
    models, _ = controls.networks.load(folder, benchmarks=False)
    compact = controls.networks.predict(models, sample, references=16)
    local = controls.baselines.local_models(sample['x'], sample['y'], sample['query'])
    field = {k:v.astype(np.float32) for k,v in local if k in ('ridge_cdf_100', 'forest_shared_2')}
    fit = json.loads((folder/'reduced.json').read_bytes())
    cdf = adapt(sample, {**field, **compact, **neural, **learned}, fit)[NOMINEE]
    with target.open('xb') as stream:
        np.savez_compressed(stream, ids=sample['ids'], cdf=cdf, grid=GRID,
                            source=digest(path), inputs=INPUTS, markers=TARGETS)


def issue(root, site):
    if site not in SITES or any((root/name).exists() for name in ('issued.json', 'authorized.json', 'outcomes')):
        raise ValueError('Unknown site or sealed forecast banks')
    check_design(root)
    check_names(METHODS)
    donors = json.loads((root/(site+'.json')).read_bytes())['donors']
    files, _ = participants(root, site, donors)
    if sorted((root/'calibration').glob(site+'-*.npz')) != files:
        raise ValueError('Inconsistent initial inventory')
    for folder in ('final', 'standalone'):
        (root/folder).mkdir(exist_ok=True)
    weights = root/'weights'
    state = short.load_state(weights)
    fit = json.loads((weights/'reduced.json').read_bytes())
    compact, _ = controls.networks.load(weights)
    history = controls.baselines.historical_profiles(root/'development.npz')
    trees = controls.forest.fit(root/'training')
    bank = dict(methods=METHODS, nominee=NOMINEE, entries={}, cli={})
    for path in files:
        sample = short.read(path)
        key, ids = path.stem, sample['ids']
        source = digest(path)
        if source != donors[key]['calibration_sha256']:
            raise ValueError('Changed calibration packet')
        public = {engine:checked(root/'public'/engine/path.name, source, ids, [engine])[engine]
                  for engine in controls.PUBLIC}
        cyto = checked(root/'cytovi'/path.name, source, ids, ['cytovi'])['cytovi']
        neural, learned = short.personalized(state, sample)
        field = controls.assemble(controls.traditional(history, sample), public, cyto,
                                  controls.historical(trees, sample), controls.compact(compact, sample), neural)
        field.update(learned)
        field.update(adapt(sample, field, fit))
        if list(field) != METHODS:
            raise ValueError('Inconsistent competitor order')
        predictions = np.stack(list(field.values()))
        bank['entries'][key] = sha256(predictions.tobytes()).hexdigest()
        target = root/'final'/path.name
        if not target.exists():
            with target.with_suffix('.partial').open('wb') as stream:
                np.savez_compressed(stream, source=source, names=METHODS, ids=ids, cdf=predictions)
            target.with_suffix('.partial').replace(target)
        del field, predictions, public, neural, learned
        _, stored = load_forecast(root, path, bank, protocol=215)
        single = root/'standalone'/path.name
        if not single.exists():
            subprocess.run([sys.executable, '-B', '-m', 'scripts.repeat_reduced_issue', 'predict',
                            weights, path, single], check=True)
        if not single.is_file():
            raise ValueError('Missing standalone prediction')
        bank['cli'][key] = short.isolated(weights, path, single, ids, stored[-1])
        del stored
        print(site, len(bank['entries']), len(METHODS), flush=True)
    target = root/(site+'_bank.json')
    if not target.exists():
        target.write_text(json.dumps(bank, indent=2)+'\n')
    if json.loads(target.read_bytes()) != bank:
        raise ValueError('Inconsistent bank record')


def verify_banks(root):
    """Check all sealed 80-method banks against the inputs and separate CLI forecasts."""
    if not __debug__ or verify_stage(root, 'issued')['stage'] != 'issued':
        raise ValueError('Missing issuance receipt')
    sealed = stage(root, 'issued')
    records = rosters(root, stage(root, 'inputs'), sealed)
    tokens = {key for record in records.values() for key in record['donors']}
    for folder in ('calibration', 'final', 'standalone'):
        inventory(root, folder, tokens)
    hashes = {}
    for site in SITES:
        path = signed(root, site+'_bank.json', sealed)
        hashes[site] = sealed[path.name]
        bank = json.loads(path.read_bytes())
        check_names(bank['methods'])
        if (bank['nominee'] != NOMINEE or bank['entries'].keys() != records[site]['donors'].keys()
                or bank['cli'].keys() != bank['entries'].keys()):
            raise ValueError('Inconsistent sealed bank definition')
        for key in bank['entries']:
            source = root/'calibration'/(key+'.npz')
            signed(root, 'final/'+source.name, sealed)
            single = signed(root, 'standalone/'+source.name, sealed)
            ids, cdf = load_forecast(root, source, bank, protocol=215)
            if bank['cli'][key] != short.isolated(root/'weights', source, single, ids, cdf[-1]):
                raise ValueError('Incorrect standalone digest')
            del cdf
    return hashes


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    tasks = cli.add_subparsers(dest='task', required=True)
    single = tasks.add_parser('predict')
    single.add_argument('weights', type=Path)
    single.add_argument('packet', type=Path)
    single.add_argument('destination', type=Path)
    all_methods = tasks.add_parser('issue')
    all_methods.add_argument('root', type=Path)
    all_methods.add_argument('site', choices=SITES)
    args = cli.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(215)
    np.random.seed(215)
    if args.task == 'predict':
        predict(args.weights, args.packet, args.destination)
    else:
        issue(args.root, args.site)
