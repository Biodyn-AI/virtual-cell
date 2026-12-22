"""Issue family 215 or predict one participant from 16 paired cells and 768 queries."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from scripts import repeat_limited_evaluate as earlier
from scripts import repeat_reliability as reliability
from scripts import repeat_short_controls as controls
from scripts.repeat_sparse_issue import checked
from scripts.repeat_sparse_keys import INPUTS, SITES, TARGETS
from scripts.repeat_sparse_score import check_names, load_forecast, participants
from scripts.repeat_surface_evaluate import verify_stage
from scripts.repeat_surface_network import GRID


PROTOCOL = 215
LEARNED = ('starting_short', 'stack', 'shape', 'reliability')
METHODS = [*controls.TRADITIONAL, *controls.PUBLIC, 'cytovi', *controls.HISTORICAL,
           *controls.COMPACT, *controls.LIMITED[1:], *LEARNED]


def read(path):
    with np.load(path, allow_pickle=False) as archive:
        if sorted(archive.files) != ['ids', 'query', 'reference_ids', 'x', 'y']:
            raise ValueError('Expected only the five calibration packet fields')
        sample = dict(archive)
    controls.validate(sample)
    if not sample['x'].any(1).all() or not sample['query'].any(1).all():
        raise ValueError('Ineligible reference or query')
    return sample


def load_state(folder):
    spec = json.loads((folder/'fit.json').read_bytes())
    (original, extra), limited, hashes = earlier.load(folder, folder, spec=spec)
    if hashes != spec['hashes'] or set(spec['deploy']) != set(reliability.SIZES):
        raise ValueError('Changed historical checkpoints or reliability specification')
    return {**original[1], **extra}, limited, spec


def personalized(state, sample):
    students, limited, spec = state
    ref, query = controls.networks.arrays(sample, references=16)
    field = earlier.predict(students, limited, ref, query)
    base, terms = reliability.design(field, ref[0].numpy(), query[0].numpy())
    if list(terms) != spec['names']:
        raise ValueError('Incorrect calibration feature order')
    learned = reliability.predict(base, terms, spec['deploy'])
    return field, controls.checked(learned, LEARNED)


def predict(folder, path, target):
    """The deployable path has no dependency on comparison forecasts or training labels."""
    if target.exists():
        raise FileExistsError(target)
    sample = read(path)
    _, learned = personalized(load_state(folder), sample)
    with target.open('xb') as stream:
        np.savez_compressed(stream, ids=sample['ids'], cdf=learned['reliability'], grid=GRID,
                            source=sha256(path.read_bytes()).hexdigest(), inputs=INPUTS, markers=TARGETS)


def isolated(folder, path, target, ids, forecast):
    if not target.exists():
        subprocess.run([sys.executable, '-B', '-m', 'scripts.repeat_short_issue', 'predict',
                        folder, path, target], check=True)
    with np.load(target, allow_pickle=False) as packet:
        if sorted(packet.files) != ['cdf', 'grid', 'ids', 'inputs', 'markers', 'source']:
            raise ValueError('Unexpected standalone packet')
        cdf = packet['cdf']
        if (packet['markers'].tolist() != list(TARGETS) or packet['inputs'].tolist() != list(INPUTS)
                or not np.array_equal(packet['ids'], ids) or not np.array_equal(packet['grid'], GRID)
                or packet['source'].item() != sha256(path.read_bytes()).hexdigest()
                or cdf.dtype != np.float32 or not np.array_equal(cdf, forecast)):
            raise ValueError('Standalone prediction did not match the issued forecast')
        return sha256(cdf.tobytes()).hexdigest()


def check_design(root):
    # The standalone command runs outside the two-study release workflow.
    from scripts.repeat_short_packets import check_design as verify_design
    verify_design(root)


def issue(root, site):
    if site not in SITES or any((root/name).exists() for name in ('issued.json','authorized.json','outcomes')):
        raise ValueError('Unknown site or sealed forecast banks')
    check_design(root)
    check_names(METHODS, protocol=PROTOCOL)
    donors = json.loads((root/(site+'.json')).read_bytes())['donors']
    files, _ = participants(root, site, donors)
    if sorted((root/'calibration').glob(site+'-*.npz')) != files:
        raise ValueError('Inconsistent initial inventory')
    for folder in ('final', 'standalone'):
        (root/folder).mkdir(exist_ok=True)
    weights = root/'weights'
    state = load_state(weights)
    compact, _ = controls.networks.load(weights)
    history = controls.baselines.historical_profiles(root/'development.npz')
    trees = controls.forest.fit(root/'training')
    bank = dict(methods=METHODS, nominee='reliability', entries={}, cli={})
    for path in files:
        sample = read(path)
        key, ids = path.stem, sample['ids']
        digest = sha256(path.read_bytes()).hexdigest()
        if digest != donors[key]['calibration_sha256']:
            raise ValueError('Changed calibration packet')
        public = {engine:checked(root/'public'/engine/path.name, digest, ids, [engine])[engine]
                  for engine in controls.PUBLIC}
        cyto = checked(root/'cytovi'/path.name, digest, ids, ['cytovi'])['cytovi']
        neural, learned = personalized(state, sample)
        field = controls.assemble(controls.traditional(history, sample), public, cyto,
                                  controls.historical(trees, sample), controls.compact(compact, sample), neural)
        field.update(learned)
        if list(field) != METHODS:
            raise ValueError('Inconsistent competitor order')
        predictions = np.stack(list(field.values()))
        bank['entries'][key] = sha256(predictions.tobytes()).hexdigest()
        target = root/'final'/path.name
        if not target.exists():
            with target.with_suffix('.partial').open('wb') as stream:
                np.savez_compressed(stream, source=digest, names=METHODS, ids=ids, cdf=predictions)
            target.with_suffix('.partial').replace(target)
        del field, predictions, public, neural, learned
        _, stored = load_forecast(root, path, bank, protocol=PROTOCOL)
        bank['cli'][key] = isolated(weights, path, root/'standalone'/path.name, ids, stored[-1])
        del stored
        print(site, len(bank['entries']), len(METHODS), flush=True)
    target = root/(site+'_bank.json')
    if not target.exists():
        target.write_text(json.dumps(bank, indent=2)+'\n')
    if json.loads(target.read_bytes()) != bank:
        raise ValueError('Inconsistent bank record')


def verify_banks(root):
    """Recheck the sealed calibration, forecast and standalone files before authorization."""
    if not __debug__ or verify_stage(root, 'issued')['stage'] != 'issued':
        raise ValueError('Missing issuance receipt')
    sealed = {row.split('  ', 1)[1] for row in (root/'issued.sha256').read_text().splitlines()}
    hashes = {}
    for site in SITES:
        path = root/(site+'_bank.json')
        hashes[site] = sha256(path.read_bytes()).hexdigest()
        bank = json.loads(path.read_bytes())
        check_names(bank['methods'], protocol=PROTOCOL)
        if (bank['methods'] != METHODS or bank['nominee'] != 'reliability'
                or bank['cli'].keys() != bank['entries'].keys()):
            raise ValueError('Inconsistent sealed bank definition')
        files, _ = participants(root, site, bank['entries'])
        roster = root/(site+'.json')
        required = {path.name, roster.name}
        for folder in ('calibration', 'final', 'standalone'):
            if sorted(p.name for p in (root/folder).glob(site+'-*.npz')) != [p.name for p in files]:
                raise ValueError('Incomplete prediction inventory')
            required.update(folder+'/'+p.name for p in files)
        if not required <= sealed:
            raise ValueError('Unsigned inventory')
        donors = json.loads(roster.read_bytes())['donors']
        for source in files:
            if donors[source.stem]['calibration_sha256'] != sha256(source.read_bytes()).hexdigest():
                raise ValueError('Changed calibration packet')
            ids, cdf = load_forecast(root, source, bank, protocol=PROTOCOL)
            single = root/'standalone'/source.name
            if not single.is_file() or bank['cli'][source.stem] != isolated(root/'weights', source, single, ids, cdf[-1]):
                raise ValueError('Incorrect standalone digest')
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
    torch.manual_seed(PROTOCOL)
    np.random.seed(PROTOCOL)
    if args.task == 'predict':
        predict(args.weights, args.packet, args.destination)
    else:
        issue(args.root, args.site)
