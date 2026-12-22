"""Issue a matched-assay forecast twice, each time from the permitted packet."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from scripts import repeat_external_controls as controls
from scripts import repeat_external_local as local
from scripts import repeat_external_match as match
from scripts import repeat_external_previous as previous
from scripts import repeat_external_students as students
from scripts import repeat_panel_kernel as kernel
from scripts import repeat_panel_validation as validation
from scripts import repeat_short_issue as short
from scripts import repeat_sparse_issue as sparse
from scripts.repeat_external_packets import BUDGETS, record
from scripts.repeat_external_panel import SITES
from scripts.repeat_panel_holdout import digest
from scripts.repeat_short_controls import PUBLIC, checked
from scripts.repeat_short_packets import signed, stage
from scripts.repeat_sparse_keys import INPUTS, TARGETS
from scripts.repeat_sparse_score import GRID, load_forecast, participants


METHODS = {
    'full': [*controls.METHODS['full'], *previous.METHODS['full'], *local.METHODS,
             *kernel.ARMS[1:], 'balanced', 'matched'],
    'short': [*controls.METHODS['short'], *previous.METHODS['short'], *students.METHODS,
              'balanced', 'matched'],
}


def load(root, budget):
    folder = root / budget / 'weights'

    def read(name):
        return json.loads((folder / (name + '.json')).read_bytes())

    base = controls.load(folder, root / 'training', root / 'development.npz', budget)
    state = dict(base=base, previous=read('previous'), match=match.load(read('match'), budget))
    if budget == 'full':
        state.update(local=local.load(base, folder, read('local')), kernel=read('kernel'))
    else:
        state.update(students=students.load(folder, read('students')))
    return state


def predict(state, sample, public, cytovi, folds=None):
    """Use one reference budget. The same-model control uses uniform historical study mass."""
    budget = state['base']['budget']
    if (budget == 'full') != (folds is not None):
        raise ValueError('Incorrect paired-cell validation inputs')
    field = controls.predict(state['base'], sample, public, cytovi, budget)
    extra = previous.predict(state['base'], sample, field, state['previous'])
    if budget == 'full':
        extra.update(local.predict(state['local'], sample, field, folds))
        models = [m.base for m in state['local']['models'].values()]
        held = validation.student_folds(models, sample['x'], sample['y'])
        sources = {k: extra[k] if k in extra else field[k] for k in kernel.SOURCES}
        base, terms = kernel.design(sample['x'], sample['y'], sample['query'], sources, np.stack((held, folds)))
        if list(terms) != state['kernel']['terms']:
            raise ValueError('Different calibration terms')
        for k in kernel.ARMS[1:]:
            spec = state['kernel']['deploy'][k]
            extra[k] = kernel.apply(base, terms, {name: spec[name] for name in terms if name in spec})
    else:
        extra.update(students.predict(state['students'], sample, field))
    field.update(extra)
    forecasts, diagnostics = match.predict(state['match'], sample['x'], sample['query'], field)
    field.update(forecasts)
    return checked(field, METHODS[budget]), diagnostics


def validate_standalone(folder, path, ids):
    with np.load(folder / 'standalone' / path.name) as packet:
        if (set(packet.files) != {'cdf', 'source', 'ids', 'inputs', 'markers', 'grid'}
                or packet['source'].item() != digest(path) or not np.array_equal(packet['ids'], ids)
                or packet['inputs'].tolist() != list(INPUTS) or packet['markers'].tolist() != list(TARGETS)
                or not np.array_equal(packet['grid'], GRID) or packet['cdf'].dtype != np.float32):
            raise ValueError('Mismatched standalone packet')
        return checked({'matched': packet['cdf']}, ['matched'])['matched']


def standalone(folder, path, ids, cdf):
    single = folder / 'standalone' / path.name
    single.parent.mkdir(exist_ok=True)
    if not single.exists():
        with single.open('xb') as stream:
            np.savez_compressed(stream, ids=ids, cdf=cdf, grid=GRID, source=digest(path),
                                inputs=INPUTS, markers=TARGETS)
    if not np.array_equal(validate_standalone(folder, path, ids), cdf):
        raise ValueError('Standalone distribution changed')


def save_bank(folder, path, ids, cdf, bank, budget):
    single = validate_standalone(folder, path, ids)
    if single.tobytes() != cdf[-1].tobytes():
        raise ValueError('Standalone forecast mismatch')
    bank['cli'][path.stem] = sha256(single.tobytes()).hexdigest()
    bank['entries'][path.stem] = sha256(cdf.tobytes()).hexdigest()
    dest = folder / 'final' / path.name
    dest.parent.mkdir(exist_ok=True)
    if not dest.exists():
        with dest.with_suffix('.partial').open('wb') as stream:
            np.savez_compressed(stream, names=bank['methods'], ids=ids, cdf=cdf, source=digest(path))
        dest.with_suffix('.partial').replace(dest)
    load_forecast(folder, path, bank, protocol=214 if budget == 'full' else 215)


def issue(root, budget, site, *, advance):
    if (any((root / k).exists() for k in ('issued.json', 'authorized.json', 'full/outcomes', 'short/outcomes'))
            or (root / 'advance.json').exists() == advance):
        raise ValueError('Incorrect issuance stage')
    folder = root / budget
    inputs, derived = stage(root, 'inputs'), stage(root, 'derived')
    filename = f'{budget}/{site}.json'
    roster = json.loads(signed(root, filename, inputs).read_bytes())['donors']
    files, _ = participants(folder, site, roster)
    bank = dict(methods=METHODS[budget], nominee='matched', entries={}, cli={})
    state = load(root, budget)
    for path in files:
        source = roster[path.stem]['calibration_sha256']
        if signed(root, f'{budget}/calibration/{path.name}', inputs) != path or source != digest(path):
            raise ValueError('Mismatched calibration packet')
        sample = (sparse if budget == 'full' else short).read(path)
        ids = sample['ids']

        def auxiliary(name, method):
            point = signed(root, f'{budget}/{name}/{path.name}', derived)
            return sparse.checked(point, source, ids, [method])[method]

        public = {k: auxiliary('public/' + k, k) for k in PUBLIC}
        folds = None
        if budget == 'full':
            folds = local.read_local(sample, signed(root, 'full/paired/' + path.name, inputs),
                                    signed(root, 'full/local/' + path.name, derived))
        field, diagnostic = predict(state, sample, public, auxiliary('cytovi', 'cytovi'), folds)
        if advance:
            standalone(folder, path, ids, field['matched'])
        else:
            save_bank(folder, path, ids, np.stack(list(field.values())), bank, budget)
        (folder / 'diagnostics').mkdir(exist_ok=True)
        record(folder / 'diagnostics' / (path.stem + '.json'), diagnostic)
        print(path.stem, len(field), flush=True)
        del field
    if not advance:
        record(folder / (site + '_bank.json'), bank)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('budget', choices=BUDGETS)
    cli.add_argument('site', choices=SITES)
    cli.add_argument('--advance', action='store_true')
    args = cli.parse_args()
    torch.set_num_threads(1)
    issue(args.root, args.budget, args.site, advance=args.advance)
