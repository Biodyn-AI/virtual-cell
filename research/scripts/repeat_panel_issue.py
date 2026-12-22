"""Create and verify the full two-site numerical contest before opening any test count."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from scripts import panel_consensus_predictor as cli
from scripts.repeat_panel_consensus import combine, models, predict, previous, MODES, NOMINEE
from scripts.repeat_panel_scores import load_forecast, SITES
from scripts.repeat_panel_weight_check import predict_adaptive_blends
from scripts.repeat_surface_confirmation import roster, verified_arrays
from scripts.repeat_surface_confirmation_sensitivity import extra_forecasts, WEIGHTS
from scripts.repeat_surface_depth_issue import issue as issue_depth
from scripts.repeat_surface_depth_scores import ADDITIONS, bank as depth_forecasts
from scripts.repeat_surface_specialist import specialist_forecast


def extend(field, query, weights, adaptive, fraction):
    new = dict(field)
    new['fixed_30'] = previous(field).astype('float32')
    new['pooled_mix'] = ((1-fraction)*field['depth_corrected'].astype(float)
                         + fraction*field['adapted'].astype(float)).astype('float32')
    new.update(adaptive)
    new['new_mean'] = np.mean([field[k] for k in MODES], axis=0, dtype=float).astype('float32')
    new[NOMINEE] = combine(new, query, weights)
    return new


def assemble(root, path, original, coefficients, learned, adaptive, historical):
    ids, names, prior = verified_arrays(root, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if (names != original['methods'] or hashlib.sha256(prior.tobytes()).hexdigest()
            != original['entries'][path.stem]):
        raise ValueError('Historical competitors changed')
    field = dict(zip(names, prior, strict=True))
    with np.load(path) as sample:
        query = sample['query']
        more = extra_forecasts(names, prior, query, historical)
        fresh = predict(learned, sample)
    field.update(zip(historical, more, strict=True))
    depth = depth_forecasts(root/'depth_predictions'/path.name, ids, digest)
    field.update(zip(ADDITIONS, depth, strict=True))
    field['cytovi'] = specialist_forecast(root, path)
    if len(field) != 97 or set(field).intersection(fresh):
        raise ValueError('Changed UK roster')
    field.update(fresh)
    mixed = predict_adaptive_blends(field['depth_corrected'], field['adapted'],
                                    field['plus_dpt_0.0001'], adaptive['adaptive_spec'])
    full = extend(field, query, coefficients, mixed, adaptive['depth_shared'])
    if len(full) != 106 or list(full)[-1] != NOMINEE:
        raise ValueError('Incomplete 210 contest')
    return dict(ids=ids, source=digest, names=list(full), cdf=np.stack(list(full.values())))


def save_site(root, site, nets, weights, adaptive, historical):
    paths, _ = roster(root, site)
    base = root/(site+'_initial.json')
    target = root/(site+'_bank.json')
    if not base.exists():
        original = json.loads(target.read_bytes())
        if len(original['methods']) != 65 or len(original['entries']) != SITES[site]:
            raise ValueError('Expected the complete historical bank')
        target.rename(base)
    original = json.loads(base.read_bytes())
    issue_depth(root, root/'depth', json.loads(Path('results/repeat_surface_depth_coefficients.json').read_bytes()), site)
    record = dict(nominee=NOMINEE, entries={}, cli={})
    for path in paths:
        packet = assemble(root, path, original, weights, nets, adaptive, historical)
        if packet['names'] != record.setdefault('methods', packet['names']):
            raise ValueError('Unequal comparator ordering')
        record['entries'][path.stem] = hashlib.sha256(packet['cdf'].tobytes()).hexdigest()
        dest = root/'final'/path.name
        if not dest.exists():
            np.savez_compressed(dest, **packet)
        del packet
        _, stored = load_forecast(root, path, record)
        deployed = cli.predict(root/'weights', path, root/'depth', root/'training',
                               cached_kumo=root/'public/kumo'/path.name)
        np.testing.assert_array_equal(deployed['cdf'], stored[-1])
        record['cli'][path.stem] = hashlib.sha256(deployed['cdf'].tobytes()).hexdigest()
        del stored
        print('matched', path.stem, flush=True)
    if target.exists():
        assert json.loads(target.read_bytes()) == record
    else:
        target.write_text(json.dumps(record, indent=2)+'\n')
    return record


def issue(root):
    if (root/'outcomes').exists() or (root/'authorized.json').exists():
        raise ValueError('Already released')
    spec = json.loads(cli.SPEC.read_bytes())
    learned = models(root/'training', 'none', spec['hashes'])
    adaptive = json.loads(Path('results/repeat_panel_weight_check.json').read_bytes())
    historical = json.loads(WEIGHTS.read_bytes())
    (root/'final').mkdir(exist_ok=True)
    banks = [save_site(root, site, learned, spec['weights'], adaptive, historical) for site in SITES]
    assert banks[0]['methods'] == banks[1]['methods']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    torch.set_num_threads(2)
    issue(parser.parse_args().root)
