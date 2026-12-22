"""Issue original, eight-estimator protein-retention forecasts and validate both measurement widths."""
import fcntl
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from repeat_kumo_regression import CHECKPOINTS
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz
from repeat_turnover_transfer37_remaining import bank_path, read
from repeat_turnover_transfer37_tabdpt_original import compare

FUNCTIONALS = ('median', 'quantile_average')


def native_summary(grid):
    if grid.ndim != 2 or grid.shape[1] != 999 or not np.isfinite(grid).all():
        raise ValueError('Expected every published quantile on a finite row')
    return np.column_stack((grid[:, 499], grid.mean(axis=1)))


def combine(paths, ids):
    values, rows = [], []
    for path in paths:
        with np.load(path) as piece:
            computed = native_summary(piece['quantiles'])
            np.testing.assert_array_equal(computed, piece['values'])
            rows.append(piece['ids'])
            values.append(computed)
    np.testing.assert_array_equal(np.concatenate(rows), ids)
    return np.concatenate(values)


def historical_reference(path, budget, train_ids, ids):
    with np.load(path) as hist:
        np.testing.assert_array_equal(hist['ids'][:len(ids)], ids)
        np.testing.assert_array_equal(hist['train_ids' if budget == 'lower' else 'anchors'], train_ids)
        prefix = 'full/direct/' if budget == 'lower' else 'direct/'
        columns = [hist['names'].tolist().index(prefix + name) for name in FUNCTIONALS]
        return hist['values'][:len(ids), columns]


def packet_path(stage, stem):
    path = stage / (stem + '_packet.npz')
    spec = read(stage.parent / 'f37_all_original_contracts/source_contracts.json')
    if digest(path) != spec['packets'][stem]['sha256']:
        raise ValueError('Source matrix differs from the original masked request')
    return path


def adapter_chain(stage, size):
    post = stage.parent
    paths = [post / 'f37_nagoya_large/kumo_direct_no_cache.py']
    paths.extend(post.parent / ('kumo_' + name + '_metal.py') for name in ('neural', 'windowed', 'lowmemory'))
    cert = post / ('f37_nagoya_' + size) / 'direct_parity' / (size + '.json')
    note = read(cert)
    keys = ('backend', 'base_adapter', 'windowed_adapter', 'lowmemory_adapter')
    if (any(digest(p) != note[k] for k, p in zip(keys, paths, strict=True))
            or digest(cert.with_suffix('.npz')) != note['bank'] or note['checkpoint'] != CHECKPOINTS[size]
            or not note['proof']['passed']):
        raise ValueError('Genuine Cambridge checkpoint or execution path changed')
    return cert


def issue_chunk(stage, stem, size, offset, role):
    import torch
    import repeat_kumo_regression as original
    from kumo_direct_no_cache import predict

    packet = packet_path(stage, stem)
    budget = 'peptide' if '_peptide_' in stem else 'lower'
    engine = 'kumo_' + size
    adapter = adapter_chain(stage, size)
    if role == 'forecast':
        proof = stage / (engine + '_' + budget + '_accepted.json')
        if not read(proof)['support']['passed']:
            raise ValueError('The real Cambridge parity comparison failed')
    elif role not in ('cpu_reference', 'peptide_check') or stem != 'cambridge_peptide_full_direct' or offset != 0:
        raise ValueError('Unsupported reference scope')
    else:
        proof = adapter
    raw = stage / 'raw' / (role + '_' + stem + '_' + size) / f'{offset:05d}.npz'
    side = raw.with_suffix('.json')
    if side.exists():
        if read(side)['output'] != digest(raw) or read(side)['packet'] != digest(packet) or read(side)['parity'] != digest(proof):
            raise ValueError('Stored native prediction changed')
        return
    if role == 'forecast' and size == 'large' and stem == 'cambridge_peptide_full_direct' and offset == 0:
        # This is physically the identical invocation already issued for the peptide reference comparison.
        pilot = stage / 'raw/peptide_check_cambridge_peptide_full_direct_large/00000.npz'
        source = read(pilot.with_suffix('.json'))
        if source['packet'] != digest(packet) or source['output'] != digest(pilot) or read(proof)['measured'] != digest(pilot):
            raise ValueError('Different previously issued Cambridge native block')
        raw.parent.mkdir(exist_ok=True, parents=True)
        if not raw.exists():os.link(pilot, raw)
        if digest(raw) != source['output']:raise ValueError('Stored native block or hardlink changed')
        save_json(side, dict(source, role=role, parity=digest(proof), reused_from=str(pilot.relative_to(stage))))
        return
    with np.load(packet) as data:
        x, y = data['x'], data['y']
        q, ids = data['q'][offset:offset+256], data['ids'][offset:offset+256]
    if not len(ids) or (role != 'forecast' and x.shape != (720, 272)):
        raise ValueError('Wrong prediction or reference geometry')
    grids = []
    ordinary_summary = original.summarize_quantiles

    def retain(grid):
        grids.append(grid.copy(order='K'))
        return ordinary_summary(grid)

    torch.set_num_threads(1)
    cache = stage.parent / 'public_cache/hub'
    with open('/tmp/vcell-metal-kumo.lock', 'a') as lock, patch.object(original, 'summarize_quantiles', retain):
        fcntl.flock(lock, fcntl.LOCK_EX)
        if role == 'cpu_reference':
            predicted = original.kumo_predict(x, y, q, cache, size, 'cpu', 8, 256)
        else:
            predicted = predict(x, y, q, cache, size)
    if len(grids) != 1 or grids[0].shape != (len(ids), 999):
        raise ValueError('Incorrect raw eight-estimator output')
    values = np.column_stack([predicted[k] for k in FUNCTIONALS])
    np.testing.assert_array_equal(values, native_summary(grids[0]))
    save_npz(raw, dict(ids=ids, quantiles=grids[0], values=values))
    save_json(side, dict(output=digest(raw), start=offset, rows=len(ids), packet=digest(packet),
                         checkpoint=CHECKPOINTS[size], parity=digest(proof), adapter=digest(adapter),
                         role=role, estimators=8, quantiles=999))


def certify(study, stage, budget, size):
    packet = packet_path(stage, 'cambridge_' + budget + '_full_direct')
    adapter = adapter_chain(stage, size)
    with np.load(packet) as source:
        train, ids = source['train_ids'], source['ids'][:256]
    models = (study if budget == 'lower' else study / 'peptide') / 'models'
    prior = models / ('cambridge_kumo_' + size + '.npz')
    if budget == 'lower':
        measured = adapter.with_suffix('.npz')
        with np.load(measured) as raw:
            np.testing.assert_equal(raw['ids'], ids)
            observed = raw['values']
        # Recheck the exact old calibration and query matrix, including all 110 columns.
        physical = study.parent / '2026-12-07-repeat-turnover-prospects/portable_accelerator/cambridge_large/input.npz'
        if digest(physical) != read(adapter)['input']:
            raise ValueError('Different historical source')
        with np.load(packet) as current, np.load(physical) as earlier:
            for k, old in [('x','train_x'), ('y','train_y'), ('train_ids','train_ids')]:
                np.testing.assert_equal(current[k], earlier[old])
            np.testing.assert_equal(current['q'][:256], earlier['query_x'])
    else:
        measured = stage / 'raw' / ('peptide_check_cambridge_peptide_full_direct_' + size) / '00000.npz'
        if read(measured.with_suffix('.json'))['output'] != digest(measured):
            raise ValueError('Invalid authentic Cambridge peptide calculation')
        observed = combine([measured], ids)
    if budget == 'peptide' and size == 'large':
        prior = stage / 'raw/cpu_reference_cambridge_peptide_full_direct_large/00000.npz'
        note = read(prior.with_suffix('.json'))
        if note['role'] != 'cpu_reference' or note['output'] != digest(prior) or note['packet'] != digest(packet):
            raise ValueError('Missing newly computed original CPU reference')
        target = combine([prior], ids)
        # Compare all native quantiles as well as both native summaries for this new reference.
        with np.load(prior) as original, np.load(measured) as candidate:
            delta = abs(original['quantiles'] - candidate['quantiles'])
        quantiles=dict(maximum=float(delta.max()), mean=float(delta.mean()), count=int(delta.size))
        kind = 'new original CPU calculation'
    else:
        target = historical_reference(prior, budget, train, ids)
        observed = np.clip(observed, 0, 1)
        quantiles = None
        kind = 'previous original Cambridge study bank'
    support = compare(observed, target)
    if not support['passed']:
        raise ValueError(('Cambridge native functional mismatch', support))
    save_json(stage / ('kumo_' + size + '_' + budget + '_accepted.json'),
              dict(support=support, native_quantiles=quantiles, reference_kind=kind, source=digest(packet),
                   historical_or_native_cpu=digest(prior), measured=digest(measured), adapter=digest(adapter)))


def collect(stage, stem, size):
    packet = packet_path(stage, stem)
    with np.load(packet) as source:
        ids, train = source['ids'], source['train_ids']
    budget = 'peptide' if '_peptide_' in stem else 'lower'
    parity = stage / ('kumo_' + size + '_' + budget + '_accepted.json')
    folder = stage / 'raw' / ('forecast_' + stem + '_' + size)
    blocks = [folder / f'{i:05d}.npz' for i in range(0, len(ids), 256)]
    records = []
    for offset, path in zip(range(0, len(ids), 256), blocks, strict=True):
        note = read(path.with_suffix('.json'))
        if (note['start'] != offset or note['rows'] != min(256,len(ids)-offset)
                or note['packet'] != digest(packet) or note['output'] != digest(path)
                or note['parity'] != digest(parity) or note['checkpoint'] != CHECKPOINTS[size]):
            raise ValueError('One native quantile block changed')
        records.append(dict(path=str(path.relative_to(stage)), output=note['output'], receipt=digest(path.with_suffix('.json'))))
    out = bank_path(stage, stem, 'kumo_' + size)
    save_npz(out, dict(ids=ids, train_ids=train, names=FUNCTIONALS, values=combine(blocks, ids)))
    save_json(out.with_suffix('.json'), dict(output=digest(out), packet=digest(packet), checkpoint=CHECKPOINTS[size],
                                            raw=records, estimators=8, quantiles=999, parity=digest(parity)))


if __name__ == '__main__':
    args = sys.argv[1:]
    if args[0] == 'certify':
        certify(Path(args[1]), Path(args[2]), args[3], args[4])
    elif args[0] == 'chunk':
        issue_chunk(Path(args[1]), args[2], args[3], int(args[4]), args[5])
    elif args[0] == 'collect':
        collect(Path(args[1]), args[2], args[3])
    else:
        raise ValueError(args[0])
