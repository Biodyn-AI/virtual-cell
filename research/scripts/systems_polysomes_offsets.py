"""Study 763. Fit small calibration panels and score only the frozen held estimates."""
import json
from pathlib import Path
import sys

import numpy as np

from scripts import systems_polysomes_agreement as agree
from scripts import systems_polysomes_context_test as previous
from scripts import systems_polysomes_scale as transfer
from vhcell.systems_field import build_field, losses, _summaries


MODEL = 'offset.mapped.integrated'
ADAPTIVE = '764.adaptive'
BUDGETS = (128, 32, 512, None)
SCALE = '2026-12-18-systems-polysomes-scale'
SCORES = '6cacdbd2001bfbf57be9a1eae88e8362285802b65d01f42167f7bbec21fe1428'


def select(groups, outer, budget):
    eligible = np.flatnonzero(groups != outer)
    if outer not in range(4) or budget not in BUDGETS or (budget or 0) > len(eligible):
        raise ValueError('Invalid reference budget or group')
    return np.random.default_rng(763+outer).permutation(eligible)[:budget]


def contrast(view, center):
    raw = view-center
    diff = raw[:, :, 1]-raw[:, :, 0]
    return (diff[:, :, 1]-diff[:, :, 0]).mean(1)


def reference(levels, subset):
    # Never normalize an anchor using levels from an evaluation chromosome.
    visible = levels[subset]
    center = np.median(visible, axis=0)
    return contrast(visible, center), center


def offsets(anchors, labels, fields, test):
    if (np.intersect1d(anchors, test).size or len(np.unique(anchors)) != len(anchors)
            or labels.shape != (len(anchors),) or not np.isfinite(labels).all()):
        raise ValueError('Invalid or overlapping reference subset')
    return {'offset.'+k:v[test]+np.median(labels-v[anchors]) for k, v in fields.items()}


def load_donor(root, site, lock, release):
    # Only the donor gets access to the saved supervised predictions.
    item = agree.load(root, site, 'training', release, lock['methods'])
    packet = previous.private_packet(root.parent, site, agree.LOCK, agree.ACQUISITION)
    groups = previous.split_axis(item['chromosome'])
    controls = packet['levels'][packet['common'], :, 0]
    return item, transfer.scale(controls, groups)


def issue(dest, site, budget):
    from vhcell.systems_polysomes_anchors import forecast

    root = dest.parent/agree.SOURCE
    lock = previous.check_lock(root, agree.LOCK)
    path = root/'forecasts/frozen.json'
    if previous.digest(path) != agree.FROZEN:
        raise ValueError('Changed donor forecasts')
    source, origin_scale = load_donor(root, site, lock, json.loads(path.read_bytes()))
    target = next(lab for lab in previous.SITES if lab != site)
    packet = previous.private_packet(dest.parent, target, agree.LOCK, agree.ACQUISITION)
    common = packet['common']
    agree.align(source, dict(site=target, genes=packet['genes'][common],
                             chromosome=packet['chromosome'][common]))
    groups = previous.split_axis(source['chromosome'])
    target_scale = transfer.scale(packet['levels'][common, :, 0], groups)
    axis = np.flatnonzero(common)
    saved, full, labels = {}, None, None
    for outer in range(4):
        previous.normal_pressure()
        anchors = select(groups, outer, budget)
        test = np.flatnonzero(groups == outer)
        # One scale for all genes in this application, including the anchors.
        fields = transfer.forecasts(source, target, origin_scale[test[0]], target_scale[test[0]])
        y, center = reference(packet['levels'], axis[anchors])
        shifted = offsets(anchors, y, fields, test)
        adaptive = forecast(anchors, y, fields, test)
        estimates = {**{k:v[test] for k, v in fields.items()}, **shifted, **adaptive}
        if len(estimates) != 616 or ADAPTIVE not in estimates:
            raise ValueError('Unexpected adaptive roster')
        if full is None:
            labels = list(estimates)
            full = np.full((len(labels), len(groups)), np.nan)
        if list(estimates) != labels:
            raise ValueError('Mixed prediction labels')
        full[:, test] = np.stack(list(estimates.values()))
        saved['anchors'+str(outer)] = anchors
        saved['center'+str(outer)] = center
    if not np.isfinite(full).all():
        raise ValueError('Incomplete predictions')
    stem = site+'_'+str(budget or 'all')
    path = dest/(stem+'.npz')
    with path.open('xb') as f:
        np.savez_compressed(f, labels=labels, predictions=full, genes=source['genes'],
                            groups=groups, chromosome=source['chromosome'], **saved)
    print('Issued', stem, flush=True)
    return stem, dict(to=target, budget=budget, sha=previous.digest(path))


def totals(pred, target, chrom, spec):
    return losses(target[:, None], pred[:, :, None], chrom, np.unique(chrom).tolist(), spec, chunk=48)


def evaluate(sums, counts, labels, names, spec, draws):
    width = len(counts)
    weights = transfer.resample(width, draws)
    size = weights @ counts
    left, right = np.array([s[:2] for s in spec]).T
    output = {}
    for model in (MODEL, ADAPTIVE):
        ref = labels.index(model)
        chosen = (weights @ sums[:, ref])/size
        individuals = [i for i in range(len(labels)) if i != ref]
        records = []
        for start in range(0, len(individuals), 32):
            idx = individuals[start:start+32]
            keys = [labels[i] for i in idx]
            rivals = (weights @ sums[:, idx])/size[:, None]
            records.extend(_summaries(keys, chosen, rivals, keys, [1]*len(keys), width, draws, model))
        own = (left == ref) | (right == ref)
        masks = dict(singles=~own & (left == right), pairs=~own & (left != right),
                     own_pairs=own & (left != right))
        winners = {}
        for tag, mask in masks.items():
            idx = np.flatnonzero(mask)
            winner = idx[sums.sum(0)[idx].argmin()]
            # Stream all eligible competitors. Discard only if the point winner
            # dominates on every chromosome, as in 762.
            minimum = np.full(len(size), np.inf)
            retained = 0
            for pos in range(0, len(idx), 4096):
                batch = idx[pos:pos+4096]
                keep = batch[np.any(sums[:, batch] < sums[:, winner, None], axis=0) | (batch == winner)]
                retained += len(keep)
                for j in range(0, len(keep), 96):
                    np.minimum(minimum, (weights @ sums[:, keep[j:j+96]]).min(1), out=minimum)
            winners[tag] = (minimum/size, winner, len(idx), retained)
        a, b = winners['singles'], winners['pairs']
        winners['field'] = (np.minimum(a[0], b[0]), a[1] if a[0][0] <= b[0][0] else b[1],
                            a[2]+b[2], a[3]+b[3])
        masks['field'] = ~own
        for tag, (minimum, winner, n, retained) in winners.items():
            row = next(_summaries([tag], chosen, minimum[:, None], [names[winner]], [n], width, draws, model))
            idx = np.flatnonzero(masks[tag])
            omitted = []
            for w in weights[1:width+1]:
                scores = (w @ sums)[idx]
                omitted.append(names[idx[scores.argmin()]])
            records.append(dict(row, retained=retained, omission_winners=omitted))
        output[model] = {r['comparison']:r for r in records}
    return output


def verify_setting(stem, record):
    source, size = stem.split('_')
    if ({source,record['to']} != set(previous.SITES) or record['budget'] not in BUDGETS
            or size != str(record['budget'] or 'all')):
        raise ValueError('Wrong direction or calibration size')


def assess(dest, stem, record, earlier):
    verify_setting(stem, record)
    file = dest/(stem+'.npz')
    if previous.digest(file) != record['sha']:
        raise ValueError('Forecast digest mismatch')
    site = stem.split('_')[0]
    packet = previous.private_packet(dest.parent, record['to'], agree.LOCK, agree.ACQUISITION)
    axis = np.flatnonzero(packet['common'])
    chrom = packet['chromosome'][axis]
    groups = previous.split_axis(chrom)
    response = np.full(len(axis), np.nan)
    with np.load(file) as saved:
        np.testing.assert_array_equal(saved['genes'], packet['genes'][axis])
        np.testing.assert_array_equal(saved['chromosome'], chrom)
        np.testing.assert_array_equal(saved['groups'], groups)
        predictions, labels = saved['predictions'], saved['labels'].tolist()
        for outer in range(4):
            ref = select(groups, outer, record['budget'])
            np.testing.assert_array_equal(ref, saved['anchors'+str(outer)])
            _, center = reference(packet['levels'], axis[ref])
            np.testing.assert_array_equal(center, saved['center'+str(outer)])
            is_test = groups == outer
            response[is_test] = contrast(packet['levels'][axis[is_test]], center)
    names, spec = build_field(labels)
    sums, counts = totals(predictions, response, chrom, spec)
    np.testing.assert_allclose(sums[:, :len(labels)].sum(0)/len(axis),
                               abs(predictions-response).mean(1), atol=1e-12)
    loss = dest/(stem+'_losses.npz')
    with loss.open('xb') as f:
        np.savez_compressed(f, totals=sums, counts=counts, labels=labels, order=np.unique(chrom))
    analyses = {}
    for draws in (16384, 65536):
        previous.normal_pressure()
        estimates = evaluate(sums, counts, labels, names, spec, draws)
        analyses[draws] = estimates
        print(stem, draws, *[estimates[m]['field']['gain_pct'] for m in (MODEL, ADAPTIVE)], flush=True)
        if all(estimates[m]['field']['gain'] <= 0. for m in (MODEL, ADAPTIVE)):
            break
    # Compare residuals on the old coordinate scale only after both procedures are fixed.
    # All adjusted errors are invariant under the change in component centering.
    original = earlier['panels']['training'][site]['runs']['16384']['field']
    prior_path = dest.parent/SCALE/(site+'_training.npz')
    if previous.digest(prior_path) != earlier['panels']['training'][site]['pin']:
        raise ValueError('Unknown scale panel')
    with np.load(prior_path) as f:
        old_names, _ = build_field(list(f['labels']))
        np.testing.assert_array_equal(f['counts'], counts)
        columns = [old_names.index(k) for k in (transfer.MODEL, original['winner'])]
        historical = f['totals'][:, columns]
    for draws, estimates in analyses.items():
        w = transfer.resample(len(counts), draws)
        ref = (w @ historical)/(w @ counts)[:, None]
        for m in (MODEL, ADAPTIVE):
            chosen = (w @ sums[:, labels.index(m)])/(w @ counts)
            rows = _summaries(['762.nominee', '762.winner'], chosen, ref,
                              [transfer.MODEL, original['winner']], [1, 1], len(counts), draws, m)
            for row in rows:
                estimates[m][row['comparison']] = row
    return dict(to=record['to'], budget=record['budget'], order=np.unique(chrom).tolist(),
                totals=previous.digest(loss), runs=analyses)


def main(dest, action, pin=None):
    if action == 'issue':
        receipts = {}
        for budget in BUDGETS:
            for site in previous.SITES:
                stem, item = issue(dest, site, budget)
                receipts[stem] = item
        with (dest/'issued.json').open('x') as out:
            print(json.dumps(receipts, indent=2), file=out)
        print(previous.digest(dest/'issued.json'))
        return
    earlier_file = dest.parent/SCALE/'scores.json'
    if (action != 'assess' or previous.digest(dest/'issued.json') != pin
            or previous.digest(earlier_file) != SCORES):
        raise ValueError('Need authenticated forecasts')
    earlier = json.loads(earlier_file.read_bytes())
    receipts = json.loads((dest/'issued.json').read_bytes())
    if list(receipts) != [s+'_'+str(b or 'all') for b in BUDGETS for s in previous.SITES]:
        raise ValueError('Incomplete roster')
    summaries = {}
    for stem, record in receipts.items():
        path = dest/(stem+'.json')
        previous.normal_pressure()
        panel = assess(dest, stem, record, earlier)
        with path.open('x') as out:
            print(json.dumps(panel, separators=(',', ':'), allow_nan=False), file=out)
        summaries[stem] = dict(pin=previous.digest(path), totals=panel['totals'],
            selected={n:{m:{k:rows[k] for k in ('field', 'pairs', 'singles', 'own_pairs',
                'offset.688.zero', MODEL if m == ADAPTIVE else ADAPTIVE, '762.nominee', '762.winner')}
                for m, rows in run.items()} for n, run in panel['runs'].items()})
    def passes(size, m, key):
        rows = [run[m][key] for s in previous.SITES for run in summaries[s+'_'+size]['selected'].values()]
        return all(min(row['gain'], row['lower_97_5'], *row['omissions']) > 0. for row in rows)
    decisions = {}
    for budget in BUDGETS:
        size = str(budget or 'all')
        decisions[size] = {m:{k:passes(size, m, k) for k in summaries['Trento_128']['selected'][16384][m]}
                           for m in (MODEL, ADAPTIVE)}
    with (dest/'scores.json').open('x') as out:
        print(json.dumps(dict(study=763, forecasts=pin, panels=summaries, passes=decisions),
                         allow_nan=False, separators=(',', ':')), file=out)
    print(previous.digest(dest/'scores.json'))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
