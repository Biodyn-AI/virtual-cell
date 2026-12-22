"""Study 830. Issue gene program forecasts before evaluating previously used outcomes."""
from pathlib import Path
import sys

import numpy as np

from scripts import systems_polysome_input as old
from scripts import systems_polysome_reliability as previous
from scripts.systems_serum_reader import BASE, receipt
from vhcell import systems_polysome_programs as model


PRIOR = BASE / '2026-12-19-systems-polysome-reliability/issued'
PRIOR_PIN = '4e1c9423e8935436652194003f95f21f442b696a2900ab787909daa962a1d366'
LABELS = [*previous.LABELS, *model.METHODS]
SEED = 830


def reference():
    from scripts import systems_redistribution_blind_model as transfer
    from scripts import systems_serum_test as serum

    chrom, atlas = old.public()
    source, profiles = transfer.reference()
    known, _, _ = serum.features(np.arange(19301))
    np.testing.assert_array_equal(chrom, known['chromosome'])
    np.testing.assert_array_equal(chrom, source)
    if [m.shape[1] for m in profiles] != [350, 428]:
        raise ValueError('Different biological inputs')
    priors = (*known['graph'], *profiles)
    return chrom, atlas, priors


def estimates(visible, groups, q, bio, priors):
    values = np.full((len(groups), len(visible), len(model.METHODS)), np.nan)
    for k in range(4):
        values[groups == k] = model.fold(visible, groups, k, q, bio, priors)
    if not np.isfinite(values).all():
        raise ValueError('Missing estimates')
    return values


def inputs():
    earlier = receipt(PRIOR / 'issued.json', PRIOR_PIN)
    if earlier['labels'] != previous.LABELS or earlier['prior'] != previous.PRIOR_PIN:
        raise ValueError('Changed prior methods')
    first = receipt(previous.PRIOR / 'issued/issued.json', earlier['prior'])
    return earlier, receipt(previous.PRIOR / 'released.json', first['release'])


def issue(folder):
    earlier, packets = inputs()
    folder.mkdir()
    chrom, atlas, maps = reference()
    files = {}
    for site in old.PANELS:
        path = previous.PRIOR / (site + '.npz')
        if old.digest(path) != packets[path.name]:
            raise ValueError('Changed triple')
        with np.load(path, allow_pickle=False) as archive:
            axis, visible = archive['axis'], archive['visible']
        groups = old.split.split_axis(chrom[axis])
        priors = tuple(mapping[axis] for mapping in maps)
        for q in old.SCALES:
            name = f'{site}_polysome_{q}.npy'
            if old.digest(PRIOR / name) != earlier['files'][name]:
                raise ValueError('Changed earlier predictions')
            fixed = np.load(PRIOR / name, allow_pickle=False)
            fresh = estimates(visible, groups, q, atlas[axis], priors)
            bank = np.concatenate((fixed, fresh), axis=2)
            np.save(folder / name, bank, allow_pickle=False)
            np.testing.assert_array_equal(np.load(folder / name, allow_pickle=False), bank)
            files[name] = old.digest(folder / name)
            print(name, bank.shape, files[name], flush=True)
    old.write(folder / 'issued.json', dict(prior=PRIOR_PIN, labels=LABELS, files=files))
    return old.digest(folder / 'issued.json')


def roster(labels):
    return old.mixtures(labels, np.zeros((1, len(labels))))[0]


def assess(labels, nominee, estimates, truth, reference, chromosome, seed=SEED, extra=()):
    """Reselect in every draw. Form the pair predictions one chromosome at a time."""
    if (len(labels) != len(set(labels)) or labels[:len(LABELS)] != LABELS
            or estimates.shape != (*truth.shape, len(labels)) or reference.shape != truth.shape
            or chromosome.shape != (len(truth),) or nominee not in labels
            or not np.isfinite(estimates).all() or not np.isfinite(truth).all()
            or not np.isfinite(reference).all()):
        raise ValueError('Missing or inconsistent panel')
    names = roster(labels)
    chrom, group = np.unique(chromosome, return_inverse=True)
    counts = np.bincount(group)
    totals = np.empty((len(chrom), len(names) + 1))
    for k in range(len(chrom)):
        take = group == k
        _, pred, _ = old.mixtures(labels, estimates[take])
        totals[k, :-1] = np.abs(pred - truth[take, :, None]).mean(1).sum(0)
        totals[k, -1] = np.abs(reference[take] - truth[take]).mean(1).sum()
    names.append('reference')
    nom = names.index(nominee)
    fixed = ['zero', 'input', 'reference', previous.NOMINEE, 'no_programs', 'no_networks',
             'no_profiles', 'permuted_programs', 'program_raw', *extra]
    fields = {k: [names.index(k)] for k in fixed}
    original = set(roster(previous.LABELS))
    fields.update(singles=[i for i in range(len(labels)) if i != nom],
                  original=[i for i, name in enumerate(names) if name in original],
                  separate=[i for i, name in enumerate(names[:-1])
                            if nominee not in name.split(':')[-1].split('+')],
                  all=[i for i in range(len(names) - 1) if i != nom])
    point = totals.sum(0) / len(truth)
    omissions = (totals.sum(0) - totals) / (len(truth) - counts[:, None])
    weights = np.random.default_rng(seed).multinomial(
        len(chrom), np.ones(len(chrom)) / len(chrom), size=16384)
    boot = {field: [] for field in fields}
    for block in np.array_split(weights, 32):
        losses = (block @ totals) / (block @ counts)[:, None]
        for field, rivals in fields.items():
            boot[field].append(old.gains(losses, nom, rivals))
    report = {}
    for field, rivals in fields.items():
        best = rivals[np.argmin(point[rivals])]
        low, high = np.quantile(np.concatenate(boot[field]), [.00625, .99375])
        omit = old.gains(omissions, nom, rivals)
        gain = old.gains(point[None, :], nom, rivals)[0]
        report[field] = dict(best=names[best], gain=gain, lower=low, upper=high,
                             omissions=dict(zip(map(str, chrom), omit, strict=True)),
                             pass_site=bool(min(low, gain, min(omit)) > 0))
    return dict(mae=dict(zip(names, point, strict=True)), comparisons=report,
                genes=len(truth), rotations=truth.shape[1], chromosomes=chrom.tolist(),
                chromosome_sizes=counts.tolist(), absolute_error_sums=totals.tolist())


def score(folder, pin):
    note = receipt(folder / 'issued.json', pin)
    earlier, packets = inputs()
    if (note['prior'] != PRIOR_PIN or note['labels'] != LABELS
            or set(note['files']) != set(earlier['files'])
            or any(old.digest(folder / name) != h for name, h in note['files'].items())):
        raise ValueError('Changed or incomplete forecasts')
    chrom, _ = old.public()
    panels = {}
    for site in old.PANELS:
        axis, raw = old.acquire(site)
        path = previous.PRIOR / (site + '.npz')
        if old.digest(path) != packets[path.name]:
            raise ValueError('Changed original axis')
        with np.load(path, allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive['axis'], axis)
            for k in range(raw.shape[-1]):
                np.testing.assert_array_equal(archive['visible'][k], old.packet(raw, k))
        for q in old.SCALES:
            key = f'{site}_polysome_{q}'
            target, ref = old.outcomes(raw, old.split.split_axis(chrom[axis]), q)
            table = np.load(folder / (key + '.npy'), allow_pickle=False)
            panels[key] = assess(LABELS, model.NOMINEE, table, target[..., 0], ref[..., 0], chrom[axis])
            print(key, panels[key]['comparisons']['all']['gain'], flush=True)
    old.write(folder / 'scores.json', dict(forecasts=pin, panels=panels))
    return old.digest(folder / 'scores.json')


if __name__ == '__main__':
    mode, folder, *pins = sys.argv[1:]
    destination = Path(folder).resolve()
    if mode == 'issue' and not pins:
        print(issue(destination))
    elif mode == 'score' and len(pins) == 1:
        print(score(destination, pins[0]))
    else:
        raise ValueError('Use issue <directory> or score <directory> <issuance hash>')
