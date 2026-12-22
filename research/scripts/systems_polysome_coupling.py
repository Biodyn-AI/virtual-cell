"""Study 837. Prespecified control-fraction calibration using the 830 roster."""
import sys
from pathlib import Path

import numpy as np

from scripts import systems_polysome_input as old
from scripts import systems_polysome_programs as studies
from scripts.systems_serum_reader import BASE, receipt
from vhcell import systems_polysome_coupling as model


PRIOR = BASE / '2026-12-19-systems-polysome-programs/issued'
PRIOR_PIN = 'b6dc414258af459eabe488c7e74aab6628cd6d7b8d78ff24becff7de17f31374'
LABELS = studies.LABELS + model.METHODS
EXTRA = [studies.model.NOMINEE, *model.METHODS[1:]]


def estimates(visible, groups, q, bio, priors):
    values = np.full((len(groups), len(visible), len(model.METHODS)), np.nan)
    summaries = []
    for k in range(4):
        values[groups == k], info = model.fold(visible, groups, k, q, bio, priors)
        summaries.append(info)
    if not np.isfinite(values).all():
        raise ValueError('Missing predictions')
    return values, summaries


def issue(folder):
    note = receipt(PRIOR / 'issued.json', PRIOR_PIN)
    earlier, packets = studies.inputs()
    if (note['labels'] != studies.LABELS or note['prior'] != studies.PRIOR_PIN
            or set(note['files']) != set(earlier['files'])):
        raise ValueError('Incompatible historical roster')
    folder.mkdir()
    chrom, atlas, maps = studies.reference()
    files, rates = {}, {}
    for site in old.PANELS:
        path = studies.previous.PRIOR / (site + '.npz')
        if old.digest(path) != packets[path.name]:
            raise ValueError('Changed visible triples')
        with np.load(path, allow_pickle=False) as archive:
            axis, visible = archive['axis'], archive['visible']
        groups = old.split.split_axis(chrom[axis])
        priors = tuple(mapping[axis] for mapping in maps)
        for q in old.SCALES:
            name = f'{site}_polysome_{q}.npy'
            if old.digest(PRIOR / name) != note['files'][name]:
                raise ValueError('Changed program predictions')
            fixed = np.load(PRIOR / name, allow_pickle=False)
            fresh, rates[name] = estimates(visible, groups, q, atlas[axis], priors)
            bank = np.concatenate((fixed, fresh), axis=2)
            np.save(folder / name, bank, allow_pickle=False)
            np.testing.assert_array_equal(np.load(folder / name, allow_pickle=False), bank)
            files[name] = old.digest(folder / name)
            print(name, bank.shape, files[name], flush=True)
    old.write(folder / 'issued.json', dict(prior=PRIOR_PIN, labels=LABELS, files=files, rates=rates))
    return old.digest(folder / 'issued.json')


def score(folder, pin):
    note = receipt(folder / 'issued.json', pin)
    earlier, packets = studies.inputs()
    if (note['prior'] != PRIOR_PIN or note['labels'] != LABELS
            or set(note['files']) != set(earlier['files'])
            or any(old.digest(folder / name) != h for name, h in note['files'].items())):
        raise ValueError('Changed or incomplete forecasts')
    chrom, _ = old.public()
    panels = {}
    for site in old.PANELS:
        axis, raw = old.acquire(site)
        path = studies.previous.PRIOR / (site + '.npz')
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
            panels[key] = studies.assess(LABELS, model.NOMINEE, table, target[..., 0], ref[..., 0],
                                         chrom[axis], seed=837, extra=EXTRA)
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
