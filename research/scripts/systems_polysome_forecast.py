"""Study 840. Issue the locked polysome forecasts from visible packets alone."""
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

from scripts import systems_polysome_bank as bank
from scripts import systems_polysome_release as release
from scripts import systems_fraction_history as history
from scripts.systems_serum_reader import REPO, digest, receipt, require, safe
from vhcell import systems_fraction_calibration as model

NOMINEE = 'fraction_calibration'
LABELS = bank.LABELS + model.METHODS
PLAN = 'docs/repeat_systems_polysome_forecast_plan.md'
PROGRAM = ('scripts/systems_polysome_forecast.py', 'scripts/systems_polysome_bank.py',
           'scripts/systems_fraction_history.py', 'src/vhcell/systems_fraction_calibration.py',
           'results/systems_fraction_history.json')


def verify(group, lockpath, lockpin):
    lock = release.verify(group, lockpath, lockpin)
    require(PLAN in lock['plans'] and all(k in lock['forecast'] for k in PROGRAM)
            and model.METHODS[0] == NOMINEE and len(set(LABELS)) == len(LABELS) <= 46,
            'Incomplete forecast registration')


def inputs(group, home, pin, lockpin, synthetic):
    require(home.name == 'visible' and home.resolve() == home, 'Invalid visible directory')
    released = receipt(home.parent / 'issued.json', pin)
    require(released['study'] == 838 and released['group'] == group and released['lock'] == lockpin
            and released['synthetic'] is synthetic and set(released['visible']) ==
            {s + '.npz' for s in release.GROUPS[group]}, 'Incorrect release')
    packets = {}
    axis = None
    for site, r in release.GROUPS[group].items():
        name = site + '.npz'
        path = safe(home, name)
        require(release.sha(path) == released['visible'][name], 'Changed visible member')
        with np.load(path, allow_pickle=False) as archive:
            require(sorted(archive.files) == ['axis', 'visible'], 'Unexpected member')
            current, v = archive['axis'], archive['visible']
        require(current.ndim == 1 and current.dtype == np.int64 and len(current) >= 10000
                and 0 <= current[0] and current[-1] < 19301 and np.all(np.diff(current) > 0)
                and (axis is None or np.array_equal(current, axis)), 'Misaligned coding genes')
        axis = current
        require(v.dtype == np.float64 and v.shape == (r, len(axis), 3) and np.isfinite(v).all()
                and v.min() >= 0 and v.max() < 2**53 and np.all(v == np.floor(v)),
                'Invalid visible counts')
        packets[site] = v
    return axis, packets


def fit(q, chrom, atlas):
    artifact = REPO / 'results/systems_fraction_history.json'
    frozen = receipt(artifact, release.sha(artifact))
    return bank.train(q, chrom, atlas), history.load(q, frozen)


def predict(axis, visible, q, reference, fitted):
    chrom, atlas, maps = reference
    groups = bank.old.split.split_axis(chrom[axis])
    previous, (memory, calibration) = fitted
    old = bank.bank(visible, groups, q, atlas[axis], tuple(m[axis] for m in maps), previous)
    x = model.features(visible, groups, q, old[:, :, 29:31], memory[axis])
    return np.concatenate((old, model.predict(x, calibration)), axis=2)


def issue(group, home, pin, output, lockpath, lockpin, *, synthetic=False):
    verify(group, lockpath, lockpin)
    axis, packets = inputs(group, home, pin, lockpin, synthetic)
    reference = bank.load_reference()
    chrom, atlas, _ = reference
    require(len(np.unique(chrom[axis])) >= 20, 'Too few chromosomes')
    destination = output / group
    require(destination.resolve() == destination and not destination.exists()
            and not destination.is_symlink(), 'Existing or invalid forecast directory')
    output.mkdir(parents=True, mode=0o700, exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=output, prefix='.' + group + '-'))
    files = {}
    for q in bank.old.SCALES:
        trained = fit(q, chrom, atlas)
        for site, visible in packets.items():
            name = f'{site}_polysome_{q}.npy'
            print('Issuing', name, flush=True)
            bank_array = predict(axis, visible, q, reference, trained)
            require(bank_array.dtype == np.float64 and np.isfinite(bank_array).all()
                    and bank_array.shape == (len(axis), len(visible), len(LABELS)),
                    'Invalid forecast')
            np.save(stage / name, bank_array, allow_pickle=False)
            np.testing.assert_array_equal(bank_array, np.load(stage / name, allow_pickle=False))
            files[name] = release.sha(stage / name)
        del trained
    verify(group, lockpath, lockpin)
    inputs(group, home, pin, lockpin, synthetic)
    keys = dict.fromkeys(packets, digest(axis.astype('<i8').tobytes()))
    note = dict(study=840, group=group, nominee=NOMINEE, labels=LABELS, axis=keys, files=files,
                lock=lockpin, synthetic=synthetic, acquisition=pin)
    out = release.save(stage / 'issued.json', note)
    require(receipt(stage / 'issued.json', out) == note and not destination.exists(),
            'Invalid forecast publication')
    stage.rename(destination)
    return out


if __name__ == '__main__':
    os.umask(0o077)
    require(__debug__ and len(sys.argv) == 7, 'Expected group, visible, receipt pin, output, lock, lock pin')
    _, group, home, pin, output, lock, sha = sys.argv
    print(issue(group, Path(home), pin, Path(output), Path(lock), sha), flush=True)
