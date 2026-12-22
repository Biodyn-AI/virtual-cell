"""Study 842. Eleven previously used acquisitions for historical calibration only."""
import numpy as np
from scripts import systems_polysome_input as old
from scripts import systems_polysome_coupling as coupling
from scripts.systems_redistribution_nested import INPUTS, PANELS, read
from scripts.systems_serum_reader import receipt, BASE

ROOT = BASE / '2026-12-19-systems-polysome-calibration'
FROZEN = BASE / '2026-12-19-systems-polysome-coupling/issued'
PIN = '5383c3529d7babf693ec6ead849e682b8b9865b5de2a48aa4e00791d40958849'


def history():
    for tag, site, q in PANELS.values():
        if q == .1:
            folder, pin = INPUTS[tag]
            note = receipt(folder / 'issued.json', pin)
            path = folder / (site + '.npz')
            yield tag + '_' + site, *read(path, note['files'][path.name])
    for site in old.PANELS:
        yield site, *old.acquire(site)


def prior(site, q):
    note = receipt(FROZEN / 'issued.json', PIN)
    path = FROZEN / f'{site}_polysome_{q}.npy'
    if note['labels'] != coupling.LABELS or old.digest(path) != note['files'][path.name]:
        raise ValueError('Historical method mismatch')
    return np.load(path, allow_pickle=False)


def lab(site):
    return 'Montreal' if site.startswith('Montreal') else site.split('_')[-1]


def library(signatures, exclude):
    omitted = {lab(site) for site in exclude}
    return np.stack([x for site, x in signatures.items() if lab(site) not in omitted], axis=1)


def panels(q, chrom):
    from vhcell import systems_fraction_calibration as model
    packets, signatures = {}, {}
    for site, axis, raw in history():
        groups = old.split.split_axis(chrom[axis])
        visible = np.stack([old.packet(raw, k) for k in range(raw.shape[-1])])
        y = old.outcomes(raw, groups, q)[0][:, :, 0]
        path = ROOT / f'old_{q}' / (site + '.npy')
        pair = np.load(path, allow_pickle=False)
        packets[site] = (axis, visible, groups, pair, y)
        t, p, e = np.moveaxis(np.log2(1 + visible / (q * old.split._scale(visible.transpose(1, 0, 2))[:, None])), -1, 0)
        signatures[site] = model.signature(axis, (e-t).T, (t-p).T, y)
    return packets, signatures


def examples(q, packets, signatures, exclude=()):
    from vhcell import systems_fraction_calibration as model
    omitted = {lab(site) for site in exclude}
    for site, (axis, v, groups, pair, y) in packets.items():
        if lab(site) in omitted:
            continue
        memory = library(signatures, (*exclude, site))[axis]
        x = model.features(v, groups, q, pair, memory)
        yield site, x.reshape(-1, x.shape[-1]), y.ravel()


def freeze(q):
    from vhcell import systems_fraction_calibration as model
    folder = ROOT / f'fit_{q}'
    folder.mkdir()
    packets, signatures = panels(q, old.public()[0])
    training = list(examples(q, packets, signatures))
    x = np.concatenate([a for _, a, _ in training])
    y = np.concatenate([b for _, _, b in training])
    # Each lab and each acquisition within a lab receive equal total mass.
    weights = np.concatenate([
        np.full(len(b), 1. / (len(b)*sum(lab(t) == lab(site) for t, _, _ in training)))
        for site, _, b in training])
    fits = model.learn(x, y, weights/weights.mean())
    np.save(folder / 'memory.npy', library(signatures, []), allow_pickle=False)
    for name, predictor in fits.items():
        predictor.save_model(folder / (name + '.ubj'))
    note = dict(sites=list(packets), rows=len(y),
                files={p.name:old.digest(p) for p in sorted(folder.iterdir()) if not p.name.startswith('.')})
    memory, stored = load(q, {str(q):note})
    np.testing.assert_array_equal(memory, library(signatures, []))
    np.testing.assert_array_equal(model.predict(x[::13], fits), model.predict(x[::13], stored))
    old.write(ROOT / f'fit_{q}.json', note)


def load(q, frozen):
    from xgboost import XGBRegressor
    from vhcell import systems_fraction_calibration as model
    from scripts.systems_serum_reader import safe
    folder = ROOT / f'fit_{q}'
    note = frozen[str(q)]
    files = note['files']
    if set(files) != {'memory.npy', *(k + '.ubj' for k in model.TREES)}:
        raise ValueError('Historical feature inventory mismatch')
    for key, pin in files.items():
        if old.digest(safe(folder, key)) != pin:
            raise ValueError('Changed historical model')
    memory = np.load(folder / 'memory.npy', allow_pickle=False)
    if memory.shape != (19301, 11, 3) or not np.isfinite(memory).all():
        raise ValueError('Historical atlas mismatch')
    fits = {}
    for key in model.TREES:
        estimator = XGBRegressor(n_jobs=1)
        estimator.load_model(folder / (key + '.ubj'))
        fits[key] = estimator
    return memory, fits


def historical_pair(visible, groups, q, bio, priors):
    """Study 837 off and one estimates. Also admit older four-index studies."""
    from vhcell import systems_polysome_coupling as m
    r, n, _ = visible.shape
    values = visible.transpose(1, 0, 2)
    if r not in (2, 3, 4):
        raise ValueError('Different historical count')
    pair = np.empty((n, r, 2))
    for k in range(4):
        held = groups == k
        levels = np.log2(1 + values / (q * old.split._scale(values[~held])))
        t, p, exposed = np.moveaxis(levels, -1, 0)
        d, gap = exposed - t, t - p
        observed = d[~held]
        centered = gap[~held] - np.median(gap[~held], axis=0)
        common = np.concatenate((levels, values > 0, d[..., None], gap[..., None],
                                 np.broadcast_to(bio[:, None, :], (n, r, 8)),
                                 np.broadcast_to(np.eye(r), (n, r, r))), axis=2)
        projected = m.context(d, gap, groups, k, priors)
        for j, key in enumerate(('off', 'one')):
            proxy = observed + j * centered
            y = np.column_stack([proxy[:, np.arange(r) != i].mean(1) for i in range(r)])
            slope = (observed * y).sum(0) / np.maximum((observed**2).sum(0), 1.e-10)
            residual = (y - slope * observed).ravel()
            design = np.concatenate((common, projected[key]), axis=2)
            x, z = (design[mask].reshape(-1, design.shape[-1]) for mask in (~held, held))
            base = (slope * d[held]).ravel()
            pred = base + .5 * (m.programs._tree(x, residual, z, 'reg:squarederror').astype(float)
                                + m.programs._tree(x, residual, z, 'reg:absoluteerror'))
            pair[held, :, j] = m.programs.transport(t[held], p[held], pred.reshape(-1, r))
    return pair


def reproduce(q):
    directory = ROOT / f'old_{q}'
    directory.mkdir()
    chrom, atlas, maps = coupling.studies.reference()
    for site, axis, raw in history():
        groups = old.split.split_axis(chrom[axis])
        visible = np.stack([old.packet(raw, k) for k in range(raw.shape[-1])])
        if site in old.PANELS:
            pair = prior(site, q)[:, :, 29:31]
        else:
            pair = historical_pair(visible, groups, q, atlas[axis], tuple(m[axis] for m in maps))
        if site == 'NYU':
            check = historical_pair(visible, groups, q, atlas[axis], tuple(m[axis] for m in maps))
            np.testing.assert_array_equal(pair, check)
        dest = directory / (site + '.npy')
        np.save(dest, pair, allow_pickle=False)
        print(site, q, pair.shape, old.digest(dest), flush=True)


if __name__ == '__main__':
    import sys
    (freeze if sys.argv[1] == 'freeze' else reproduce)(float(sys.argv[-1]))
