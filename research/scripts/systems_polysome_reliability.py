"""Study 829. Estimate recurrence of input RNA changes on other chromosomes."""
import sys
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from scripts import systems_polysome_input as old
from scripts.systems_serum_reader import receipt


PRIOR = old.ROOT / 'pilot'
PRIOR_PIN = 'a28bceeeb5c7978367d9404b36ce7b787a90135bde1624dcf07e28f731c077c9'
NOMINEE = 'local_curve'
LABELS = [*old.LABELS, NOMINEE, 'pooled_curve', 'ols', 'lad', 'proxy_ridge',
          'proxy_mean', 'proxy_median']


def curve(d, u, query):
    """Fit the typical recurring magnitude without assuming a single reliability."""
    nz = np.flatnonzero(d)
    if not len(nz):
        return np.zeros_like(query)
    order = nz[np.argsort(np.abs(d[nz]), kind='stable')]
    bins = np.array_split(order, min(32, max(1, len(order) // 100)))
    x = [np.median(np.abs(d[i])) for i in bins]
    y = [np.median(np.sign(d[i]) * u[i]) for i in bins]
    # IsotonicRegression aggregates equal x coordinates using sample weights.
    fit = IsotonicRegression(y_min=0.).fit([0., *x], [0., *y],
                                           sample_weight=[1, *map(len, bins)])
    return np.sign(query) * np.interp(np.abs(query), fit.X_thresholds_, fit.y_thresholds_)


def slopes(d, u):
    nz = np.flatnonzero(d)
    if not len(nz):
        return 0., 0.
    # An absolute-error fit through zero minimizes a weighted median of ratios.
    order = nz[np.argsort(u[nz] / d[nz])]
    cumulative = np.cumsum(np.abs(d[order]))
    i = order[np.searchsorted(cumulative, cumulative[-1] / 2)]
    return (d @ u) / (d @ d), u[i] / d[i]


def split(inputs, held, q, bio):
    """Keep the other indices of test genes out of both scaling and fitting."""
    r, n, width = inputs.shape
    if (r not in (2, 3) or width != 3 or held.shape != (n,) or held.dtype != bool
            or bio.shape != (n, 8) or q not in old.SCALES or np.min(inputs) < 0
            or not np.isfinite(inputs).all() or not (0 < held.sum() < n)):
        raise ValueError('Bad packet or partition')
    # One median per visible library and rotation, estimated on other chromosomes.
    scales = old.split._scale(inputs[:, ~held].transpose(1, 0, 2))
    levels = np.log2(1 + inputs / (q * scales[:, None]))
    control, poly, exposed = np.moveaxis(levels, -1, 0)
    d = exposed - control
    x = np.concatenate((levels, d[..., None], (control - poly)[..., None], inputs > 0,
                        np.broadcast_to(bio, (r, n, 8))), axis=2)
    u = np.stack([d[np.arange(r) != k][:, ~held].mean(0) for k in range(r)])
    return x[:, ~held].reshape(-1, 16), u.ravel(), x[:, held]


def estimate(train, u, query):
    rows = query.reshape(-1, 16)
    d, visible = train[:, 3], rows[:, 3]
    pooled = curve(d, u, visible)
    local = pooled.copy()
    train_bin, test_bin = [np.digitize((x[:, 0] + x[:, 2]) / 2, [1., 3., 5.])
                           for x in (train, rows)]
    for j in range(4):
        select, target = train_bin == j, test_bin == j
        if np.count_nonzero(d[select]) >= 400 and target.any():
            local[target] = curve(d[select], u[select], visible[target])
    linear, absolute = slopes(d, u)
    scaler = StandardScaler().fit(train)
    regression = Ridge(alpha=100.).fit(scaler.transform(train), u)
    estimates = [local, pooled, linear * visible, absolute * visible,
                 regression.predict(scaler.transform(rows))]
    for objective in ('reg:squarederror', 'reg:absoluteerror'):
        tree = XGBRegressor(objective=objective, tree_method='hist', max_depth=5,
                            n_estimators=100, learning_rate=.075, n_jobs=1, random_state=829)
        estimates.append(tree.fit(train, u).predict(rows))
    return (np.stack(estimates, axis=-1).reshape(*query.shape[:2], -1).transpose(1, 0, 2),
            dict(least_squares=linear, absolute=absolute))


def assess(estimates, truth, reference, chromosome):
    labels, bank, _ = old.mixtures(LABELS, estimates)
    original = set(old.mixtures(old.LABELS, estimates[:1, :1, :len(old.LABELS)])[0])
    labels.append('reference')
    errors = np.abs(np.concatenate((bank, reference[..., None]), axis=-1)
                    - truth[..., None]).mean(1)
    if not np.isfinite(errors).all() or len(set(labels)) != len(labels):
        raise ValueError('Invalid prediction bank')
    chrom, group = np.unique(chromosome, return_inverse=True)
    counts = np.bincount(group)
    totals = np.zeros((len(chrom), len(labels)))
    np.add.at(totals, group, errors)
    point = totals.sum(0) / len(truth)
    omissions = (totals.sum(0) - totals) / (len(truth) - counts[:, None])
    weights = np.random.default_rng(829).multinomial(
        len(chrom), np.ones(len(chrom)) / len(chrom), size=16384)
    boot = (weights @ totals) / (weights @ counts)[:, None]
    nominee = labels.index(NOMINEE)
    fields = {k: [labels.index(k)] for k in ('zero', 'input', 'reference', old.NOMINEE)}
    fields.update(singles=[i for i in range(len(LABELS)) if i != nominee],
                  original=[i for i, name in enumerate(labels) if name in original],
                  separate=[i for i, name in enumerate(labels[:-1]) if NOMINEE not in name],
                  all=[i for i in range(len(labels) - 1) if i != nominee])
    report = {}
    for field, rivals in fields.items():
        best = rivals[np.argmin(point[rivals])]
        low, high = np.quantile(old.gains(boot, nominee, rivals), [.00625, .99375])
        omit = old.gains(omissions, nominee, rivals)
        gain = old.gains(point[None, :], nominee, rivals)[0]
        report[field] = dict(best=labels[best], gain=gain, lower=low, upper=high,
                             omissions=dict(zip(map(str, chrom), omit, strict=True)),
                             pass_site=bool(min(low, gain, min(omit)) > 0))
    return dict(mae=dict(zip(labels, point, strict=True)), comparisons=report,
                genes=len(truth), rotations=truth.shape[1], chromosomes=chrom.tolist(),
                chromosome_sizes=counts.tolist(), absolute_error_sums=totals.tolist())


def issue(folder):
    note = receipt(PRIOR / 'issued/issued.json', PRIOR_PIN)
    inputs = receipt(PRIOR / 'released.json', note['release'])
    if note['labels'] != old.LABELS:
        raise ValueError('Different earlier methods')
    folder.mkdir()
    files, slopes_by_panel = {}, {}
    chrom, atlas = old.public()
    for site in old.PANELS:
        path = PRIOR / (site + '.npz')
        if old.digest(path) != inputs[path.name]:
            raise ValueError('Changed visible measurements')
        with np.load(path, allow_pickle=False) as archive:
            axis, visible = archive['axis'], archive['visible']
        groups = old.split.split_axis(chrom[axis])
        for q in old.SCALES:
            name = f'{site}_polysome_{q}.npy'
            path = PRIOR / 'issued' / name
            if old.digest(path) != note['files'][name]:
                raise ValueError('Changed historical estimates')
            previous = np.load(path, allow_pickle=False)
            fresh = np.full((*previous.shape[:2], 7), np.nan)
            slopes_by_panel[name] = []
            for fold in range(4):
                held = groups == fold
                x, y, query = split(visible, held, q, atlas[axis])
                np.testing.assert_array_equal(query[:, :, 3].T, previous[held, :, 1])
                fresh[held], info = estimate(x, y, query)
                slopes_by_panel[name].append(info)
            if not np.isfinite(fresh).all():
                raise ValueError('Missing estimates')
            np.save(folder / name, np.concatenate((previous, fresh), axis=-1), allow_pickle=False)
            files[name] = old.digest(folder / name)
            print(name, flush=True)
    old.write(folder / 'issued.json', dict(prior=PRIOR_PIN, labels=LABELS, files=files,
                                          slopes=slopes_by_panel))
    return old.digest(folder / 'issued.json')


def score(folder, pin):
    note = receipt(folder / 'issued.json', pin)
    names = {f'{site}_polysome_{q}.npy' for site in old.PANELS for q in old.SCALES}
    if (note['prior'] != PRIOR_PIN or note['labels'] != LABELS or set(note['files']) != names
            or any(old.digest(folder / name) != note['files'][name] for name in names)):
        raise ValueError('Changed new forecast bank')
    prior = receipt(PRIOR / 'issued/issued.json', PRIOR_PIN)
    packets = receipt(PRIOR / 'released.json', prior['release'])
    chrom, _ = old.public()
    reports = {}
    for site in old.PANELS:
        axis, raw = old.acquire(site)
        path = PRIOR / (site + '.npz')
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
            reports[key] = assess(table, target[..., 0], ref[..., 0], chrom[axis])
            print(key, reports[key]['comparisons']['all']['gain'], flush=True)
    old.write(folder / 'scores.json', dict(forecasts=pin, panels=reports))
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
