"""Study 917. Necessary inequalities for adding a fixed blend to a CD4 field."""
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import sys
import warnings

import numpy as np
from scipy.optimize import linprog, minimize, OptimizeWarning

ROOT = Path('/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses/2026-12-19-systems-cd4-certify')
PLAN = 'c2cee50e506960dffd9948f56540925cfe1037fe465391182ea29c6b875f6ef5'
OLD = 'a5a7631b0f01b233774f2bf68c5f8eb909050f1fd9c9637c7c5caca69977b59a'
SITES = ['Stanford', 'Berlin', 'Miami', 'Melbourne', 'CAVA', 'Immuno']
PEOPLE = [19, 17, 18, 30, 39, 17]
COUNTS = {914:120, 916:135}
PAD = 1.e-8
FLOOR = 1.e-7


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    require(not path.is_symlink(), 'Unexpected symlink')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(path, pin):
    require(sha(path) == pin, 'Checksum mismatch for ' + str(path))
    return path


def write(path, record):
    with path.open('x') as out:
        print(json.dumps(record, indent=2, allow_nan=False), file=out)
    return sha(path)


def load(study, pin):
    checked(Path('docs/systems_cd4_certify_plan.md'), PLAN)
    suffix = {914:'conditional', 916:'shared-score'}[study]
    folder = ROOT.parent / ('2026-12-19-systems-cd4-' + suffix) / 'scores'
    record = json.loads(gzip.decompress(checked(folder/'comparisons.json.gz', pin).read_bytes()))
    names = record['methods']
    require(record['study'] == study and list(record['sites']) == SITES, 'Wrong comparison')
    require(len(names) == len(set(names)) == COUNTS[study], 'Wrong basis')
    require(names[-1] == {914:'conditional914', 916:'shared916'}[study], 'Nominee')
    require((pin if study == 914 else record['previous']) == OLD, 'History')
    labels = names + [p+a+'+'+b for p in ('', '25:', '75:') for a,b in itertools.combinations(names, 2)]
    require(labels == record['labels'] and len(labels) == len(set(labels)), 'Wrong mixture order')
    return folder, record


def recover(loss, n):
    """Residual products are fixed by the losses of two methods and their midpoint."""
    i, j = np.triu_indices(n, 1)
    diag = loss[:, :n]
    gram = np.zeros((len(loss), n, n))
    gram[:, np.arange(n), np.arange(n)] = diag
    gram[:, i, j] = gram[:, j, i] = 2*loss[:, n:n+len(i)] - .5*(diag[:, i]+diag[:, j])
    for block, a in enumerate((.5, .25, .75)):
        start = n + block*len(i)
        replay = a*a*diag[:, i] + (1-a)**2*diag[:, j] + 2*a*(1-a)*gram[:, i, j]
        require(np.max(abs(replay - loss[:, start:start+len(i)])) < 1.e-13, 'Inconsistent mixture loss')
    return gram


def failures(size):
    # The linear quantile interpolates between zero-based ranks floor(h), ceil(h).
    return (size-1+239)//240


def tangents(gram, draws, rival, anchor):
    residual = gram @ anchor
    return draws @ (2*residual - (residual @ anchor)[:, None]) - rival[:, None] - PAD


def trimmed(lines, k):
    require(0 < k < len(lines), 'Invalid trim')
    # Every coordinate may drop a different set of k positive terms. This
    # relaxation favors the proposed blend and preserves a necessary condition.
    dropped = np.partition(lines, -k, axis=0)[-k:].clip(0)
    return (lines.sum(0) - dropped.sum(0)) / len(lines)


def simplex(point):
    positive = point.clip(0)
    require(positive.sum() > 0 and np.isfinite(positive).all(), 'Infeasible search point')
    return positive / positive.sum()


def start_point(gram):
    n = len(gram)
    q = (gram-gram.min()) * 100
    fit = minimize(lambda u: (u@q@u, 2*q@u), np.eye(n)[np.argmin(np.diag(q))],
                   jac=True, method='SLSQP', bounds=[(0.,1.)]*n,
                   constraints=[dict(type='eq', fun=lambda x:x.sum()-1, jac=lambda x:np.ones(n))],
                   options=dict(maxiter=1200, ftol=1.e-14))
    # Optimality is unnecessary. Any feasible anchor gives a valid tangent.
    return simplex(fit.x)


def separate(rows):
    m, n = rows.shape
    # HiGHS forwards the threads option to its underlying solver.
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'Unrecognized options detected.*threads', OptimizeWarning)
        fit = linprog(np.r_[np.zeros(n), 1.], A_ub=np.column_stack([1.e4*rows, -np.ones(m)]),
                      b_ub=np.zeros(m), A_eq=np.r_[np.ones(n), 0.][None], b_eq=[1.],
                      bounds=[(0., None)]*n+[(None, None)], method='highs', options={'threads':1})
    require(fit.success, fit.message)
    return simplex(fit.x[:-1]), simplex(-fit.ineqlin.marginals)


def search(pair, rounds=18):
    size = len(pair[0][1])
    anchor = start_point(np.mean([g.mean(0) for g,_,_ in pair], axis=0))
    k = failures(size)
    anchors, orders, rows = [], [], []
    for _ in range(rounds):
        anchors.append(anchor.tolist())
        step = []
        for gram, draws, rival in pair:
            line = tangents(gram, draws, rival, anchor)
            excess = draws @ ((gram @ anchor) @ anchor) - rival
            order = np.argsort(excess, kind='stable')[::-1]
            step.append(order)
            for fraction in (1, 2, 4, 8):
                rows.append(trimmed(line[order[:size//fraction]], k))
        orders.append(step)
        matrix = np.stack(rows)
        candidate, mass = separate(matrix)
        slack = float((mass @ matrix).min())
        if slack > .0002:
            break
        anchor = simplex(.6*anchor + .4*candidate)
    witness = dict(anchors=anchors, mass=mass.tolist(), slack=slack, excluded=slack>FLOOR)
    return witness, np.asarray(orders, dtype=np.int32)


def profile(folder, record, index):
    site = SITES[index]
    loss = np.load(checked(folder/(site+'.npy'), record['files'][site]))
    require(loss.shape == (PEOPLE[index], len(record['labels'])) and np.isfinite(loss).all(),
            'Participant dimensions or loss')
    best = loss.mean(0).argmin()
    omitted = (loss.sum(0)-loss).argmin(1)
    scale = loss.mean(0)[best]
    require(scale > 0., 'Invalid scale')
    gram = recover(loss, len(record['methods'])) / scale
    lower = np.linalg.eigvalsh(gram).min()
    require(lower > -1.e-10, 'Indefinite cross-products')
    info = dict(people=len(loss), winner=record['labels'][best], scale=scale,
                winner_changes=int((omitted != best).sum()), min_eigenvalue=lower)
    return loss, gram, info


def schedule(profile, index, size, original):
    loss, gram, info = profile
    # Reselect from the complete old field for the hypothetical new entrant.
    # Separately verify the registered historical test excluding its own nominee.
    n = len(loss)
    j = gram.shape[-1]-1
    plan = np.random.default_rng([866,index,size]).multinomial(n, np.full(n,1/n), size)/n
    best, previous = np.empty(size), np.empty(size)
    for start in range(0, size, 512):
        sl = slice(start, start+512)
        scores = plan[sl] @ loss
        best[sl] = scores.min(1)
        scores[:, j] = np.inf
        previous[sl] = scores.min(1)
    delta = previous - plan @ loss[:, j]
    for key, values in [('limits', delta), ('percent_limits', 100*delta/previous)]:
        limits = np.quantile(values, [1/240,239/240])
        require(np.max(abs(limits-original[key][str(size)]['family'])) < 1.e-10, 'Schedule mismatch')
    return gram, plan, best/info['scale']


def run(study, pin):
    folder, record = load(study, pin)
    target = ROOT / str(study)
    target.mkdir()
    panels = [profile(folder, record, index) for index in range(6)]
    slots = []
    for size in (16384, 65536):
        for i in (0, 2, 4):
            sites = SITES[i:i+2]
            pair = [schedule(panels[t], t, size, record['sites'][SITES[t]]['full']) for t in (i,i+1)]
            cert, orders = search(pair)
            path = target / f'{i}_{size}.npy'
            with path.open('xb') as f:
                np.save(f, orders)
            slot = dict(sites=sites, size=size, failures=failures(size), order_hash=sha(path), **cert)
            slots.append(slot)
            print(study, sites, size, len(cert['anchors']), cert['slack'], cert['excluded'], flush=True)
    stats = dict(study=917, field=study, scores=pin, plan=PLAN, program=sha(Path(__file__)),
                 basis=COUNTS[study], rivals=len(record['labels']), pad=PAD, safety=FLOOR,
                 panels={s:p[2] for s,p in zip(SITES, panels, strict=True)}, certificates=slots)
    print(write(target/'certificates.json', stats), flush=True)


if __name__ == '__main__':
    run(int(sys.argv[1]), sys.argv[2])
