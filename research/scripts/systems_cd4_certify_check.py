"""Independent arithmetic verification of study 917, without running a solver."""
import json
from pathlib import Path
import sys
import numpy as np

# Share only paths, authentication, ordered roster checks, and file handling.
from scripts.systems_cd4_certify import ROOT, PLAN, OLD, SITES, PEOPLE, checked, require, load, sha, write


def reconstruct(table, count):
    """Use 25% predictions, checking 50% and 75% separately."""
    a, b = np.triu_indices(count, 1)
    diagonal = table[:, :count]
    half, quarter, three = np.split(table[:, count:], 3, axis=1)
    left, right = diagonal[:, a], diagonal[:, b]
    cross = (16*quarter - left - 9*right)/6.
    require(abs(cross - (16*three - 9*left - right)/6.).max() < 1.e-13, 'Quarter disagreement')
    require(abs(cross - (4*half-left-right)/2.).max() < 1.e-13, 'Midpoint disagreement')
    q = np.zeros((len(table), count, count))
    q[:, np.arange(count), np.arange(count)] = diagonal
    q[:, a, b] = q[:, b, a] = cross
    return q


def check_psd(gram):
    # The infinity norm bounds the spectral norm of this symmetric residual.
    # A shift of 1e-9 plus a verified 1e-11 residual costs at most 2.02e-9
    # because the squared distance between any two simplex points is <= 2.
    require(np.max(abs(gram)) < 100., 'Numerical scale')
    shifted = gram + np.eye(gram.shape[-1])*1.e-9
    try:
        factors = np.linalg.cholesky(shifted)
    except np.linalg.LinAlgError as exc:
        raise ValueError('Indefinite score matrix') from exc
    residual = np.max(np.sum(abs(factors @ factors.swapaxes(-1,-2) - shifted), axis=-1))
    require(residual < 1.e-11, 'Unreliable decomposition')
    return float(residual)


def probabilities(weights):
    require(np.all(weights >= 0.) and abs(weights.sum()-1.) <= 1.e-12, 'Invalid simplex')
    return weights/weights.sum()


def validate(pair, cert, orders):
    # Reordering a set of draws cannot affect validity. Each retained prefix
    # must consist of distinct indices and satisfy the stated search rule.
    size = len(pair[0][1])
    limit = int(np.ceil((size-1)*.05/12))
    d = pair[0][0].shape[-1]
    anchors = np.asarray(cert['anchors'])
    mass = probabilities(np.asarray(cert['mass']))
    require(1 <= len(anchors) <= 18 and anchors.shape == (len(anchors),d), 'Anchor size')
    require(orders.shape == (len(anchors),2,size) and orders.dtype.kind in 'iu', 'Order shape')
    require(mass.shape == (len(anchors)*8,), 'Number of inequalities')
    certificate = np.zeros(d, dtype=np.longdouble)
    for it, point in enumerate(anchors):
        u = probabilities(point)
        for side, (matrix, counts, winners) in enumerate(pair):
            indices = orders[it, side]
            require(np.array_equal(np.sort(indices), np.arange(size)), 'Repeated or missing index')
            # Evaluate the affine function using its intercept and gradient
            # separately. Use the complete ordering, even for zero-mass rows.
            gradient = np.einsum('ijk,k->ij', matrix, u)
            constant = np.einsum('ij,j->i', gradient, u)
            freq = counts[indices]
            error = freq @ constant - winners[indices]
            require(np.max(np.diff(error)) < 1.e-11, 'Wrong subset')
            intercept = freq @ constant + winners[indices] + 1.e-8
            plane = (freq @ gradient)*2 - intercept[:,None]
            for j in range(4):
                multiplier = mass[8*it+4*side+j]
                if not multiplier:
                    continue
                end = size >> j
                require(end > limit, 'Empty retained set')
                # Sort within columns instead of relying on the search's
                # partition cut. Drop up to k strictly positive contributions.
                ordered = np.sort(plane[:end], axis=0)
                kept = np.sum(ordered[:-limit], axis=0, dtype=np.longdouble)
                kept += np.minimum(ordered[-limit:], 0.).sum(axis=0, dtype=np.longdouble)
                certificate += multiplier * kept/end
    slack = float(certificate.min())
    require(abs(slack-cert['slack']) < 1.e-10, 'Signed bound mismatch')
    excluded = slack > 1.e-7
    require(excluded == cert['excluded'], 'Decision mismatch')
    return dict(excluded=excluded, slack=slack, weakest_coordinate=int(certificate.argmin()),
                positive_mass=int(np.count_nonzero(mass)), rows=len(mass))


def load_panels(study, pin, artifact):
    folder, record = load(study, pin)
    if study == 916:
        previous, earlier = load(914, OLD)
        index = {x:i for i,x in enumerate(record['labels'])}
        before = [index[k] for k in earlier['labels']]
        require(record['methods'][:120] == earlier['methods'], 'Changed 914 basis')
    panels, residuals = [], []
    for i, site in enumerate(SITES):
        loss = np.load(checked(folder/(site+'.npy'), record['files'][site]))
        require(loss.shape == (PEOPLE[i], len(record['labels'])), 'Dimensional mismatch')
        if study == 916:
            prior = np.load(checked(previous/(site+'.npy'), earlier['files'][site]))
            require(abs(loss[:, before]-prior).max() < 2.e-13, 'Changed historical scores')
        mean = loss.mean(axis=0)
        winner = int(mean.argmin())
        scale = mean[winner]
        omitted = (loss.sum(0)-loss).argmin(axis=1)
        stats = artifact['panels'][site]
        require(stats['winner'] == record['labels'][winner] and stats['scale'] == scale and scale > 0.
                and stats['people'] == len(loss) and stats['winner_changes'] == int((omitted != winner).sum()),
                'Wrong winner information')
        matrix = reconstruct(loss, len(record['methods'])) / scale
        residuals.append(check_psd(matrix))
        panels.append((loss, matrix, scale))
    return panels, record, max(residuals)


def repeat(panel, slot, score, site_index):
    loss, matrix, scale = panel
    n, size = len(loss), slot['size']
    member = matrix.shape[-1]-1
    generator = np.random.default_rng([866,site_index,size])
    draws = generator.multinomial(n, [1./n]*n, size)
    minimum = np.empty(size)
    observed = np.empty(size)
    for start in range(0, size, 256):
        sl = slice(start,start+256)
        totals = draws[sl].astype(float) @ loss
        minimum[sl] = totals.min(axis=1)/n
        best = np.minimum(totals[:, :member].min(1), totals[:, member+1:].min(1))
        observed[sl] = (best-totals[:,member])/n
    x = np.sort(observed)
    h = (size-1)/240.
    low = x[int(h)] + (h-int(h))*(x[int(h)+1]-x[int(h)])
    require(abs(low-score['limits'][str(size)]['family'][0]) < 1.e-12, 'Wrong sample distribution')
    return matrix, draws/n, minimum/scale


def run(study, pin, proof_pin):
    folder = ROOT/str(study)
    artifact = json.loads(checked(folder/'certificates.json', proof_pin).read_bytes())
    require(artifact['scores'] == pin and artifact['study'] == 917 and artifact['field'] == study
            and artifact['plan'] == PLAN and artifact['pad'] == 1.e-8 and artifact['safety'] == 1.e-7
            and artifact['program'] == sha(Path('scripts/systems_cd4_certify.py')), 'Wrong proof')
    panels, record, residual = load_panels(study, pin, artifact)
    require(artifact['basis'] == len(record['methods']) and artifact['rivals'] == len(record['labels']),
            'Wrong field sizes')
    review = []
    schedule = [(i,b) for b in (16384,65536) for i in (0,2,4)]
    for slot,(i,size) in zip(artifact['certificates'], schedule, strict=True):
        sites = SITES[i:i+2]
        require(slot['size'] == size and slot['sites'] == sites and
                slot['failures'] == {16384:69,65536:274}[size], 'Missing comparison')
        orders = np.load(checked(folder/f'{i}_{size}.npy', slot['order_hash']))
        pair = [repeat(panels[t], slot, record['sites'][SITES[t]]['full'], t) for t in (i,i+1)]
        verified = validate(pair, slot, orders)
        review.append(dict(sites=sites, size=size, **verified))
        print(study, size, sites, verified, flush=True)
    evidence = dict(study=917, field=study, scores=pin, proof=proof_pin, verifier=sha(Path(__file__)),
                    max_shifted_residual=residual, checks=review)
    print(write(folder/'verified.json', evidence), flush=True)


if __name__ == '__main__':
    run(int(sys.argv[1]), sys.argv[2], sys.argv[3])
