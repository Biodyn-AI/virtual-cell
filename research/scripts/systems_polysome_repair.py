"""Study 850. Limited calibration using released same-fold outcomes."""
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from scripts import systems_polysome_crosscheck as check
from scripts import systems_polysome_evaluation as scoring
from scripts import systems_polysome_forecast as prior
from scripts.systems_serum_reader import BASE, REPO, receipt, require

PLAN = '4c120b83e67bdeccc716c0c45fa4e57c5f6688e6f0b39392baa1a6c882dff0cc'
SUMMARY = '0edb531919d25e1738750f5129f1a8f647ffd355d62807129acf8125c87e672a'
SOURCE = BASE / '2026-12-19-systems-polysome-external'
EXTRA = ['panel_components', 'panel_squared', 'panel_input', 'panel_old', 'panel_ridge',
         'panel_boost', 'panel_selection']
LABELS = prior.LABELS + EXTRA
NOM = len(prior.LABELS)


def roster():
    spec = [(i,i,1.) for i in range(len(LABELS))]
    spec.extend((i,j,a) for i in range(len(LABELS)) for j in range(i+1, len(LABELS))
                for a in (.25, .5, .75))
    names = scoring.prior.studies.roster(LABELS) + ['reference']
    fields = dict(all=[k for k in range(len(spec)) if k != NOM],
                  separate=[k for k,(i,j,_) in enumerate(spec) if NOM not in (i,j)],
                  calibrated=[k for k,(i,_,_) in enumerate(spec) if i > NOM],
                  prior=[k for k,(_,j,_) in enumerate(spec) if j < NOM])
    fields.update({v:[i] for i,v in enumerate(LABELS) if i != NOM})
    fields['reference'] = [len(spec)]
    return names, spec, {key:np.asarray(indices, dtype=int) for key, indices in fields.items()}


def controls(groups):
    require(set(groups) == set(range(4)) and min(np.bincount(groups)) > 128, 'Insufficient controls')
    rng = np.random.default_rng(850)
    mask = np.zeros(len(groups), dtype=bool)
    for k in range(4):
        mask[rng.choice(np.flatnonzero(groups == k), size=128, replace=False)] = True
    return mask


def calibrate(x, y, query, square=False):
    """Estimate a departure from the first coordinate in target RMS units."""
    scale = max(.02, np.sqrt(np.mean(y*y)))
    norm = np.maximum(.02, np.sqrt(np.mean(x*x, axis=0)))
    z = np.column_stack((x/norm, np.ones(len(x))))
    residual = (y-x[:, 0]) / scale

    def objective(w):
        delta = z @ w - residual
        values = delta**2 if square else np.hypot(delta, .05)
        slope = 2*delta if square else delta/values
        penalty = .015 * np.dot(w[:-1], w[:-1])
        grad = z.T @ slope / len(delta)
        grad[:-1] += .03 * w[:-1]
        return values.mean()+penalty, grad

    fit = minimize(objective, np.zeros(z.shape[1]), method='L-BFGS-B', jac=True,
                   options={'ftol':1.e-13,'gtol':1.e-9})
    require(fit.success or np.max(abs(fit.jac)) < 1.e-6, 'Failed component regression')
    return query[:, 0] + scale*((query/norm) @ fit.x[:-1] + fit.x[-1])


def select(x, y):
    _, spec, fields = roster()
    def loss(k):
        a,b,w = spec[k]
        return np.abs(w*x[:, a] + (1.-w)*x[:, b] - y).mean()
    return min(fields['prior'], key=loss)


def forecast(predictions, targets, groups, anchors):
    names, spec, _ = roster()
    off = LABELS.index('coupling_off')
    one = LABELS.index('coupling_one')
    old = LABELS.index(prior.NOMINEE)
    issued = np.empty((*targets.shape, len(EXTRA)))
    choices = []
    for k in range(4):
        fit, query = (groups == k) & anchors, (groups == k) & ~anchors
        x, z = [predictions[m].reshape(-1, NOM) for m in (fit, query)]
        y = targets[fit].ravel()
        require(fit.sum() == 128 and np.isfinite(y).all(), 'Bad calibration panel')
        left, right = [np.column_stack((a[:, off], a[:, one]-a[:, off])) for a in (x,z)]
        chosen = select(x,y)
        i,j,w = spec[chosen]
        choices.append(names[chosen])
        scale = StandardScaler().fit(x)
        ridge = Ridge(alpha=50.).fit(scale.transform(x), y).predict(scale.transform(z))
        tree = XGBRegressor(n_estimators=80, max_depth=3, learning_rate=.07, reg_lambda=8,
                            objective='reg:absoluteerror', n_jobs=1, random_state=850,
                            tree_method='hist').fit(x, y)
        bank = np.column_stack((calibrate(left,y,right), calibrate(left,y,right,True),
                                calibrate(left[:, :1],y,right[:, :1]),
                                calibrate(x[:, [old]],y,z[:, [old]]), ridge, tree.predict(z),
                                w*z[:, i]+(1-w)*z[:, j]))
        issued[query] = bank.reshape(-1, targets.shape[1], len(EXTRA))
    return np.concatenate((predictions[~anchors],issued[~anchors]),axis=2), choices


def experiment(group, folder):
    require(check.sha(REPO/'docs/repeat_systems_polysome_repair_plan.md') == PLAN, 'Plan changed')
    evidence = receipt(REPO/'results/systems_polysome_external_summary.json', SUMMARY)['checks'][group]
    root, predictions = SOURCE/'acquisition'/group, SOURCE/'forecasts'/group
    check.registration(group, SOURCE/'lock.json', evidence['lock'])
    released = receipt(root/'issued.json', evidence['acquisition'])
    issued = receipt(predictions/'issued.json', evidence['forecasts'])
    require(issued['labels'] == prior.LABELS and issued['acquisition'] == evidence['acquisition']
            and evidence['verified'] is True, 'Forecast identity')
    raw, banks, chrom = check.load_members(group, root, predictions, released, issued)
    groups = check.folds(chrom)
    anchors = controls(groups)
    folder.mkdir()
    panels = {}
    names, spec, fields = roster()
    for site, values in raw.items():
        truth, reference = scoring.outcomes(values, groups, .1)
        masked = np.full_like(truth, np.nan)
        masked[anchors] = truth[anchors]
        bank, chosen = forecast(banks[site,.1], masked, groups, anchors)
        path = folder / (site + '.npy')
        np.save(path, bank, allow_pickle=False)
        np.testing.assert_array_equal(bank, np.load(path, allow_pickle=False))
        order, counts, totals = scoring.totals(bank, truth[~anchors], reference[~anchors],
                                               chrom[~anchors], spec)
        sums = totals.mean(0)
        mae = sums.sum(0)/counts.sum()
        np.testing.assert_allclose(mae[:len(LABELS)], np.abs(bank-truth[~anchors, :, None]).mean((0,1)), atol=1e-12)
        comparisons = scoring.contrasts(names, fields, NOM, order.tolist(), counts, sums, 16384)
        panels[site] = dict(genes=int(counts.sum()), chromosomes=order.tolist(), sizes=counts.tolist(),
                            prediction=check.sha(path), selected=chosen, totals=sums.tolist(),
                            mae=mae.tolist(), comparisons=comparisons)
        print(site, {k:round(comparisons[k]['gain'],2)
                     for k in ('all','prior','calibrated',prior.NOMINEE)}, flush=True)
    note = dict(group=group, plan=PLAN, summary=SUMMARY, labels=LABELS, names=names,
                fields={key:v.tolist() for key,v in fields.items()},
                anchors=np.flatnonzero(anchors).tolist(), panels=panels)
    return scoring.release.save(folder/'scores.json', note)


if __name__ == '__main__':
    print(experiment(sys.argv[1], Path(sys.argv[2])), flush=True)
