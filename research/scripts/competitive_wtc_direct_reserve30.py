"""Extend a validated direct RNA detection model using previously excluded source interventions."""

import argparse
from copy import deepcopy
import math
from pathlib import Path

import numpy as np

from competitive_crispri import dump, load
from competitive_median import file_hash
from competitive_wtc_states30 import RETAINED, index
from competitive_wtc_states30_detection import predict

PRIMARY = "target_specific_thinning"


def extend_parameters(prior, names, response, observed):
    if any(t in prior['target_rates'] or t in prior['target_ratios'] for t in names):
        raise ValueError("Reserved identities overlap the original fit")
    response = np.asarray(response)
    y = np.asarray(observed)
    if (
        response.shape != (len(names), len(RETAINED))
        or y.shape != (len(names),)
        or len(set(names)) != len(names)
    ):
        raise ValueError("Invalid reserved iPSC axes")
    if (
        not np.isfinite(response).all()
        or not np.isfinite(y).all()
        or np.any((y < 0) | (y > 1))
        or np.any((response < 0) | (response > 1))
    ):
        raise ValueError("Invalid iPSC detection fractions")
    model = deepcopy(prior)
    fallback = []
    for t, curve, v in zip(names, response, y, strict=True):
        if curve[-1] == 0:
            rate, ratio = prior['retention'], prior['simple_ratio']
            fallback.append(t)
        else:
            rate = RETAINED[int(np.argmin(np.abs(curve - v)))]
            ratio = float(np.clip(v / curve[-1], 0, 1))
        model['target_rates'][t] = rate
        model['target_ratios'][t] = ratio
    return model, fallback


def radius(errors):
    errors = np.asarray(errors, dtype=float)
    if errors.ndim != 1 or not len(errors) or not np.isfinite(errors).all() or np.any(errors < 0):
        raise ValueError("Invalid calibration residuals")
    k = math.ceil(0.9 * (len(errors) + 1))
    # For an insufficient calibration panel the complete [0,1] interval is conservative.
    return 1.0 if k > len(errors) else float(np.partition(errors, k - 1)[k - 1])


def band(values, width):
    return np.maximum(np.asarray(values) - width, 0), np.minimum(np.asarray(values) + width, 1)


def arrays(folder, key):
    path = folder / (key + '.npz')
    receipt = load(path.with_suffix('.json.gz'))
    if file_hash(path) != receipt['sha256']:
        raise ValueError("Changed direct-transcript source " + str(path))
    with np.load(path) as f:
        return f['targets'].tolist(), f['values']


def expand(parent, old_source, old_evaluation, work, plan, supplement):
    prior = load(parent)
    reserved = load(work / 'roster.json.gz')['targets']
    names, curves = arrays(work / 'stem', 'controls')
    source_t, y = arrays(work / 'stem', 'treated')
    if (
        set(names) != set(source_t)
        or not set(names).issubset(reserved)
        or not set(reserved).isdisjoint(prior['targets'])
    ):
        raise ValueError("Source and reserved identity panel differ")
    y = y[index(source_t, names)]
    model, fallback = extend_parameters(prior['model'], names, curves, y)
    labels, old_curves = arrays(old_source, 'controls')
    old_targets, old_y = arrays(old_source, 'treated')
    if set(labels) != set(prior['targets']) or set(old_targets) != set(labels):
        raise ValueError("Earlier trained identities differ")
    all_source = {
        t: dict(control=float(old_curves[i, -1]), treated=float(v))
        for i, (t, v) in enumerate(zip(labels, old_y[index(old_targets, labels)]))
    }
    all_source.update(
        {t: dict(control=float(curves[i, -1]), treated=float(y[i])) for i, t in enumerate(names)}
    )
    model['source_detection'] = all_source
    calibration = {}
    for state, expected_n in [('cm', 57), ('npc', 48)]:
        directory = old_evaluation / state
        targets, measured = arrays(directory, 'treated')
        ref = directory / 'direct.npz'
        if file_hash(ref) != load(ref.with_suffix('.json.gz'))['sha256']:
            raise ValueError("Changed reference prediction")
        with np.load(ref) as f:
            earlier_targets = f['targets'].tolist()
            if len(earlier_targets) != expected_n or set(earlier_targets).intersection(reserved):
                raise ValueError("Calibration and held intervention identities overlap or changed")
            error = np.abs(f[PRIMARY] - measured[index(targets, earlier_targets)])
        calibration[state] = dict(
            radius=radius(error),
            targets=earlier_targets,
            n=expected_n,
            level=0.90,
            earlier_prediction=file_hash(ref),
            earlier_outcome=file_hash(directory / 'treated.npz'),
        )
    dump(
        work / 'expanded.json.gz',
        dict(
            model=model,
            targets=prior['targets'] + names,
            previous=file_hash(parent),
            reserved=names,
            unmeasured_source=[t for t in reserved if t not in names],
            shared_fallback=fallback,
            calibration=calibration,
            source_controls=file_hash(work / 'stem/controls.npz'),
            source_treated=file_hash(work / 'stem/treated.npz'),
            plan=file_hash(plan),
            supplement=file_hash(supplement),
        ),
    )


def freeze(work):
    registered = load(work / 'expanded.json.gz')
    sources = registered['model']['source_detection']
    states = {}
    for state in ('cm', 'npc'):
        directory = work / state
        names, curves = arrays(directory, 'controls')
        names_out = [t for t in names if t in registered['reserved']]
        if not names_out:
            raise ValueError("No eligible measured-source interventions")
        means = predict(names_out, curves[index(names, names_out)], registered['model'])
        src_u = np.array([sources[t]['control'] for t in names_out])
        src_y = np.array([sources[t]['treated'] for t in names_out])
        means['source_treated_fraction'] = src_y
        means['source_absolute_change'] = np.clip(means['unchanged'] + src_y - src_u, 0, 1)
        means['complete_silencing'] = np.zeros_like(src_y)
        lo, hi = band(means[PRIMARY], registered['calibration'][state]['radius'])
        np.savez_compressed(
            directory / 'forecast.npz', targets=names_out, lower90=lo, upper90=hi, **means
        )
        states[state] = dict(
            targets=names_out,
            forecasts=file_hash(directory / 'forecast.npz'),
            controls=file_hash(directory / 'controls.npz'),
            coverage=load(directory / 'controls.json.gz')['coverage'],
        )
    dump(
        work / 'frozen.json.gz',
        dict(
            model=file_hash(work / 'expanded.json.gz'),
            registry=file_hash(work / 'roster.json.gz'),
            plan=registered['plan'],
            supplement=registered['supplement'],
            states=states,
        ),
    )


def score(work, preoutcome, state, out):
    from scipy.stats import beta

    lock = load(preoutcome)
    record = load(work / 'frozen.json.gz')
    directory = work / state
    if lock['forecast_manifest'] != file_hash(work / 'frozen.json.gz') or lock['model'] != file_hash(
        work / 'expanded.json.gz'
    ):
        raise ValueError("External forecast-verification receipt does not match")
    if not set(lock['states']) == {'cm', 'npc'} or any(
        lock['states'][s] != record['states'][s]['forecasts'] for s in ('cm', 'npc')
    ):
        raise ValueError("Both receiving forecasts must be verified before scoring")
    if file_hash(directory / 'forecast.npz') != lock['states'][state]:
        raise ValueError("Changed held-identity forecast")
    fit = load(work / 'expanded.json.gz')
    names, y = arrays(directory, 'treated')
    with np.load(directory / 'forecast.npz') as f:
        targets = f['targets'].tolist()
        if not set(targets).issubset(names):
            raise ValueError("Missing target outcomes")
        if load(directory / 'treated.json.gz')['coverage'] != record['states'][state]['coverage']:
            raise ValueError("Source and outcome eligible cell counts differ")
        y = y[index(names, targets)]
        estimates = {k: f[k] for k in f.files if k not in ('targets', 'lower90', 'upper90')}
        err = {k: np.abs(v - y) for k, v in estimates.items()}
        lo, hi = f['lower90'], f['upper90']
    if len(y) == 1:
        # A single additional alias is a named prediction, not an independent set of interventions.
        dump(
            out,
            dict(
                state=state,
                target=targets[0],
                actual=float(y[0]),
                predictions={k: float(v[0]) for k, v in estimates.items()},
                absolute_errors={k: float(v[0]) for k, v in err.items()},
                bounds=[lo[0], hi[0]],
                covered=bool(lo[0] <= y[0] <= hi[0]),
                forecasts=lock['states'][state],
                prior_manifest=file_hash(preoutcome),
                measured=file_hash(directory / 'treated.npz'),
            ),
        )
        return
    draws = np.random.default_rng(301158).integers(len(y), size=(20000, len(y)))
    summaries = {}
    for method, errors in err.items():
        d = errors - err[PRIMARY]
        summaries[method] = dict(
            mae=errors.mean(),
            gain=d.mean(),
            wins=int((d > 0).sum()),
            ties=int((d == 0).sum()),
            interval=np.quantile(d[draws].mean(axis=1), [0.025, 0.975]).tolist(),
            errors=errors.tolist(),
        )
    covered = (y >= lo) & (y <= hi)
    hits = int(covered.sum())
    n = len(y)
    lower = 0.0 if hits == 0 else float(beta.ppf(0.025, hits, n - hits + 1))
    upper = 1.0 if hits == n else float(beta.ppf(0.975, hits + 1, n - hits))
    best = min((k for k in err if k != PRIMARY), key=lambda k: err[k].mean())
    coverage = dict(
        level=0.9,
        covered=hits,
        n=n,
        proportion=hits / n,
        mean_width=np.mean(hi - lo),
        interval=[lower, upper],
        missed=[t for t, yes in zip(targets, covered, strict=True) if not yes],
        calibration=fit['calibration'][state],
        bounds=np.array([lo, hi]).T.tolist(),
    )
    dump(
        out,
        dict(
            state=state,
            targets=targets,
            candidate=PRIMARY,
            best=best,
            models=summaries,
            bands=coverage,
            truth=y.tolist(),
            forecasts=lock['states'][state],
            prior_manifest=file_hash(preoutcome),
            measured=file_hash(directory / 'treated.npz'),
            paired_bootstrap_draws=len(draws),
        ),
    )
    print(
        state,
        'MAE',
        summaries[PRIMARY]['mae'],
        'vs best',
        best,
        summaries[best]['gain'],
        summaries[best]['interval'],
        'vs unchanged',
        summaries['unchanged']['gain'],
        'coverage',
        hits,
        n,
        flush=True,
    )


def roster(catalogue, parent, out):
    source = load(catalogue)
    earlier = load(parent)
    if set(source['reserved']) & (set(earlier['targets']) | set(source['previous_scored'])):
        raise ValueError("New identities were present in the historical H1-to-WTC or recipient panels")
    dump(out, dict(targets=source['reserved'], registry=file_hash(catalogue)))


def compatibility(parent, extended, old_source, old_evaluation, out):
    old = load(parent)
    new = load(extended)
    names = old['targets']
    for field, value in old['model'].items():
        if field in ('target_rates', 'target_ratios'):
            if any(new['model'][field][t] != value[t] for t in names):
                raise ValueError("Earlier target-specific parameters changed")
        elif new['model'][field] != value:
            raise ValueError("A shared source parameter changed")
    checked = {}
    for state, folder in [
        ('source', old_source),
        ('cm', old_evaluation / 'cm'),
        ('npc', old_evaluation / 'npc'),
    ]:
        labels, curves = arrays(folder, 'controls')
        a = predict(labels, curves, old['model'])
        b = predict(labels, curves, new['model'])
        if not all(np.array_equal(v, b[k]) for k, v in a.items()):
            raise ValueError("An original named detection prediction changed")
        if state != 'source':
            with np.load(folder / 'direct.npz') as reference:
                if labels != reference['targets'].tolist() or not all(
                    np.array_equal(v, reference[k]) for k, v in b.items()
                ):
                    raise ValueError("Previous forecasts differ from the archived recipient forecasts")
        checked[state] = dict(targets=len(labels), methods=len(a), max_absolute_difference=0.0)
    dump(
        out,
        dict(
            original_targets=len(names),
            supported_targets=len(new['targets']),
            historical_shared_parameters='identical',
            original_target_rates_and_ratios='identical',
            earlier_forecasts=checked,
            source_model=file_hash(parent),
            expanded_model=file_hash(extended),
        ),
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='stage', required=True)
    for name, keys in [
        ('roster', ('catalogue', 'parent', 'out')),
        ('compatibility', ('parent', 'extended', 'old_source', 'old_evaluation', 'out')),
        ('expand', ('parent', 'old_source', 'old_evaluation', 'work', 'plan', 'supplement')),
        ('freeze', ('work',)),
        ('score', ('work', 'preoutcome', 'state', 'out')),
    ]:
        child = sub.add_parser(name)
        for k in keys:
            child.add_argument(k, type=str if k == 'state' else Path)
    args = vars(p.parse_args())
    {
        'roster': roster,
        'compatibility': compatibility,
        'expand': expand,
        'freeze': freeze,
        'score': score,
    }[args.pop('stage')](**args)
