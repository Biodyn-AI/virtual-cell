"""Offline cross-task score replay. Run the packaged file with a Python containing NumPy."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def axis(expected, found, name):
    """Treat stable IDs and exact order as part of the frozen numerical result."""
    expected, found = np.asarray(expected).astype(str), np.asarray(found).astype(str)
    require(expected.ndim == 1 and len(expected) > 0 and len(set(expected)) == len(expected)
            and all(s.strip() for s in expected) and np.array_equal(expected, found),
            f'Missing, duplicate or reordered {name} axis')


def compare_metric(actual, published, name):
    require(np.isfinite(actual) and abs(actual - published) <= 2e-10, f'Score disagrees for {name}: {actual}, {published}')
    return float(actual)


def donor_mae(prediction, truth, scale):
    require(prediction.shape == truth.shape and truth.ndim == 2 and np.isfinite(prediction).all()
            and np.isfinite(truth).any(axis=1).all() and len(scale) == truth.shape[1]
            and np.all(np.isfinite(scale) & (scale > 0)), 'Unmatched assay coverage or invalid scaling')
    return np.nanmean(np.abs(prediction - truth) / scale, axis=1).mean()


def trace_error(prediction, actual, groups, widths):
    require(prediction.shape == actual.shape and actual.shape == (len(groups), sum(widths))
            and np.isfinite(prediction).all() and np.isfinite(actual).all(), 'Inconsistent tracer dimensions')
    bounds = np.r_[0, np.cumsum(widths)]
    block_loss = [np.abs(prediction[:, a:b] - actual[:, a:b]).sum(axis=1) / 2
                  for a, b in zip(bounds, bounds[1:])]
    line_loss = np.mean(block_loss, axis=0)
    return np.mean([line_loss[np.asarray(groups) == group].mean() for group in np.unique(groups)])


class Review:
    def __init__(self, path):
        self.zip = zipfile.ZipFile(path)
        self.files = self.json('manifest.json')
        require(len(self.zip.namelist()) == len(set(self.zip.namelist()))
                and set(self.files) == set(self.zip.namelist()) - {'manifest.json'}, 'Archive inventory differs')
        for name, digest in self.files.items():
            with self.zip.open(name) as stream:
                checksum = hashlib.sha256()
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    checksum.update(block)
            require(checksum.hexdigest() == digest, f'Checksum failed for {name}')
        self.means = {}

    def text(self, path):
        return self.zip.read(path).decode()

    def json(self, path):
        return json.loads(self.zip.read(path))

    def arrays(self, path):
        with np.load(io.BytesIO(self.zip.read(path)), allow_pickle=False) as arrays:
            return {k: arrays[k] for k in arrays.files}

    def rows(self, path):
        return list(csv.DictReader(self.text(path).splitlines(), delimiter='\t'))

    def record(self, panel, name, actual, published):
        self.means.setdefault(panel, {})[name] = compare_metric(actual, published, panel + '/' + name)


def drug(review, folder):
    historical = review.arrays(folder + '/history.npz')
    inp = review.arrays(folder + '/held_pilots.npz')
    measured = review.arrays(folder + '/held_outcomes.npz')
    estimates = review.arrays(folder + '/predictions.npz')
    scores = review.json(folder + '/scores.json')
    cohort = review.json(folder + '/cohort.json')
    seal = review.json(folder + '/forecast_seal.json')
    for key, name in [('pilots_sha256', 'held_pilots'), ('history_sha256', 'history'), ('forecasts_sha256', 'predictions')]:
        require(seal[key] == review.files[folder + '/' + name + '.npz'], 'Drug seal disagrees with ' + name)
    require(scores['outcomes_sha256'] == review.files[folder + '/held_outcomes.npz'], 'Drug outcome digest differs')
    axis(inp['patients'], measured['patients'], 'receiving drug patient')
    axis(inp['targets'], measured['targets'], 'receiving GDSC compound')
    axis(inp['targets'], historical['targets'], 'GDSC training compound')
    axis(inp['pilots'], historical['pilots'], 'CTRP training compound')
    require(set(cohort['targets']) == set(map(str, inp['targets'])) and
            set(inp['patients']).isdisjoint(historical['patients']), 'Drug target roster or split changed')
    require(inp['X'].shape == (len(inp['patients']), len(inp['pilots']))
            and measured['Y'].shape == (len(inp['patients']), len(inp['targets']))
            and set(estimates) == set(scores['scores']), 'Drug array axes disagree')
    for name, prediction in estimates.items():
        review.record(folder, name, donor_mae(prediction, measured['Y'], np.ones(len(inp['targets']))),
                      scores['scores'][name]['mae'])
    return historical, inp, measured['Y']


def protein(review):
    d = 'protein/'
    history, held = review.arrays(d + 'training_inputs.npz'), review.arrays(d + 'withheld_measurements.npz')
    forecasts, scores = review.arrays(d + 'forecasts.npz'), review.json(d + 'scores.json')
    rows = review.rows(d + 'cohort.tsv')
    for split, prefix in [('train', ''), ('held', 'test_')]:
        subset = [r for r in rows if r['group'] == split]
        axis([r['PatientID'] for r in subset], history[prefix + 'groups'], split + ' protein patient')
        require(np.array_equal([r['Batch'] for r in subset], history[prefix + 'batches']), 'Multiplex batches disagree')
    require(set(history['groups']).isdisjoint(history['test_groups'])
            and set(history['batches']).isdisjoint(history['test_batches']), 'Protein split overlaps')
    for key, filename in [('landmarks','landmark_accessions.txt'), ('targets','target_accessions.txt')]:
        axis(history[key], review.text(d + filename).splitlines(), 'UniProt ' + key)
    require(set(history['landmarks']).isdisjoint(history['targets']) and
            held['y'].shape == (len(history['test_groups']), len(history['targets'])), 'Protein axes or overlap')
    seal = review.json(d + 'forecast_seal.json')
    for name in ('training_inputs.npz', 'forecasts.npz', 'withheld_measurements.npz'):
        require(seal[name] == review.files[d + name], 'Protein seal disagrees with ' + name)
    require(set(scores['methods']) == set(forecasts), 'Protein comparison bank differs')
    scale = np.nanstd(history['y'], axis=0)
    for name, prediction in forecasts.items():
        review.record('protein', name, donor_mae(prediction, held['y'], scale), scores['methods'][name]['standardized_mae'])
        review.record('protein_raw', name, donor_mae(prediction, held['y'], np.ones(len(scale))),
                      scores['methods'][name]['raw_mae'])
    return history, held['y']


def metabolic(review, folder, tracer, widths):
    d = folder + '/' + tracer
    inp, forecasts, observed = [review.arrays(d + '_' + k + '.npz') for k in ('inputs', 'predictions', 'evaluation')]
    seal = review.json(folder + '/forecast_receipt.json')[tracer]
    for key, role in [('input_sha256', 'inputs'), ('predictions_sha256', 'predictions')]:
        require(seal[key] == review.files[d + '_' + role + '.npz'], 'Isotope seal changed')
    axis(inp['names'], forecasts['names'], 'forecast isotope line')
    require(np.array_equal(inp['held_groups'], forecasts['groups']) and
            set(inp['groups']).isdisjoint(inp['held_groups']), 'Isotope family assignment changed')
    selected = np.isin(forecasts['names'], observed['names'])
    axis(forecasts['names'][selected], observed['names'], 'scored isotope line')
    require(np.array_equal(forecasts['groups'][selected], observed['groups']), 'Isotope receiving families disagree')
    scores = review.json(folder + '/scores.json')[tracer]['mean_total_variation']
    for name, expected in scores.items():
        require(np.array_equal(forecasts[name][selected], observed[name]), 'Isotope scored predictions differ')
        review.record(d, name, trace_error(observed[name], observed['truth'], observed['groups'], widths), expected)


def timecourse(review):
    main = review.json('time/multitask_time_scores.json')['panels']
    extra = review.json('time/multitask_time_quiescence_scores.json')['panels']
    for study in ('cornwell', 'retinal', 'mammary', 'paul'):
        d = 'time/' + study
        p, y, x = [review.arrays(d + '_' + k + '.npz') for k in ('forecasts', 'outcomes', 'pilots')]
        printed = review.json('time/paul_seal.json')['sha256'] if study == 'paul' else review.json(
            'time/forecast_seal.json')['forecasts_sha256'][study + '_forecasts.npz']
        require(printed == review.files[d + '_forecasts.npz'], 'CDK2 seal changed')
        keys = lambda a: [str(g) + '|' + str(i) for g, i in zip(a['groups'], a['ids'])]
        receiving, measured, early = map(keys, (p, y, x))
        axis(sorted(receiving), sorted(measured), 'CDK2 patient-condition pair')
        axis(p['methods'], p['methods'], 'CDK2 method')
        by_measurement = dict(zip(measured, y['y']))
        by_input = dict(zip(early, x['x']))
        observed = np.array([by_measurement[k] for k in receiving])
        require(x['x'].shape[1] == observed.shape[1] == 3 and
                np.array_equal(p['current'], [by_input[k][-1] for k in receiving]), 'Reporter age or anchor differs')
        if study == 'paul':
            ref = review.arrays('time/paul_reference.npz')
            axis(sorted(early), sorted(receiving + keys(ref)), 'Paul reference and receiving membership')
            require(set(receiving).isdisjoint(keys(ref)), 'Paul calibration overlap')
        else:
            axis(early, receiving, 'CDK2 forecast input')
        for group in np.unique(p['groups']) if study in ('cornwell', 'paul') else (None,):
            panel = study if group is None else study + '_' + group
            mask = np.isfinite(observed).all(axis=1)
            if group is not None:
                mask &= p['groups'] == group
            budgets = extra[group] if study == 'paul' else {'': main[panel]}
            for budget, stats in budgets.items():
                target = panel + ('/' + budget if budget else '')
                require(int(mask.sum()) == stats['complete'], 'Complete CDK2 cohort size changed')
                for name, report in stats['methods'].items():
                    value = p['forecasts'][list(p['methods']).index(name), mask]
                    review.record(target, name, donor_mae(value, observed[mask], np.ones(3)), report['mae'])


def tracer_transfer(review, tracer):
    d = 'tracer/' + tracer
    bank = review.arrays(d + '_predictions.npz')
    require(review.json('tracer/seal.json')['predictions'][tracer] == review.files[d + '_predictions.npz'],
            'Tracer transfer forecast digest differs')
    obs = review.arrays('carbon/' + tracer + '_evaluation.npz')
    keep = np.isin(bank['names'], obs['names'])
    axis(bank['names'][keep], obs['names'], 'cross-tracer receiving cell line')
    require(np.array_equal(bank['groups'][keep], obs['groups']), 'Cross-tracer family changed')
    for name, reported in review.json('tracer/scores.json')[tracer]['mean_total_variation'].items():
        value = obs[name[5:]] if name.startswith('same_') else bank[name][keep]
        review.record(d, name, trace_error(value, obs['truth'], obs['groups'], (7, 5, 5)), reported)


def joint(review, previous_protein, previous_drug):
    history, held = previous_protein
    drug_train, drug_test, drug_labels = previous_drug
    inputs, bank = review.arrays('joint/training_inputs.npz'), review.arrays('joint/forecasts.npz')
    info, summaries = review.rows('joint/cohort.tsv'), review.json('joint/scores.json')['arms']
    ordered, axes = review.json('joint/axes.json'), (
        ('protein_pilots', history['landmarks']), ('protein_targets', history['targets']),
        ('drug_pilots', drug_train['pilots']), ('drug_targets', drug_train['targets']))
    for name, original in axes:
        axis(ordered[name], inputs[name], name)
        axis(original, inputs[name], 'original ' + name)
    for name, sha in review.json('joint/seal.json').items():
        if name != 'shared_joint_model.npz':
            require(sha == review.files['joint/' + name], 'Joint seal differs for ' + name)
    axis([r['patients'] for r in info], np.r_[inputs['patients'], inputs['test_patients']], 'joint cohort')
    axis([r['models'] for r in info], np.r_[inputs['models'], inputs['test_models']], 'joint model')
    require(set(inputs['batches']).isdisjoint(inputs['test_batches']), 'Joint plex leakage')
    measured = review.arrays('joint/held_measurements.npz')['y']
    protein_cut = len(inputs['protein_targets'])
    for arm in ('train', 'primary', 'secondary'):
        pids = history['groups'] if arm == 'train' else history['test_groups']
        px = history['x'] if arm == 'train' else history['xtest']
        py = history['y'] if arm == 'train' else held
        drug_hist = arm != 'primary'
        drug_data = drug_train if drug_hist else drug_test
        dy = drug_train['Y'] if drug_hist else drug_labels
        rows = [r for r in info if r['arm'] == arm]
        pr = np.array([int(r['protein_row']) for r in rows])
        dr = np.array([int(r['drug_row']) for r in rows])
        target_ids = [r['patients'] for r in rows]
        axis(target_ids, pids[pr], 'joint protein sample')
        axis(target_ids, drug_data['patients'][dr], 'joint drug sample')
        is_train = arm == 'train'
        mask = np.ones(len(inputs['patients']), bool) if is_train else inputs['arm'] == arm
        q = (inputs['x'] if is_train else inputs['xtest'])[mask]
        y = (inputs['y'] if is_train else measured)[mask]
        require(np.array_equal(q, np.column_stack((px[pr], drug_data['X'][dr])), equal_nan=True)
                and np.array_equal(y, np.column_stack((py[pr], dy[dr])), equal_nan=True),
                'Joint pilot or target measurement differs from independently aligned original assays')
        if is_train:
            continue
        for endpoint, cols in [('drug', slice(protein_cut, None)), ('protein', slice(None, protein_cut))]:
            scale = np.nanstd(inputs['y'][:, cols], axis=0) if endpoint == 'protein' else np.ones(y[:, cols].shape[1])
            for name, expected in summaries[arm]['outcomes'][endpoint]['all_mae'].items():
                modal, model = name.split('/')
                pred = bank['__'.join([modal, endpoint, model])][mask]
                review.record('joint/' + arm + '/' + endpoint, name, donor_mae(pred, y[:, cols], scale), expected)


def reserve(review, original_protein, original_drug):
    inputs = review.arrays('joint_views/training_inputs.npz')
    joint_inputs = review.arrays('joint/training_inputs.npz')
    bank = review.arrays('joint_views/forecasts.npz')
    measured = review.arrays('joint_views/held_measurements.npz')['y']
    joint_labels = review.arrays('joint/held_measurements.npz')['y']
    rows = review.rows('joint_views/reserve.tsv')
    pr, drug_data, drug_y = original_protein[0], original_drug[1], original_drug[2]
    all_scores = review.json('joint_views/scores.json')['arms']
    for name, digest in review.json('joint_views/seal.json').items():
        require(review.files['joint_views/' + name] == digest, 'Reserve seal differs for ' + name)
    for name in ('protein_pilots', 'protein_targets', 'drug_pilots', 'drug_targets', 'patients'):
        axis(joint_inputs[name], inputs[name], 'reserve source ' + name)
    mask = inputs['arm'] == 'reserve'
    axis([r['patient'] for r in rows], inputs['test_patients'][mask], 'reserve patient')
    axp = [int(r['protein_row']) for r in rows]
    axd = [int(r['drug_row']) for r in rows]
    axis(inputs['test_patients'][mask], pr['groups'][axp], 'reserve protein patient')
    axis(inputs['test_models'][mask], drug_data['models'][axd], 'reserve drug model')
    axis(inputs['test_patients'][mask], drug_data['patients'][axd], 'reserve drug patient')
    require(set(inputs['test_patients'][mask]).isdisjoint(set(joint_inputs['patients']) | set(joint_inputs['test_patients'])),
            'Reserve patient overlaps earlier joint cohorts')
    require(np.array_equal(inputs['xtest'][mask], np.column_stack((pr['x'][axp], drug_data['X'][axd])), equal_nan=True)
            and np.array_equal(measured[mask], np.column_stack((pr['y'][axp], drug_y[axd])), equal_nan=True),
            'Reserve value differs from individually mapped original')
    axis(joint_inputs['test_patients'], inputs['test_patients'][~mask], 'previous joint cohorts')
    require(np.array_equal(joint_inputs['xtest'], inputs['xtest'][~mask], equal_nan=True)
            and np.array_equal(joint_labels, measured[~mask], equal_nan=True), 'Earlier joint cohorts changed')
    cut = len(inputs['protein_targets'])
    for arm, summary in all_scores.items():
        subset = inputs['arm'] == arm
        for endpoint, cols in [('drug', slice(cut, None)), ('protein', slice(None, cut))]:
            y = measured[subset, cols]
            scale = np.nanstd(inputs['y'][:, cols], axis=0) if endpoint == 'protein' else np.ones(y.shape[1])
            for name, expected in summary['outcomes'][endpoint]['all_mae'].items():
                prediction = bank[endpoint + '__' + name][subset]
                review.record('joint_views/' + arm + '/' + endpoint, name, donor_mae(prediction, y, scale), expected)


def rerun_models(review):
    """Read trained parameters from delivery archives and re-fire the common model on labeled held inputs."""
    import tarfile
    from vhcell.landmark_transfer import LandmarkTransfer

    checks = {}
    def load_weights(archive, member):
        with tarfile.open(fileobj=io.BytesIO(review.zip.read(archive)), mode='r:gz') as package:
            raw = package.extractfile(member)
            require(raw is not None, 'Missing predictor weights ' + member)
            return LandmarkTransfer.load(io.BytesIO(raw.read()))

    def check(name, prediction, saved):
        require(prediction.shape == saved.shape and np.isfinite(prediction).all(), 'Bad model output ' + name)
        difference = float(np.max(np.abs(prediction.astype(saved.dtype) - saved)))
        tolerance = 2e-6 if saved.dtype.itemsize == 4 else 1e-9
        require(difference <= tolerance, f'Portable model replay exceeds tolerance: {name}, {difference}')
        checks[name] = {'values': int(saved.size), 'max_abs': difference}

    for folder in ('drug', 'drug_replication'):
        weights = load_weights(folder + '/portable_model.tar.gz', 'weights/shared.npz')
        x = review.arrays(folder + '/held_pilots.npz')['X']
        saved = review.arrays(folder + '/predictions.npz')
        check(folder, weights.predict(x), saved['shared_landmark'])
        if folder == 'drug_replication':
            logit = load_weights(folder + '/portable_model.tar.gz', 'weights/shared_logit.npz')
            check('drug_replication_logit', 1 / (1 + np.exp(-logit.predict(x))), saved['shared_logit'])
    x = review.arrays('protein/training_inputs.npz')['xtest']
    protein = load_weights('protein/multitask_protein_predictors.tar.gz', 'shared_model.npz')
    check('protein', protein.predict(x), review.arrays('protein/forecasts.npz')['shared_landmark'])
    joint = load_weights('joint/multitask_joint_predictor.tar.gz', 'shared_joint_model.npz')
    x = review.arrays('joint/training_inputs.npz')['xtest']
    p = review.arrays('joint/forecasts.npz')
    check('joint', joint.predict(x), np.column_stack([p['both__protein__joint_shared'],p['both__drug__joint_shared']]))
    levels = load_weights('time/cdk2_forecast_portable.tar.gz', './cdk2_levels.npz')
    shift = load_weights('time/cdk2_forecast_portable.tar.gz', './cdk2_change.npz')
    for study in ('cornwell', 'retinal', 'mammary'):
        x = review.arrays('time/' + study + '_pilots.npz')['x']
        p = review.arrays('time/' + study + '_forecasts.npz')
        check(study + '_level', levels.predict(x), p['forecasts'][list(p['methods']).index('shared_landmark')])
        check(study + '_change', x[:, -1:] + shift.predict(np.diff(x)), p['forecasts'][list(p['methods']).index('shared_change')])
    metabolic_pack = 'carbon/metabolic_predictors.tar.gz'
    if metabolic_pack in review.files:
        for folder, tracer, prefix, widths in [('carbon','G','glucose-tca',(7,5,5)),('carbon','Q','glutamine-tca',(7,5,5)),
                                                ('amino','G','glucose-amino',(4,3))]:
            x = review.arrays(folder + '/' + tracer + '_inputs.npz')['q']
            saved = review.arrays(folder + '/' + tracer + '_predictions.npz')
            for label, method in [('shared', 'shared_landmark'), ('shared-change', 'shared_change')]:
                model = load_weights(metabolic_pack, 'weights/' + prefix + '_' + label + '.npz')
                absolute = model.predict(x) + (x if method == 'shared_change' else 0)
                projected = []
                for block in np.split(absolute, np.cumsum(widths)[:-1], axis=1):
                    ordered = np.sort(block, axis=1)[:, ::-1]
                    threshold = (np.cumsum(ordered, axis=1) - 1) / np.arange(1, block.shape[1] + 1)
                    last = (ordered > threshold).sum(axis=1) - 1
                    projected.append(np.maximum(0, block - threshold[np.arange(len(block)), last, None]))
                check(prefix + '/' + label, np.column_stack(projected), saved[method])
    views_pack = 'joint_views/multitask_joint_views_predictor.tar.gz'
    if views_pack in review.files:
        import tempfile
        sys.path.insert(0, str(Path(review.zip.filename).resolve()) + '/code/scripts')
        from multitask_joint_views_predict import forecast
        views = review.arrays('joint_views/training_inputs.npz')
        bank = review.arrays('joint_views/forecasts.npz')
        with tempfile.TemporaryDirectory() as work:
            weights = Path(work)
            with tarfile.open(fileobj=io.BytesIO(review.zip.read(views_pack)), mode='r:gz') as package:
                for m in package.getmembers():
                    name = Path(m.name)
                    if m.isfile() and name.parent == Path('.') and name.suffix in ('.npz', '.json'):
                        (weights / name.name).write_bytes(package.extractfile(m).read())
            expected = np.column_stack([bank['protein__adaptive_views'], bank['drug__adaptive_views']])
            check('joint_views_adaptive', forecast(weights, views['xtest']), expected)
    return checks


def replay(path):
    review = Review(path)
    original_drug = drug(review, 'drug')
    replication = drug(review, 'drug_replication')
    require(set(replication[1]['patients']).isdisjoint(set(original_drug[0]['patients']) | set(original_drug[1]['patients'])),
            'Drug replication patient contributed to the original study')
    original_protein = protein(review)
    for tracer in ('G', 'Q'):
        metabolic(review, 'carbon', tracer, (7, 5, 5))
        tracer_transfer(review, tracer)
    metabolic(review, 'amino', 'G', (4, 3))
    timecourse(review)
    joint(review, original_protein, original_drug)
    if 'joint_views/scores.json' in review.files:
        reserve(review, original_protein, original_drug)
    predictions = rerun_models(review)
    return {'prediction_values': sum(v['values'] for v in predictions.values()), 'predictor_checks': predictions,
            'verified_members': len(review.files), 'score_panels': len(review.means),
            'method_means': sum(map(len, review.means.values())), 'scores': review.means}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', nargs='?', default=sys.argv[0], type=Path)
    parser.add_argument('--json', action='store_true', help='Print every reconstructed score')
    args = parser.parse_args()
    report = replay(args.archive)
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print(f"Verified {report['verified_members']} archive members. Recomputed {report['method_means']} "
              f"method averages across {report['score_panels']} panels. Regenerated {report['prediction_values']} predictions.")
