"""Add 22 historical distributions to a full 128-reference control bank.

Write prepare() digests to a roster beside paired/. Run repeat_panel_crossfit
in the archived offline Kumo engine, then call read_local() and predict() in
the ordinary environment. No query outcomes or other participants are inputs.
"""
from hashlib import sha256
import json

import numpy as np

from scripts import repeat_channel_evaluate as channel
from scripts import repeat_external_controls as controls
from scripts import repeat_panel_probability as probability
from scripts import repeat_panel_risk as risk
from scripts import repeat_panel_validation as validation
from scripts.repeat_adaptive_panel import EXPERTS
from scripts.repeat_joint_evaluate import report_file
from scripts.repeat_panel_holdout import digest
from scripts.repeat_short_controls import checked
from scripts.repeat_sparse_evaluate import arrays


RISK = {k: 'risk_' + k if k != 'risk' else k for k in risk.ARMS}
METHODS = [*channel.INDIVIDUALS[len(EXPERTS):], 'channel_conditional', *validation.RULES,
           *probability.ARMS, *RISK.values()]
# Digest of the portable JSON, pinning the four-study deployment fits rather than any site omission.
SPEC_SHA = '0c64b5035da6c0875d1e03f23c598801bea0d5ae6bc639cb66ef1bad4ffc65a0'


def specification():
    """Extract only coefficients and model hashes once from the completed historical reports."""
    earlier, risk_sha = report_file('panel_risk', 'panel_risk')
    folds, validation_sha = report_file('panel_validation', 'panel_validation')
    fit, _ = report_file('panel_probability', 'panel_probability')
    if (fit['panel_validation'] != validation_sha or fit['channel'] != folds['channel']
            or fit['panel_risk'] != risk_sha or folds['panel_risk'] != risk_sha
            or not earlier['students'].items() <= folds['prior_weights'].items()):
        raise ValueError('Different historical calibrations')
    return dict(hashes=folds['hashes'], prior_weights=folds['prior_weights'], terms=fit['terms'],
                deploy=fit['deploy'], risk=earlier['deploy'])


def load(controls_state, channel_folder, spec):
    """Reuse the 214 students and load both channel checkpoints once."""
    encoded = json.dumps(spec, sort_keys=True, separators=(',', ':'), allow_nan=False)
    if controls_state['budget'] != 'full' or sha256(encoded.encode()).hexdigest() != SPEC_SHA:
        raise ValueError('Require the full reference budget and the fixed deployment parameters')
    original, prior = controls_state['model']
    models, hashes = channel.load(channel_folder)
    if hashes != spec['hashes'] or prior['hashes'] != spec['prior_weights']:
        raise ValueError('Historical checkpoint mismatch')
    # JSON key sorting in a portable manifest must not change accumulation order.
    deploy = {arm: {k: values[k] for k in spec['terms'] if k in values} for arm, values in spec['deploy'].items()}
    return dict(students=list(original[0][1].values()), models=models, deploy=deploy,
                risk=spec['risk'], terms=spec['terms'])


def _check(sample):
    if (set(sample) != {'x', 'y', 'query', 'ids', 'reference_ids'} or sample['ids'].shape != (768,)
            or sample['reference_ids'].shape != (128,) or sample['query'].shape != (768, 7)
            or len(set(sample['ids']) | set(sample['reference_ids'])) != 896
            or not sample['x'].any(1).all() or not sample['query'].any(1).all()):
        raise ValueError('Expected disjoint eligible reference and query rows')
    arrays(sample, references=128)


def prepare(sample, paired_path):
    """Write only the 128 paired rows for the four 96/32 splits and return the roster digest."""
    _check(sample)
    with paired_path.open('xb') as stream:
        np.savez(stream, x=sample['x'], y=sample['y'], reference_ids=sample['reference_ids'])
    return digest(paired_path)


def _check_local(cdf):
    if (cdf.shape != (128, 6, 64) or cdf.dtype != np.float32
            or not (0 <= cdf.min() <= cdf.max() <= 1 and np.diff(cdf).min() >= -1e-5)):
        raise ValueError('Invalid held reference distributions')


def read_local(sample, paired_path, forecast_path):
    """Match the offline engine output to the staged input and current packet."""
    _check(sample)
    with np.load(paired_path) as paired, np.load(forecast_path) as saved:
        if (set(paired.files) != {'x', 'y', 'reference_ids'} or set(saved.files) != {'cdf', 'source', 'ids'}
                or saved['source'].item() != digest(paired_path)
                or not np.array_equal(saved['ids'], sample['reference_ids'])
                or any(not np.array_equal(paired[k], sample[k]) for k in paired.files)):
            raise ValueError('Reference measurements or identifiers changed')
        cdf = saved['cdf']
    _check_local(cdf)
    return cdf


def predict(state, sample, full_field, local_cdf):
    """Return only the additions, using the previously verified 71 control distributions."""
    _check(sample)
    _check_local(local_cdf)
    full = checked(full_field, controls.METHODS['full'])
    experts = {k: full[k] for k in EXPERTS}
    models, students = state['models'], state['students']
    field = channel.predict(models, sample, experts)
    x, y, query = sample['x'], sample['y'], sample['query']

    held = validation.student_folds(students, x, y)
    shifted = validation.student_folds([net.base for net in models.values()], x, y)
    weights = validation.weights(x, y, query, held, local_cdf)
    other = validation.weights(x, y, query, shifted, local_cdf)['conditional']
    field['channel_conditional'] = validation.blend(field['combined'], full['kumo'], other)
    for k in validation.RULES:
        field[k] = validation.blend(full['continued_refit'], full['kumo'], weights[k])

    sources = {k: field[k] if k in field else full[k] for k in probability.SOURCES}
    base, terms = probability.design(x, y, query, sources, np.stack((shifted, local_cdf)))
    if list(terms) != state['terms']:
        raise ValueError('Probability correction terms changed')
    for k in probability.ARMS:
        field[k] = probability.apply(base, terms, state['deploy'][k])

    # The earlier risk model retains its original eight 112/16 reference folds.
    for k, cdf in risk.predict(sample, experts, students, state['risk']).items():
        field[RISK[k]] = cdf
    return checked({k: field[k] for k in METHODS}, METHODS)
