"""Additional 16-reference predictors for a single participant on the seven-marker panel."""
from hashlib import sha256
import json
from pathlib import Path

from scripts import repeat_capture_evaluate as capture
from scripts import repeat_joint_evaluate as joint
from scripts import repeat_mentor_learning as mentor
from scripts import repeat_neighbor_evaluate as neighbor
from scripts import repeat_short_controls as controls
from scripts import repeat_split_panel as split
from scripts.repeat_external_controls import METHODS as ORIGINAL_METHODS
from scripts.repeat_panel_holdout import digest
from scripts.repeat_split_experts import EXPERTS
from scripts.repeat_split_fit import ARMS


ORIGINAL = ORIGINAL_METHODS['short']
JOINT = [k for k in joint.METHODS if k not in ORIGINAL]
REQUIRED = [k for k in EXPERTS if k in ORIGINAL] + ['reliability']
METHODS = [*JOINT, *ARMS, *('capture_' + k for k in capture.INDIVIDUALS),
           *('neighbor_' + k for k in neighbor.INDIVIDUALS), *mentor.INDIVIDUALS, 'mentor']
# Ten checkpoints and the six-study fit, excluding every omitted-cohort fit.
SPEC_SHA = 'e3b8ea377ead34b85cf9523970db5cf0c19def60da4ce2eae943ff095bd0b7e2'


def specification(mentor_folder=None):
    """Pin released checkpoints and the fit trained on all six historical cohorts.

    An explicit directory permits a development check before mentor's release.
    Production requires its archived results and recovery record.
    """
    path = Path('results/repeat_split_fit.json')
    if digest(path) != joint.report_file('split_transfer', 'split')[0]['spec']:
        raise ValueError('Different split fit')
    spec = json.loads(path.read_bytes())
    hashes = {}
    for label in ('joint', 'capture', 'neighbor'):
        report, _ = joint.report_file(label + '_transfer', label)
        hashes.update(report['hashes'])
    if mentor_folder is None:
        report, _ = joint.report_file('mentor_transfer', 'mentor')
        for key, sha in report['hashes'].items():
            if hashes.setdefault(key, sha) != sha:
                raise ValueError('Conflicting student checkpoints')
    else:
        for mode in mentor.MODES:
            path = Path(mentor_folder) / (mode + '_mentor.pt')
            hashes[path.name] = digest(path)
            if path.with_suffix('.sha256').read_text().split() != [hashes[path.name], path.name]:
                raise ValueError('Changed development student checkpoint')
    return dict(hashes=hashes, split=dict(methods=spec['methods'], fits=spec['fits']))


def load(folder, spec):
    """Load the ten staged checkpoints without opening any historical participants."""
    encoded = json.dumps(spec, sort_keys=True, separators=(',', ':'), allow_nan=False)
    if sha256(encoded.encode()).hexdigest() != SPEC_SHA:
        raise ValueError('Different deployment coefficients or model hashes')
    fit = spec['split']
    if fit['methods'] != list(EXPERTS) or set(fit['fits']) != set(ARMS):
        raise ValueError('Unexpected split competitors')
    models, hashes = joint.load(folder, folder)
    state = dict(joint=models, split=fit)
    for key, module in [('capture', capture), ('neighbor', neighbor), ('mentor', mentor)]:
        state[key], verified = module.load(folder)
        hashes.update(verified)
    if hashes != spec['hashes']:
        raise ValueError('Staged models differ from the historical forecasts')
    return state


def predict(state, sample, full_field):
    """Reuse the original short-panel experts, including reliability in the mentor blend."""
    if set(sample) != {'x', 'y', 'query', 'ids', 'reference_ids'} or not set(REQUIRED) <= full_field.keys():
        raise ValueError('Unexpected packet fields or missing historical expert')
    controls.validate(sample)
    if not sample['x'].any(1).all() or not sample['query'].any(1).all():
        raise ValueError('Ineligible reference or query')
    earlier = controls.checked({k: full_field[k] for k in REQUIRED}, REQUIRED)
    paired = joint.forecasts(state['joint'], sample)
    field = {k: paired[k] for k in JOINT}
    experts = {k: earlier[k] if k in earlier else field[k] for k in EXPERTS}
    field.update(split.predict(sample, experts, state['split']))
    for key, module in [('capture', capture), ('neighbor', neighbor)]:
        estimates = module.predict(state[key], sample)
        field.update({key + '_' + k: v for k, v in estimates.items()})
    field.update(mentor.predict(state['mentor'], sample))
    field['mentor'] = .4 * field['soft'] + .35 * field['hard'] + .25 * earlier['reliability']
    return controls.checked(field, METHODS)
