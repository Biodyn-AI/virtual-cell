"""Reissue earlier registered mixtures, adaptive weights and reference-guided marker omissions."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts import repeat_adaptive_panel as adaptive
from scripts import repeat_external_controls as controls
from scripts import repeat_marker_omission as omission
from scripts.repeat_panel_holdout import digest
from scripts.repeat_short_controls import checked
from scripts.repeat_sparse_evaluate import arrays


SPEC_SHA = 'ff898afa684ef60fb60a71bdbef21587338e3145bc63389dee98d1253d8de355'
OMISSIONS = ['without_' + k for k in omission.INPUTS]
METHODS = {'full': ['mean213', 'minimax213', 'mean214', 'minimax214', *adaptive.COLUMNS,
                    *OMISSIONS, 'selected', 'updated'],
           'short': ['mean215', 'minimax215']}


def specification():
    """Export the two registered deployment fits without participant records."""
    def read(name, registration):
        path = Path(f'results/repeat_{name}_fit.json')
        record = json.loads(Path(f'results/repeat_{registration}.json').read_bytes())
        if digest(path) != record['outputs_sha256'][str(path)]:
            raise ValueError('Historical coefficients changed')
        return json.loads(path.read_bytes())

    weights = read('minimax', 'minimax_recovery')
    model = read('adaptive', 'adaptive_registration')
    mixtures = {k: dict(names=v['names'], mean=v['deploy']['mean'], minimax=v['deploy']['minimax'])
                for k, v in weights.items()}
    return dict(mixtures=mixtures, adaptive=dict(experts=model['experts'], fits=model['fits']))


def predict(controls_state, sample, full_field, spec):
    """Use only the original full or short controls on one aligned packet."""
    budget = controls_state['budget']
    encoded = json.dumps(spec, sort_keys=True, separators=(',', ':'), allow_nan=False)
    if budget not in METHODS or sha256(encoded.encode()).hexdigest() != SPEC_SHA:
        raise ValueError('Wrong budget or deployment coefficients')
    n = 128 if budget == 'full' else 16
    if (set(sample) != {'x', 'y', 'query', 'ids', 'reference_ids'} or sample['ids'].shape != (768,)
            or sample['reference_ids'].shape != (n,) or sample['query'].shape != (768, 7)
            or len(set(sample['ids']) | set(sample['reference_ids'])) != n + 768):
        raise ValueError('Require disjoint calibration and query cells')
    arrays(sample, references=n)
    field = checked(full_field, controls.METHODS[budget])
    extra = {}
    for family in (('213', '214') if budget == 'full' else ('215',)):
        fit = spec['mixtures'][family]
        bank = np.stack([field[k] for k in fit['names']])
        for method in ('mean', 'minimax'):
            # The prior score calculation used real-valued mixture weights.
            # Accumulate in double precision before the common float32 storage step.
            extra[method + family] = np.einsum('k,knmg->nmg', np.asarray(fit[method]), bank)
    if budget == 'full':
        experts = {k: field[k] for k in adaptive.EXPERTS}
        extra.update(adaptive.predict(sample['x'], sample['y'], sample['query'], experts, spec['adaptive']))
        students = list(controls_state['model'][0][0][1].values())
        full, reduced, selected, _ = omission.issue(students, sample)
        if not np.allclose(full, field['student'], atol=2e-7, rtol=0.):
            raise ValueError('Different starting student forecasts')
        extra.update(zip(OMISSIONS, reduced, strict=True))
        extra['selected'] = selected
        extra['updated'] = omission.update(field['sparse'], full, selected)
    return checked(extra, METHODS[budget])
