"""Reproduce the 214 and 218 competitors on one verified calibration packet.

The issuer verifies the packet, public forecasts and CytoVI against their file
hashes and query IDs. No roster or outcome is needed by these functions.
"""
import json

from scripts import repeat_reduced_issue as reduced
from scripts import repeat_short_controls as controls
from scripts import repeat_short_issue as short
from scripts import repeat_sparse_issue as sparse


METHODS = {
    'full': [*sparse.CONVENTIONAL, *controls.HISTORICAL, *controls.COMPACT,
             'stable_observed', 'stable_distilled', 'spectrum_observed', 'spectrum_distilled',
             'observed', 'distilled', 'stable_mean', 'spectrum_mean', 'student', 'starting',
             'stable_continued', 'stable_contextual', 'spectrum_continued', 'spectrum_contextual',
             'continued', 'contextual', 'sparse', 'refit', 'continued_refit', 'pooled'],
    'short': reduced.METHODS,
}


def load(weights, training, development, budget):
    """Load the historical models and fit the seven-study forest once per budget."""
    if (sparse.INPUTS, sparse.TARGETS) != (reduced.INPUTS, reduced.TARGETS):
        raise ValueError('Different input or target marker order')
    if budget == 'full':
        model = sparse.load_state(weights, protocol=214)
        expected = [*sparse.CONVENTIONAL, *controls.HISTORICAL, *model[1]['methods']]
        sparse.check_names(expected, protocol=214)
        if expected != METHODS['full']:
            raise ValueError('Changed pooled forecast order')
        state = dict(model=model)
    elif budget == 'short':
        reduced.check_names(METHODS['short'])
        state = dict(model=short.load_state(weights), compact=controls.networks.load(weights)[0],
                     fit=json.loads((weights / 'reduced.json').read_bytes()))
    else:
        raise ValueError('Expected full or short reference budget')
    state.update(budget=budget, history=controls.baselines.historical_profiles(development),
                 trees=controls.forest.fit(training))
    return state


def predict(state, sample, public, cytovi, budget):
    """Use only the supplied reference budget and the 768 visible query rows."""
    if budget not in METHODS or budget != state['budget'] or set(public) != set(controls.PUBLIC):
        raise ValueError('Wrong budget or public forecast inventory')
    n = 128 if budget == 'full' else 16
    if (set(sample) != {'x', 'y', 'query', 'ids', 'reference_ids'} or sample['ids'].shape != (768,)
            or sample['reference_ids'].shape != (n,) or len(set(sample['ids']) | set(sample['reference_ids'])) != n + 768
            or len(sample['query']) != 768):
        raise ValueError('Unexpected packet fields or overlapping cells')
    sparse.arrays(sample, references=n)
    if not sample['x'].any(1).all() or not sample['query'].any(1).all():
        raise ValueError('Ineligible reference or query')
    history, trees = state['history'], state['trees']
    if budget == 'full':
        field = controls.checked(controls.baselines.predict(history, sample['x'], sample['y'], sample['query']),
                                 controls.TRADITIONAL)
        field.update(controls.checked(public, controls.PUBLIC))
        field['cytovi'] = cytovi
        field.update(controls.forest.predict(trees, sample))
        field.update(sparse.personalized(state['model'], sample, protocol=214))
    else:
        neural, learned = short.personalized(state['model'], sample)
        field = controls.assemble(controls.traditional(history, sample), public, cytovi,
                                  controls.historical(trees, sample), controls.compact(state['compact'], sample), neural)
        field.update(learned)
        field.update(reduced.adapt(sample, field, state['fit']))
    if list(field) != METHODS[budget]:
        raise ValueError('Unexpected competitor order')
    return controls.checked(field, METHODS[budget])
