"""Taper lower-priority H1 responses and preserve the sampled training-cell population."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from competitive_crispri import dump, load

FLOORS = {'strong': 0.10, 'middle': 0.40, 'mild': 0.70, 'weak': 0.90, 'abundant': 0.40, 'uniform': 0.70}


def taper(means, control, priorities, rule):
    if means.shape != priorities.shape or means.shape[-1] != len(control):
        raise ValueError('Mean-expression and DE priority axes differ')
    floor = FLOORS[rule]
    fraction = floor
    if rule != 'uniform':
        # Equal training priorities imply equal retention; a constant row has midrank support.
        rank = (rankdata(priorities, axis=-1) - 1) / (len(control) - 1)
        evidence = rank**2
        if rule == 'abundant':
            typical = np.median(control[control > 0])
            evidence = np.maximum(evidence, control / (control + typical))
        fraction = floor + (1 - floor) * evidence
    return (control + fraction * (means - control)).astype(np.float32)


def select_rule(summary, rules=FLOORS):
    original = summary['old']
    eligible = [
        k
        for k in rules
        if k in summary
        and summary[k]['precision'] > original['precision']
        and summary[k]['aggregate'] >= original['aggregate']
    ]
    return (
        min(
            eligible,
            key=lambda k: (-summary[k]['aggregate'], -summary[k]['precision'], summary[k]['mae'], k),
        )
        if eligible
        else None
    )


def freeze(joint, joint_seal, kernel, kernel_seal, output, receipt, spec):
    from competitive_arc_reference import digest

    if digest(joint) != load(joint_seal)['sha256']:
        raise ValueError('Changed signed25 forecast bank')
    registered = load(kernel_seal)
    with np.load(joint) as parent, np.load(kernel) as model:
        genes = parent['genes']
        if not np.array_equal(genes, model['genes']):
            raise ValueError('Input gene names differ')
        # Promote to float64 for interpolation, then round once to the physical float32 means.
        control = parent['control'].astype(float)
        payload = {'genes': genes, 'control': control}
        for split in ('validation', 'test'):
            key = split + '_rank_kernel'
            priority = model[key]
            if sha256(priority.tobytes()).hexdigest() != registered['arrays'][key]:
                raise ValueError('Changed training-fitted priorities')
            if not np.array_equal(parent[split + '_targets'], model[split + '_targets']):
                raise ValueError('Input target axes differ')
            for kind in ('targets', 'counts'):
                payload[split + '_' + kind] = parent[split + '_' + kind]
            for name in FLOORS:
                payload[split + '_' + name] = taper(
                    parent[split + '_signed25'].astype(float), control, priority, name
                )
    np.savez_compressed(output, **payload)
    dump(
        receipt,
        dict(
            sha256=digest(output),
            joint_sha256=digest(joint),
            kernel_sha256=digest(kernel),
            plan_sha256=digest(spec),
            fixed_methods=[k + '_empirical' for k in FLOORS],
        ),
    )


def render(split, bank, seal, ranges, output, decision=None):
    from competitive_population_render import simulate

    source = load(seal)
    if split == 'test':
        if not decision or load(decision)['means_sha256'] != source['sha256']:
            raise ValueError('Missing validation selection for these forecasts')
        selected = load(decision)['selected']
        if selected not in FLOORS:
            raise ValueError('Validation retained the prior model')
        source['fixed_methods'] = [selected + '_empirical']
        seal = output.with_suffix('.methods.json.gz')
        dump(seal, source)
    simulate(bank, seal, split, ranges, output, None)


def named(bank, seal, selection, ranges, target, cells, output, requested=None):
    from competitive_arc_reference import digest
    from competitive_luan_de import OriginalCounts
    from competitive_population_joint import materialize

    frozen = load(seal)
    decision = load(selection)
    if (
        digest(bank) != frozen['sha256']
        or decision['means_sha256'] != frozen['sha256']
        or decision['selected'] not in FLOORS
    ):
        raise ValueError('The predeclared validation gate has no eligible forecast for these inputs')
    with np.load(bank) as profiles:
        genes = profiles['genes'].tolist()
        split = next((s for s in ('validation', 'test') if target in profiles[s + '_targets']), None)
        if split is None:
            raise ValueError('Target is outside the frozen H1 intervention panels')
        row = profiles[split + '_targets'].tolist().index(target)
        controls = OriginalCounts(ranges, 'train', [], genes)
        if not 0 < cells <= len(controls.labels):
            raise ValueError('Cell count exceeds the available original control templates')
        forecast = materialize(
            controls,
            genes,
            target,
            split,
            cells,
            profiles[split + '_' + decision['selected']][row],
            requested,
        )
        np.savez_compressed(output, rule=np.array(decision['selected']), **forecast)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest='stage', required=True)
    for name, fields in [
        ('freeze', ('joint', 'joint_seal', 'kernel', 'kernel_seal', 'output', 'receipt', 'spec')),
        ('render', ('split', 'bank', 'seal', 'ranges', 'output')),
        ('named', ('bank', 'seal', 'selection', 'ranges', 'target', 'cells', 'output')),
    ]:
        child = stages.add_parser(name)
        for field in fields:
            child.add_argument(field, type={'split': str, 'target': str, 'cells': int}.get(field, Path))
        if name == 'render':
            child.add_argument('--decision', type=Path)
        if name == 'named':
            child.add_argument('--gene', action='append', dest='requested')
    args = vars(cli.parse_args())
    {'freeze': freeze, 'render': render, 'named': named}[args.pop('stage')](**args)
