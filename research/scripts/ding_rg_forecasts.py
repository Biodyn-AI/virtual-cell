"""Project previously sealed Hon RNA models onto the Ding primary-cortex guide roster."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from competitive_crispri import dump, load
from competitive_median import file_hash


TARGETS = ('DEAF1', 'MEF2C', 'MEIS2', 'SOX6', 'TCF12', 'ZBTB20')


def project(panel, constant, adaptive, common_gain, targets):
    genes = panel['genes']
    roster = panel['targets'].tolist()
    if len(set(roster)) != len(roster) or set(genes).intersection(roster) or len(set(genes)) != len(genes):
        raise ValueError('Expected unique historical downstream gene and intervention identifiers')
    for source in (constant, adaptive):
        if not np.array_equal(source['genes'], genes) or source['targets'].tolist() != roster:
            raise ValueError('Historical model axes differ')
    rows = [roster.index(t) for t in targets]
    npc = panel['npc'].mean(0, dtype=float)
    common = np.tile(npc.mean(0), (len(rows), 1))
    stem = panel['stem'].mean(0, dtype=float)[rows]
    cm = panel['cm'].mean(0, dtype=float)[rows]
    # The common response is averaged across all 38 historical targets before selecting Ding rows.
    values = {
        'npc_calibrated': constant['npc'].mean(0, dtype=float)[rows],
        'unchanged': np.zeros_like(common),
        'npc_raw': npc[rows],
        'npc_common_raw': common,
        'npc_common_calibrated': common * common_gain,
        'npc_agreement': adaptive['npc'].mean(0, dtype=float)[rows],
        'npc_agreement_common': np.tile(adaptive['npc_common'].mean(0, dtype=float), (len(rows), 1)),
        'stem_raw': stem,
        'cm_raw': cm,
        'other_states_mean': (stem + cm) / 2,
    }
    for method in ('joint', 'liu', 'conditional', 'reliability'):
        values[method] = panel[method][rows]
    predictions = np.stack(list(values.values()))
    if predictions.shape[1:] != (len(targets), len(genes)) or not np.isfinite(predictions).all():
        raise ValueError('Missing or misaligned forecast')
    return dict(genes=genes, targets=np.array(targets), methods=np.array(list(values)), predictions=predictions)


def freeze(derived, receipts, plan, output):
    historical = load(receipts / 'competitive_ucla_forecasts.json')
    with ExitStack() as files:
        banks = {}
        for name, source in historical['sources'].items():
            path = derived / (name + '.npz')
            if file_hash(path) != source['bank_sha256']:
                raise ValueError('Archived Hon input changed: ' + name)
            banks[name] = files.enter_context(np.load(path))
        gain = historical['npc_constant_gains']['common_only_gain']
        bundle = project(banks['panel'], banks['forecasts'], banks['agreement'], gain, TARGETS)
    if len(bundle['genes']) != 18014 or set(bundle['methods']) != set(historical['methods']):
        raise ValueError('Unexpected downstream genes or comparator panel')
    np.savez_compressed(output, **bundle)
    dump(output.with_suffix('.json'), dict(
        sha256=file_hash(output), script_sha256=file_hash(Path(__file__)), plan_sha256=file_hash(plan),
        genes=len(bundle['genes']), targets=list(TARGETS), methods=historical['methods'],
        primary=historical['primary'], axis_order=historical['axis_order'], sources=historical['sources'],
        units=historical['units'], donor_lab=historical['donor_lab'], receiving_treated_cells_used=0,
        receiving_control_cells_used=0, cohort='GSE284197 primary human cortical radial glia D0',
    ))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for field in ('derived', 'receipts', 'plan', 'output'):
        p.add_argument(field, type=Path)
    freeze(**vars(p.parse_args()))
