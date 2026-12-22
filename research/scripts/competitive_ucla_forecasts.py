"""Freeze external neural-progenitor RNA contrasts from the archived Hon forecast banks."""

import argparse
from pathlib import Path

import numpy as np

from competitive_crispri import dump, load
from competitive_median import file_hash


TARGETS = ('TCF7L2', 'TP53')
PRIMARY = 'npc_calibrated'


def assemble(panel, constant, adaptive, common_gain):
    """Average each archived method over its original directed two-library predictions."""
    targets = panel['targets'].tolist()
    genes = panel['genes']
    if len(set(genes)) != len(genes) or set(genes).intersection(targets):
        raise ValueError('Expected unique downstream RNA symbols')
    if len(set(targets)) != len(targets) or not set(TARGETS).issubset(targets):
        raise ValueError('Historical target axis must contain both requested targets exactly once')
    for bank in (constant, adaptive):
        if not np.array_equal(bank['genes'], genes) or not np.array_equal(bank['targets'], targets):
            raise ValueError('Saved forecast and source axes differ')
    rows = [targets.index(target) for target in TARGETS]
    npc = panel['npc'].mean(0, dtype=float)
    common = np.tile(npc.mean(0), (len(rows), 1))
    stem = panel['stem'].mean(0, dtype=float)[rows]
    cm = panel['cm'].mean(0, dtype=float)[rows]
    # All six saved pairs receive equal weight, so all four historical source libraries contribute.
    forecasts = {
        PRIMARY: constant['npc'].mean(0, dtype=float)[rows],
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
        forecasts[method] = panel[method][rows]
    predictions = np.stack(list(forecasts.values()))
    if predictions.shape[1:] != (len(TARGETS), len(genes)) or not np.isfinite(predictions).all():
        raise ValueError('Non-finite or misaligned RNA predictions')
    return dict(
        genes=genes, targets=np.array(TARGETS), methods=np.array(list(forecasts)), predictions=predictions
    )


def freeze(derived, receipts, output):
    """Verify the three archived numerical banks against their Git-tracked receipts before exporting."""
    sources = {}
    records = {}
    for name in ('panel', 'forecasts', 'agreement'):
        path = receipts / f'competitive_wtc_recurrence30_{name}.json.gz'
        record = load(path)
        digest = file_hash(derived / (name + '.npz'))
        if digest != record['sha256']:
            raise ValueError('Historical bank no longer matches its receipt: ' + name)
        sources[name] = dict(bank_sha256=digest, receipt_sha256=file_hash(path))
        records[name] = record
    if any(records[k]['panel_sha256'] != records['panel']['sha256'] for k in ('forecasts', 'agreement')):
        raise ValueError('Archived predictions were trained and generated from a different panel')
    settings = records['forecasts']['trained']['npc']
    with (
        np.load(derived / 'panel.npz') as panel,
        np.load(derived / 'forecasts.npz') as constant,
        np.load(derived / 'agreement.npz') as adaptive,
    ):
        bundle = assemble(panel, constant, adaptive, settings['common_only_gain'])
    if len(bundle['genes']) != 18014 or len(records['panel']['targets']) != 38:
        raise ValueError('Unexpected archived 38-intervention downstream panel')
    np.savez_compressed(output, **bundle)
    definitions = {
        PRIMARY: 'Mean of six archived Hon NPC fixed-gain matched forecasts; calibration in stem and CM.',
        'unchanged': 'Zero treatment-minus-control change for every intervention and gene.',
        'npc_raw': 'Unshrunk target-matched Hon NPC treatment contrast, equal weight to four libraries.',
        'npc_common_raw': 'Mean Hon NPC response over all 38 source targets and four libraries.',
        'npc_common_calibrated': 'Hon common NPC response times the historical common-only gain.',
        'npc_agreement': 'Mean of six archived agreement-weighted Hon NPC forecasts.',
        'npc_agreement_common': 'Mean of six archived agreement-weighted common-only Hon NPC forecasts.',
        'stem_raw': 'Unshrunk target-matched Hon stem-cell contrast, equal weight to four libraries.',
        'cm_raw': 'Unshrunk target-matched Hon cardiomyocyte contrast, equal weight to four libraries.',
        'other_states_mean': 'Equal average of the target-matched stem and cardiomyocyte forecasts.',
        'joint': 'Previously frozen H1 joint donor forecast.',
        'liu': 'Previously frozen calibrated Liu reference forecast.',
        'conditional': 'Previously frozen conditional-median donor forecast.',
        'reliability': 'Previously frozen stem-cell source reliability forecast.',
    }
    dump(output.with_suffix('.json'), dict(
        sha256=file_hash(output), script_sha256=file_hash(Path(__file__)), sources=sources,
        primary=PRIMARY, targets=list(TARGETS), genes=len(bundle['genes']), methods=definitions,
        axis_order=['methods', 'targets', 'genes'], npc_constant_gains=settings,
        donor_lab='Hon, WTC11', receiving_treated_cells_used=0, receiving_control_cells_used=0,
        downstream_panel='All 18,014 legacy downstream symbols; exclude all UCLA targets in scoring.',
        units='Treated mean minus non-targeting mean of per-cell log1p(53912 * counts / full cell depth).',
    ))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('derived', type=Path, help='directory containing panel.npz, forecasts.npz and agreement.npz')
    parser.add_argument('receipts', type=Path, help='project results directory with original signed-off receipts')
    parser.add_argument('output', type=Path, help='output NPZ; a SHA-256 JSON receipt is written alongside')
    args = parser.parse_args()
    freeze(args.derived, args.receipts, args.output)
