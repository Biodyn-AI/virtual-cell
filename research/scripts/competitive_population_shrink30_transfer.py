"""Apply a validation-qualified H1 taper to public KOLF-supported queries and audit WTC transfer."""

import argparse
from pathlib import Path

import numpy as np

from competitive_crispri import dump, load
from competitive_population_shrink30 import taper


def priority(package, targets, genes):
    from competitive_de_rank_predict import forecast

    source = forecast(package / 'derived/inference.npz', package / 'raw', targets, None)
    if source['priority_model'] != 'kernel' or source['genes'] != genes:
        raise ValueError('Unexpected released DE-priority model or gene order')
    return np.array([source['targets'][t]['DE_priority'] for t in targets], dtype=np.float32)


def rule_from(decision):
    from competitive_arc_reference import digest

    # New queries must use the recorded validation choice that authorized this transfer.
    if digest(decision) != 'd1d7f256e9e84747d6e5c81135ac436388e745cddcddfb1f3fd457abede8ad7b':
        raise ValueError('Unrecognized H1 validation selection')
    return load(decision)['selected']


def generate(package, ranges, decision, target, cells, out, requested=None):
    from tempfile import TemporaryDirectory
    from competitive_de_rank_joint_predict import predict
    from competitive_luan_de import OriginalCounts
    from competitive_population_joint import materialize
    from predict_competitive_cells import configuration

    rule = rule_from(decision)
    with (
        np.load(package / 'derived/inference.npz') as fit,
        np.load(package / 'derived/centered-means.npz') as ref,
    ):
        genes = fit['genes'].tolist()
        if ref['genes'].tolist() != genes:
            raise ValueError('Control axis differs')
        ctrl = ref['control'].astype(float)
        scope = configuration(
            target,
            cells,
            fit['train_targets'].tolist(),
            ref['validation_targets'],
            ref['test_targets'],
            load(package / 'raw/nour_meta.json')['perts'],
        )
    with TemporaryDirectory(dir=out.parent) as temp:
        output = Path(temp) / 'joint.json.gz'
        predict(package, [target], None, output)
        joint = load(output)
        if joint['selected'] != 'signed25' or joint['genes'] != genes:
            raise ValueError('Unexpected parent')
        estimate = np.array(joint['targets'][target]['mean_single_cell_log'])
        corrected = taper(estimate[None, :], ctrl, priority(package, [target], genes), rule)[0]
        controls = OriginalCounts(ranges, 'train', [], genes)
        values = materialize(controls, genes, target, scope, cells, corrected, requested)
        file = Path(temp) / 'cells.npz'
        np.savez_compressed(
            file,
            rule=np.array(rule),
            mean_source=np.array(joint['targets'][target]['source']),
            cell_count_source=np.array('user'),
            **values,
        )
        file.replace(out)


def freeze(package, parent, decision, plan, output, receipt):
    from competitive_arc_reference import digest

    with (
        np.load(parent / 'forecasts.npz') as pred,
        np.load(package / 'derived/centered-means.npz') as ref,
    ):
        targets = pred['targets'].tolist()
        genes = pred['genes'].tolist()
        ctrl = ref['control'].astype(float)
        if (
            genes != ref['genes'].tolist()
            or digest(parent / 'forecasts.npz') != load(parent / 'seal.json.gz')['forecasts']
        ):
            raise ValueError('Wrong WTC-11 forecast bank')
        rule = rule_from(decision)
        expected = taper(pred['joint'] + ctrl, ctrl, priority(package, targets, genes), rule) - ctrl
    np.savez_compressed(output, targets=np.array(targets), genes=np.array(genes), effect=expected)
    dump(
        receipt,
        dict(
            sha256=digest(output),
            parent_sha256=digest(parent / 'forecasts.npz'),
            rule=rule,
            plan_sha256=digest(plan),
            selection_sha256=digest(decision),
        ),
    )


def evaluate(parent, conditional, observed, bank, seal, output):
    from competitive_arc_reference import digest
    from competitive_arc_reference_pds import compare_ranks
    from competitive_luan import index
    from competitive_wtc11_score import compare

    record = load(seal)
    if (
        digest(bank) != record['sha256']
        or digest(parent / 'forecasts.npz') != record['parent_sha256']
        or digest(observed / 'observed.npz') != load(observed / 'observed.json.gz')['observed_sha256']
        or digest(conditional) != 'e5a1021e5309c8350ad560e21992b1f402211ce63a32fc2f86d2894a563a99b0'
    ):
        raise ValueError('Changed WTC-11 input')
    reports = {}
    with (
        np.load(parent / 'forecasts.npz') as original,
        np.load(conditional) as secondary,
        np.load(bank) as candidate,
        np.load(observed / 'observed.npz') as measured,
    ):
        genes = measured['genes'].tolist()
        targets = measured['targets'].tolist()
        for depth in ('h1_depth', 'wtc_depth'):
            reports[depth] = {}
            for group, symbols in (
                ('all', targets),
                ('strict_liu', [t for t in targets if t != 'CTBP1']),
            ):
                forecasts = {}
                for name, source, field in (
                    ('joint', original, 'joint'),
                    ('liu', original, 'liu'),
                    ('conditional', secondary, 'conditional'),
                    ('taper', candidate, 'effect'),
                ):
                    ix = np.ix_(index(source['targets'], symbols), index(source['genes'], genes))
                    forecasts[name] = source[field][ix]
                forecasts['unchanged'] = np.zeros_like(forecasts['joint'])
                scores = compare(measured[depth][index(targets, symbols)], symbols, genes, forecasts)[
                    'scores'
                ]
                primary = scores['taper']
                reports[depth][group] = dict(
                    scores=scores,
                    paired={
                        k: dict(
                            pds=compare_ranks(primary['per_target'], v['per_target']),
                            mae_reduction=compare_ranks(v['errors'], primary['errors']),
                        )
                        for k, v in scores.items()
                        if k != 'taper'
                    },
                )
    dump(output, dict(rule=record['rule'], forecast_sha256=record['sha256'], reports=reports))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='stage', required=True)
    for name, fields in [
        ('freeze', ('package', 'parent', 'decision', 'plan', 'output', 'receipt')),
        ('evaluate', ('parent', 'conditional', 'observed', 'bank', 'seal', 'output')),
        ('generate', ('package', 'ranges', 'decision', 'target', 'cells', 'out')),
    ]:
        p = sub.add_parser(name)
        for field in fields:
            p.add_argument(field, type={'target': str, 'cells': int}.get(field, Path))
        if name == 'generate':
            p.add_argument('--gene', action='append', dest='requested')
    options = vars(cli.parse_args())
    {'freeze': freeze, 'evaluate': evaluate, 'generate': generate}[options.pop('stage')](**options)
