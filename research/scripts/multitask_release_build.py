"""Package the frozen cross-task experiments with a self-executing NumPy score verifier."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import zipfile


TRACE_FILES = 'inputs predictions evaluation'.split()
DRUG_FILES = ('cohort.json forecast_seal.json scores.json replay.json history.npz held_pilots.npz '
              'held_outcomes.npz predictions.npz portable_model.tar.gz').split()
DOMAINS = ('protein', 'drug', 'joint', 'carbon', 'amino', 'time')


def dependencies(repo):
    """Include project-local modules actually referenced by the supplied benchmark programs."""
    scripts = repo / 'scripts'
    selected = set()
    for prefix in DOMAINS:
        selected.update(scripts.glob(f'multitask_{prefix}*.py'))
        selected.update((repo / 'tests').glob(f'test_multitask_{prefix}*.py'))
    selected.update((scripts / 'multitask_release_build.py', scripts / 'multitask_release_verify.py', repo / 'tests/test_multitask_release.py',
                     repo / 'src/vhcell/landmark_transfer.py', repo / 'src/vhcell/__init__.py'))
    pending = list(selected)
    while pending:
        original = pending.pop()
        for item in ast.walk(ast.parse(original.read_text())):
            if isinstance(item, ast.Import):
                modules = [a.name for a in item.names]
            elif isinstance(item, ast.ImportFrom) and item.module:
                modules = [item.module]
            else:
                continue
            for module in modules:
                if module.startswith('vhcell.'):
                    candidate = repo / 'src' / (module.replace('.', '/') + '.py')
                else:
                    candidate = scripts / (module.replace('.', '/') + '.py')
                if candidate.is_file() and candidate not in selected:
                    selected.add(candidate)
                    pending.append(candidate)
    return sorted(selected)


def build(repo, base, output, draft):
    roots = {k: base / (('2026-12-05' if k in ('protein', 'drug', 'time') else '2026-12-06')
                        + '-multitask-' + k.replace('_', '-')) for k in (*DOMAINS, 'tracer', 'joint_views')}
    roots['drug_replication'] = roots['drug'] / 'replication'
    sources = {}
    def include(folder, names):
        for name in names:
            sources[folder + '/' + name] = roots[folder] / name

    for folder in ('drug', 'drug_replication'):
        include(folder, DRUG_FILES)
    include('protein', ('cohort.tsv cohort_receipt.json training_inputs.npz withheld_measurements.npz forecasts.npz '
                        'forecast_seal.json scores.json independent_replay.json landmark_accessions.txt '
                        'target_accessions.txt multitask_protein_predictors.tar.gz').split())
    include('time', ('source_receipt.json forecast_seal.json paul_seal.json paul_reference.npz verification.json '
                     'multitask_time_scores.json multitask_time_quiescence_scores.json cdk2_forecast_portable.tar.gz '
                     'min_pilots.npz min_outcomes.npz').split())
    for name in ('cornwell', 'retinal', 'mammary', 'paul'):
        include('time', [f'{name}_{part}.npz' for part in ('forecasts', 'outcomes', 'pilots')])
    for folder, labels in [('carbon', ('G', 'Q')), ('amino', ('G',))]:
        include(folder, ('scores.json', 'forecast_receipt.json', 'sources.json'))
        for tracer in labels:
            include(folder, [f'{tracer}_{part}.npz' for part in TRACE_FILES])
    if not draft or (roots['carbon'] / 'metabolic_predictors.tar.gz').exists():
        include('carbon', ['metabolic_predictors.tar.gz'])
    include('tracer', ['G_predictions.npz', 'Q_predictions.npz', 'scores.json', 'seal.json'])
    include('joint', ('cohort.tsv axes.json training_inputs.npz held_measurements.npz forecasts.npz scores.json '
                      'seal.json frozen_plan.md multitask_joint_predictor.tar.gz').split())
    if not draft or (roots['joint_views'] / 'scores.json').exists():
        include('joint_views', ('reserve.tsv held_measurements.npz forecasts.npz scores.json seal.json training_inputs.npz '
                                'weights.json frozen_plan.md fit_programs.sha256').split())
    if not draft or (roots['joint_views'] / 'multitask_joint_views_predictor.tar.gz').exists():
        include('joint_views', ['multitask_joint_views_predictor.tar.gz'])
    for p in (repo / 'docs').glob('multitask_*.md'):
        if p.name.startswith(tuple('multitask_' + v for v in DOMAINS)):
            sources['protocols/' + p.name] = p
    for p in (repo / 'docs').glob('landmark_transfer*.md'):
        sources['protocols/' + p.name] = p
    for p in dependencies(repo):
        sources['code/' + str(p.relative_to(repo))] = p
    for extra in ('pyproject.toml', 'requirements.lock.txt'):
        sources['code/' + extra] = repo / extra
    sources['protocols/CELLULAR_PREDICTIONS_2026_12_06.md'] = repo / 'docs/CELLULAR_PREDICTIONS_2026_12_06.md'
    for suffix in ('png', 'pdf'):
        name = f'results/figures/multitask_generalization.{suffix}'
        sources[name] = repo / name
    for p in (repo / 'results').glob('multitask_*.json'):
        if p.name.startswith(tuple('multitask_' + v for v in DOMAINS)):
            sources[str(p.relative_to(repo))] = p
    if not draft:
        include('joint_views', ['unimodal_replay.json', 'portable/verification.json'])
        include('joint', ['portable/verification.json'])
        include('protein', ['portable/verification.json'])
        include('carbon', ['portable_replay.json'])
    sources['README.md'] = repo / 'docs/multitask_release.md'
    sources['__main__.py'] = repo / 'scripts/multitask_release_verify.py'
    sources['vhcell/landmark_transfer.py'] = repo / 'src/vhcell/landmark_transfer.py'
    sources['vhcell/__init__.py'] = repo / 'src/vhcell/__init__.py'
    raw = {'axis_guide.json': json.dumps({
        'drug': {'pilot': 'held_pilots.npz: pilots (CTRP master compound IDs), patients, models',
                 'target': 'held_outcomes.npz: targets (GDSC IDs), cohort.json: names', 'unit': 'viability AUC'},
        'protein': {'pilot': 'landmark_accessions.txt', 'target': 'target_accessions.txt', 'identities': 'cohort.tsv + training_inputs.npz: groups, test_groups',
                    'unit': 'original ProCan protein abundance; historical target SD for standardized score'},
        'time': {'pilot_h': [2, 4, 6], 'target_h': [9, 12, 15], 'window': 'median of trailing hour',
                 'keys': ['condition', 'cell ID'], 'unit': 'DHB activity reporter',
                 'clock': {'cornwell': 'post-birth', 'retinal': 'post-birth', 'mammary': 'post-birth', 'paul': 'post-stimulation'}},
        'carbon': {'pilot_h': 6, 'target_h': 24, 'G': 'glucose tracer', 'Q': 'glutamine tracer',
                   'molecules_in_order': {'Cit': 7, 'Fum': 5, 'Mal': 5}, 'bin_order': 'M+0 to fully labeled', 'unit': 'fraction'},
        'amino': {'pilot_h': 6, 'target_h': 24, 'G': 'glucose tracer',
                  'molecules_in_order': {'Ser': 4, 'Gly': 3}, 'bin_order': 'M+0 to fully labeled', 'unit': 'fraction'},
        'joint': {'arrays': 'axes.json: 64 UniProt + 16 CTRP inputs; protein and drug target axes',
                  'identities': 'cohort.tsv / PatientID and matched model', 'unit': 'per original assay'},
        'joint_views': 'Same named input/output axes as joint/; reserve.tsv maps additional donors to original experiments.',
        'drug_replication': 'Same original Broad pilot IDs; GDSC1 compound IDs and names are in its own cohort.json',
        'tracer': 'Same 17 ordered carbon bins; evaluation identities and measurements come from carbon/.',
        'originals': {'protein': 'cohort_receipt.json', 'drug': 'cohort.json', 'drug_replication': 'cohort.json',
                      'time': 'source_receipt.json; Paul original checksum 844f5225633b7c95065025aadc8019d5c3f68f7db18902e59562b976a88550d9',
                      'metabolic': 'sources.json for both tasks; joint inherits paired drug and protein originals'},
    }, indent=2).encode()}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix('.partial')
    checksums = {}
    def zip_member(name):
        # Exclude build-clock and workstation metadata so the same frozen inputs yield the same archive.
        info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
        info.create_system = 3
        info.external_attr = 0o100644 << 16
        return info
    with zipfile.ZipFile(temporary, 'w', allowZip64=True) as archive:
        for name, value in sorted({**sources, **raw}.items()):
            payload = value.read_bytes() if isinstance(value, Path) else value
            compression = zipfile.ZIP_STORED if name.endswith(('.npz', '.gz', '.zip')) else zipfile.ZIP_DEFLATED
            archive.writestr(zip_member(name), payload, compress_type=compression)
            checksums[name] = hashlib.sha256(payload).hexdigest()
        archive.writestr(zip_member('manifest.json'), json.dumps(checksums, indent=2) + '\n', compress_type=zipfile.ZIP_DEFLATED)
    temporary.replace(output)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('repository', type=Path)
    cli.add_argument('analysis_parent', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('--draft', action='store_true', help='Exercise available domains before all additional releases arrive')
    args = cli.parse_args()
    build(args.repository.resolve(), args.analysis_parent, args.output, args.draft)
