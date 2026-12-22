"""Freeze common six-hour genes at Cambridge and Nagoya, then score after the original F37 readout."""
import json
from pathlib import Path
import sys

import numpy as np
from repeat_dry_mass_score import immutable
from repeat_turnover_external_data import digest


SITES = ('cambridge', 'nagoya')


def early_roster(first, second):
    eligible = []
    for panel in (first, second):
        genes = panel['gene']
        if not np.array_equal(panel['ids'], genes) or len(set(genes)) != len(genes):
            raise ValueError('Require a unique canonical gene as the issued receiver ID')
        seen = np.isfinite(panel['early'])
        if seen.shape != (len(genes), 3) or not seen.any(1).all():
            raise ValueError('Lost the original early receiving support')
        held = ~panel['anchor']
        eligible.append((set(genes[held]), set(genes[held & seen.all(1)])))
    return dict(all_early=sorted(eligible[0][0] & eligible[1][0]),
                complete_early=sorted(eligible[0][1] & eligible[1][1]))


def matched_observation(first, second):
    if first.shape != second.shape or first.ndim != 2 or first.shape[1] != 3:
        raise ValueError('Different receiving gene or biological sample axes')
    a, b = np.isfinite(first), np.isfinite(second)
    return a.any(1) & b.any(1), a.all(1) & b.all(1)


def register(root, stage):
    def unopened():
        return (not (root/'release.json').exists() and not (root/'scores.json').exists()
                and not any(root.glob('*_truth.npz')))
    if not unopened():
        raise ValueError('The source has already released a held acquisition')
    spec = json.loads((root/'source_registration.json').read_text())
    paths = {site: root/(site+'_blind.npz') for site in SITES}
    hashes = {k: digest(v) for k, v in paths.items()}
    if any(hashes[site] != spec[site]['blind_sha256'] for site in SITES):
        raise ValueError('Changed original six-hour measurements')
    with np.load(paths['cambridge']) as a, np.load(paths['nagoya']) as b:
        panels = early_roster(a, b)
    frozen = dict(blinded_sources=hashes, source_registry=digest(root/'source_registration.json'),
                  plan=digest(stage/'registration.md'), implementation=digest(Path(__file__)), scopes=panels,
                  primary_receiving_sites=list(SITES), held_targets_opened=0)
    if not unopened():
        raise ValueError('Original source released while forming the common roster')
    immutable(stage/'early_genes.json', frozen)


def score(root, stage):
    from repeat_peptide_turnover_mixed_review import combined
    from repeat_peptide_turnover_transfer_score import PRIMARY, evaluate
    from repeat_turnover_multichemistry_score import NOMINEE
    from repeat_turnover_transfer37_score import ALPHA, verify_release

    original = json.loads((root/'scores.json').read_text())
    verify_release(root)
    registered = json.loads((stage/'early_genes.json').read_text())
    if (digest(Path(__file__)) != registered['implementation'] or digest(stage/'registration.md') != registered['plan']
            or digest(root/'source_registration.json') != registered['source_registry']):
        raise ValueError('Changed common-gene analysis after enrollment')
    annotation = json.loads((root/'complexes.json').read_text())
    ordered = np.array(registered['scopes']['all_early'])
    sites = {}
    for site in SITES:
        blind, truth = root/(site+'_blind.npz'), root/(site+'_truth.npz')
        if digest(blind) != registered['blinded_sources'][site] or digest(truth) != original['sites'][site]['truth_sha256']:
            raise ValueError('A physical input or released 24-hour source differs')
        with (np.load(blind) as b, np.load(truth) as t, np.load(root/'models'/(site+'_issued.npz')) as lo,
              np.load(root/'peptide/models'/(site+'_issued.npz')) as pep,
              np.load(root/'peptide/models'/(site+'_time_controls.npz')) as clock):
            np.testing.assert_equal(b['ids'], t['ids'])
            np.testing.assert_equal(b['physical'], t['physical'])
            held = ~b['anchor']
            np.testing.assert_equal(b['ids'][held], lo['ids'])
            lookup = dict(zip(lo['ids'], range(len(lo['ids'])), strict=True))
            rows = np.array([lookup[g] for g in ordered])
            names, bank = combined(pep, clock, lo)
            sites[site] = dict(observed=t['late'][held][rows], physical=b['physical'], condition=b['condition'],
                               fields={'lower': (lo['names'].tolist(), lo['values'][rows], NOMINEE),
                                       'peptide_all_budgets': (names, bank[rows], PRIMARY)})
    joint, complete = matched_observation(*(sites[s]['observed'] for s in SITES))
    scopes = dict(all_early=np.ones(len(ordered), bool), complete_early=np.isin(ordered, registered['scopes']['complete_early']),
                  jointly_observed_late=joint, complete_late=complete)
    entries = {}
    for site, sample in sites.items():
        for budget, (names, forecasts, nominee) in sample['fields'].items():
            for scope, keep in scopes.items():
                label = '_'.join([site, budget, scope])
                path = stage/(label+'.json')
                if not path.exists():
                    # Preserve the original registration's full strongest-competitor re-selection for
                    # the prospectively enrolled common cohort. Three sensitivities are descriptive.
                    summary = evaluate(sample['observed'][keep], forecasts[keep], names, ordered[keep],
                                       sample['condition'], sample['physical'], annotation, 6000 if scope=='all_early' else 0,
                                       nominee=nominee, alpha=ALPHA)
                    immutable(path, dict(original_result=digest(root/'scores.json'), registration=digest(stage/'early_genes.json'),
                                         receiver=site, budget=budget, scope=scope, summary=summary))
                record = json.loads(path.read_text())
                if record['original_result'] != digest(root/'scores.json') or record['registration'] != digest(stage/'early_genes.json'):
                    raise ValueError('A resumed comparison references another field')
                entries[label] = digest(path)
    immutable(stage/'scores.json', dict(parts=entries, early_registration=digest(stage/'early_genes.json'),
                                        jointly_observed_genes=ordered[joint].tolist(), all_six_24h_genes=ordered[complete].tolist()))


if __name__ == '__main__':
    action, root, stage = sys.argv[1:]
    {'register': register, 'score': score}[action](Path(root), Path(stage))
