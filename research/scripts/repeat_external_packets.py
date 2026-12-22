"""Issue aligned 128- and 16-reference panels under one joint outcome release.

The external signer verifies signatures and numerical forecasts. The design pins
results/repeat_external_source_recovery.json. Inputs and issued both sign attrition,
rosters and calibration. Advance and issued both sign standalone predictions.
Issued also signs both prior receipts, their manifests, the four banks and final
forecasts. All paths in those manifests are relative to the common study root.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from scripts import repeat_external_audit as independent
from scripts import repeat_external_panel as panel
from scripts.repeat_panel_holdout import digest, save
from scripts.repeat_short_packets import calibration, compare, design, signed, stage
from scripts.repeat_sparse_score import participants


INITIAL = {'CAVA': 39, 'Immuno': 17}
BUDGETS = {'full': 128, 'short': 16}
RECOVERY = 'results/repeat_external_source_recovery.json'


def verify_sources(sources, root):
    design(root)
    pinned = signed(root, 'design/' + RECOVERY, stage(root, 'design'))
    expected = json.loads(pinned.read_bytes())['sources']
    if json.loads((sources/'sources.json').read_bytes()) != expected:
        raise ValueError('Different source release')
    manifest = stage(sources, 'sources')
    if len(manifest) != expected['files']:
        raise ValueError('Incomplete source inventory')
    for key in manifest:
        signed(sources, key, manifest)
    required = {'GSE190570_Metadata.csv.gz', 'GSE190570_Antibodies_Raw.csv.gz',
                'cava.json', 'immuno.json', 'immuno_keys.tsv'}
    if not required <= manifest.keys():
        raise ValueError('Absent source metadata')
    filenames = json.loads((sources/'immuno.json').read_bytes())['files']
    if not filenames or not set(filenames) <= manifest.keys():
        raise ValueError('Unsigned Immuno library')
    return expected


def eligible(sources, site):
    """Count positive visible profiles without requesting even the paired targets."""
    roster, read = ((panel.cava_roster, panel.cava_counts) if site == 'CAVA'
                    else (panel.immuno_roster, panel.immuno_counts))
    labels = roster(sources)
    counts, groups = Counter(), {}
    for person, group in labels.values():
        if groups.setdefault(person, group) != group:
            raise ValueError('Participant spans processing groups')
    if len(groups) != INITIAL[site]:
        raise ValueError('Initial participant inventory changed')
    for key, row in read(sources, labels, panel.INPUTS).items():
        if any(row):
            counts[labels[key][0]] += 1
    return {p: (groups[p], n) for p, n in counts.items() if n >= 896}


def attrition(site, selection):
    sizes = Counter(group for group, _ in selection.values())
    return dict(initial=INITIAL[site], eligible=len(selection), excluded=INITIAL[site]-len(selection),
                batch_sizes=dict(sorted(sizes.items())))


def record(path, value):
    if not path.exists():
        with path.open('x') as out:
            json.dump(value, out, indent=2)
            out.write('\n')
    if json.loads(path.read_bytes()) != value:
        raise ValueError('Changed selection or roster')


def token(site, person):
    return site + '-' + sha256(f'{site}/{person}'.encode()).hexdigest()[:16]


def donor(path, person, pool, count):
    return dict(person=person, eligible=count, pool=pool, batch=pool,
                source_key=path.stem, calibration_sha256=digest(path))


def inventory(folder, names):
    if {p.stem for p in folder.glob('*.npz')} != names:
        raise ValueError(f'Unexpected packet inventory in {folder.name}')


def store(path, packet):
    if path.is_symlink():
        raise ValueError('Unexpected packet link')
    if path.exists():
        compare(path, packet)
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        save(path, packet)


def inputs(sources, root):
    selections = {s: eligible(sources, s) for s in panel.SITES}
    report = {s: attrition(s, rows) for s, rows in selections.items()}
    record(root/'attrition.json', report)
    if any(v['eligible'] < 15 or len(v['batch_sizes']) < 2 for v in report.values()):
        raise ValueError('Insufficient eligible participants or groups')
    for site, chosen in selections.items():
        donors = {budget: {} for budget in BUDGETS}
        for person, pool, count, packet in panel.packets(sources, site):
            key = token(site, person)
            if chosen.pop(person, None) != (pool, count) or key in donors['full']:
                raise ValueError('Unexpected participant or visible counts')
            filename = 'calibration/' + key + '.npz'
            full = root/'full'/filename
            store(full, packet)
            store(root/'short'/filename, calibration(full))
            for budget in BUDGETS:
                donors[budget][key] = donor(root/budget/filename, person, pool, count)
        if chosen:
            raise ValueError('Incomplete participant selection')
        for budget in BUDGETS:
            record(root/budget/(site+'.json'), dict(site=site, **report[site], donors=donors[budget]))


def rosters(root):
    """Check identical participants, query order and first 16 pairs in both budgets."""
    report = json.loads((root/'attrition.json').read_bytes())
    records, keys = {}, set()
    for site in panel.SITES:
        donors = json.loads((root/'full'/(site+'.json')).read_bytes())['donors']
        selection = {v['person']: (v['pool'], v['eligible']) for v in donors.values()}
        if (len(donors) > INITIAL[site] or report[site] != attrition(site, selection)
                or any(n < 896 for _, n in selection.values())):
            raise ValueError('Invalid attrition record')
        records[site] = donors
        keys.update(donors)
        for budget in BUDGETS:
            folder = root/budget
            participants(folder, site, donors)
            expected = {}
            for person, (pool, count) in selection.items():
                key = token(site, person)
                filename = 'calibration/' + key + '.npz'
                expected[key] = donor(folder/filename, person, pool, count)
                if budget == 'short':
                    compare(folder/filename, calibration(root/'full'/filename))
            roster = json.loads((folder/(site+'.json')).read_bytes())
            if roster != dict(site=site, **report[site], donors=expected):
                raise ValueError('Participant budgets differ')
    for budget in BUDGETS:
        inventory(root/budget/'calibration', keys)
    return records


def authorize(sources, root):
    """Verify all four banks together before any reader can request query targets."""
    source = verify_sources(sources, root)
    receipts = [json.loads((root/(s+'.json')).read_bytes()) for s in ('design','inputs','advance','issued')]
    auth = json.loads((root/'authorized.json').read_bytes())
    if (auth.get('verified') != [source, *receipts] or not auth.get('utc')
            or auth['banks'].keys() != BUDGETS.keys()):
        raise ValueError('Joint release receipts required')
    refs, advance, issued = (stage(root, name) for name in ('inputs','advance','issued'))
    for name in ('inputs', 'advance'):
        for suffix in ('json', 'sha256'):
            signed(root, f'{name}.{suffix}', issued)
    signed(root, 'attrition.json', refs, issued)
    for budget in BUDGETS:
        for site in panel.SITES:
            signed(root, f'{budget}/{site}.json', refs, issued)
    records = rosters(root)
    keys = {key for donors in records.values() for key in donors}
    for budget in BUDGETS:
        banks = auth['banks'][budget]
        if set(banks) != set(panel.SITES):
            raise ValueError('Both acquisitions required')
        methods = None
        for site, donors in records.items():
            name = f'{budget}/{site}_bank.json'
            bank = json.loads(signed(root, name, issued).read_bytes())
            names = bank['methods']
            if (issued[name] != banks[site] or not isinstance(names, list) or len(names) < 2
                    or any(not isinstance(n, str) or not n.strip() for n in names)
                    or len(set(names)) != len(names) or bank['nominee'] != names[-1]
                    or methods is not None and names != methods):
                raise ValueError('Changed forecast bank or method order')
            methods = names
            for field in ('entries', 'cli'):
                if (bank[field].keys() != donors.keys()
                        or any(not re.fullmatch('[0-9a-f]{64}', v) for v in bank[field].values())):
                    raise ValueError('Incomplete predictions')
        for folder, manifests in [('calibration', (refs, issued)), ('standalone', (advance, issued)),
                                  ('final', (issued,))]:
            inventory(root/budget/folder, keys)
            for key in keys:
                signed(root, f'{budget}/{folder}/{key}.npz', *manifests)
    return records


def extract(sources, root, *, outcomes=False):
    if type(outcomes) is not bool:
        raise ValueError('Expected a Boolean split')
    if not outcomes:
        if (root/'authorized.json').exists() or any((root/b/'outcomes').exists() for b in BUDGETS):
            raise ValueError('Already released')
        verify_sources(sources, root)
        inputs(sources, root)
        rosters(root)
        return
    records = authorize(sources, root)
    pending = {}
    for site, donors in records.items():
        for person, pool, count, packet in panel.packets(sources, site, outcomes=True):
            key = token(site, person)
            if key not in donors or key in pending or (pool, count) != (donors[key]['pool'], donors[key]['eligible']):
                raise ValueError('Changed outcome selection')
            with np.load(root/'full/calibration'/(key+'.npz')) as ref:
                if not np.array_equal(ref['ids'], packet['ids']):
                    raise ValueError('Changed query order')
            pending[key] = packet
    if pending.keys() != {k for donors in records.values() for k in donors}:
        raise ValueError('Missing outcome packet')
    for budget in BUDGETS:
        for key, packet in pending.items():
            store(root/budget/'outcomes'/(key+'.npz'), packet)
        inventory(root/budget/'outcomes', pending.keys())


def audit(sources, root, *, outcomes=False):
    if type(outcomes) is not bool:
        raise ValueError('Expected a Boolean split')
    if outcomes:
        records = authorize(sources, root)
        for budget in BUDGETS:
            inventory(root/budget/'outcomes', {k for donors in records.values() for k in donors})
    else:
        verify_sources(sources, root)
        records = rosters(root)
    report = {b: {} for b in BUDGETS}
    folder = root/'full'/('outcomes' if outcomes else 'calibration')
    for site, donors in records.items():
        row = independent.audit(sources, site, donors, folder, outcomes=outcomes)
        for budget, n in BUDGETS.items():
            report[budget][site] = dict(row, visible_values=len(donors)*(768+n)*7, reference_values=len(donors)*n*6)
        if outcomes:
            for key in donors:
                with np.load(folder/(key+'.npz')) as packet:
                    compare(root/'short/outcomes'/(key+'.npz'), packet)
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('sources', type=Path)
    cli.add_argument('root', type=Path)
    cli.add_argument('--outcomes', action='store_true')
    cli.add_argument('--audit', action='store_true')
    args = cli.parse_args()
    if args.audit:
        print(json.dumps(audit(args.sources, args.root, outcomes=args.outcomes), indent=2))
    else:
        extract(args.sources, args.root, outcomes=args.outcomes)
