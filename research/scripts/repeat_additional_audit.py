"""Independent confirmation of permitted Miami and Melbourne antibody packet values."""
import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re

import h5py
import numpy as np

from scripts.repeat_acquisition_audit import check_design, digest, require
from scripts.repeat_additional_keys import SITES, inventory
from scripts.repeat_sparse_audit import rectangle


MINIMUM = 15
NOMINEE = 'pooled'


def packets(root, outcomes):
    """Check all rosters and (when requested) both issued banks before any projection."""
    if outcomes:
        auth = json.loads((root/'authorized.json').read_bytes())
        require(set(auth['banks']) == set(SITES) and auth.get('verified') and auth.get('utc'),
                'Require both verified forecast banks')
    rosters = {}
    for site in SITES:
        roster = json.loads((root/(site+'.json')).read_bytes())
        donors = roster['donors']
        require(roster['site'] == site and roster['eligible'] == len(donors) >= MINIMUM,
                'Wrong site or eligible count')
        for token, donor in donors.items():
            require(re.fullmatch(site+'-[a-f0-9]{16}', token)
                    and digest(root/'calibration'/(token+'.npz')) == donor['calibration_sha256'],
                    'Calibration digest mismatch')
        if outcomes:
            path = root/(site+'_bank.json')
            require(digest(path) == auth['banks'][site], 'Changed forecast bank')
            bank = json.loads(path.read_bytes())
            require(bank['nominee'] == NOMINEE, 'Incorrect nominee')
            for field in ('entries', 'cli'):
                require(bank[field].keys() == donors.keys()
                        and all(re.fullmatch('[a-f0-9]{64}', value) for value in bank[field].values()),
                        'Incomplete numerical bank')
        rosters[site] = roster
    expected = {key for site in SITES for key in rosters[site]['donors']}
    for directory in (['calibration', 'outcomes'] if outcomes else ['calibration']):
        require({p.stem for p in (root/directory).glob('*.npz') if p.is_file()} == expected,
                'Incomplete packet inventory')
    return rosters


def source_files(sources, root, entries):
    expected = [sample['sha256'][k]+'  '+sample['site']+'/'+Path(url).name
                for sample in entries.values() for k, url in sample['urls'].items()]
    require(sorted((root/'matrix.sha256').read_text().splitlines()) == sorted(expected),
            'Changed source manifest')
    paths = {}
    for gsm, sample in entries.items():
        group = {k:sources/sample['site']/Path(url).name for k, url in sample['urls'].items()}
        require({k:digest(path) for k, path in group.items()} == sample['sha256'],
                'Source file mismatch')
        paths[gsm] = group
    return paths


def day_zero(row, tags):
    """Scalar check against all 13 HTOs, including later visits and the control."""
    ordered = sorted(range(13), key=row.__getitem__, reverse=True)
    top, runner = row[ordered[0]], row[ordered[1]]
    if top < 10 or top <= runner or 4*runner > top or sum(row) > 2*top:
        return ''
    return tags[ordered[0]]


def select(gsm, sample, files):
    """Exclude every position of each repeated barcode within its source GSM."""
    shape = sample['shape']
    if sample['site'] == 'Miami':
        with h5py.File(files['h5'], 'r') as handle:
            ids = handle['matrix/barcodes'].asstr()[:].tolist()
    else:
        with gzip.open(files['barcodes'], 'rt') as stream:
            ids = stream.read().splitlines()
    require(len(ids) == shape[1] and all(x and not any(c.isspace() for c in x) for x in ids),
            'Invalid barcode inventory')
    counts = Counter(ids)
    unique = [i for i, code in enumerate(ids) if counts[code] == 1]
    if len(unique) < 896:
        return
    if sample['site'] == 'Miami':
        person, = sample['people']
        owners = [person]*len(unique)
    else:
        hto = rectangle(files, shape, sample['hto'], unique)
        owners = [day_zero(row, sample['tags']) for row in hto.tolist()]
    accepted = [(cell, owner) for cell, owner in zip(unique, owners, strict=True) if owner]
    if len(accepted) < 896:
        return
    x = rectangle(files, shape, sample['markers'][:7], [cell for cell, _ in accepted])
    positive = defaultdict(list)
    for i, (cell, owner) in enumerate(accepted):
        if x[i].any():
            prefix = f"surface-v1/{sample['site']}/{owner}/{gsm}/{ids[cell]}"
            positive[owner].append((sha256(prefix.encode()).digest(), i))
    for person, ranked in positive.items():
        if len(ranked) >= 896:
            indices = [i for _, i in sorted(ranked)[:896]]
            chosen = [accepted[i][0] for i in indices]
            yield person, chosen, [ids[i] for i in chosen], x[indices]


def check_visible(root, entries, paths, rosters):
    selections = {}
    for gsm, sample in entries.items():
        site = sample['site']
        for person, chosen, ids, x in select(gsm, sample, paths[gsm]):
            token = site+'-'+sha256(f'{site}/{person}'.encode()).hexdigest()[:16]
            donor = rosters[site]['donors'].get(token)
            require(donor and donor['pool'] == sample['batch'] and token not in selections,
                    'Participant assignment or batch differs')
            with np.load(root/'calibration'/(token+'.npz'), allow_pickle=False) as archive:
                require(sorted(archive.files) == ['ids', 'query', 'reference_ids', 'x', 'y']
                        and np.array_equal(archive['reference_ids'], ids[:128])
                        and np.array_equal(archive['ids'], ids[128:]), 'Cell selection differs')
                for name, values in [('x', x[:128]), ('query', x[128:])]:
                    saved = archive[name]
                    require(saved.dtype == np.int32 and np.array_equal(saved, values),
                            'Visible values differ')
            selections[token] = gsm, chosen, ids
    require(set(selections) == {token for r in rosters.values() for token in r['donors']},
            'Different participant set')
    return selections


def check_targets(root, entries, paths, selections, *, query):
    """Check all packet IDs before projecting any target. Scan each pooled batch once."""
    directory, part, id_field = (('outcomes', slice(128, None), 'ids') if query else
                                  ('calibration', slice(128), 'reference_ids'))
    requests = defaultdict(list)
    for token, (gsm, chosen, ids) in selections.items():
        with np.load(root/directory/(token+'.npz'), allow_pickle=False) as packet:
            require((not query or sorted(packet.files) == ['ids', 'y'])
                    and np.array_equal(packet[id_field], ids[part]), 'Wrong target IDs')
            y = packet['y']
            require(y.dtype == np.int32 and y.shape == (len(ids[part]), 6), 'Wrong target array')
            requests[gsm].append((chosen[part], y))
    for gsm, group in requests.items():
        cells = [index for indices, _ in group for index in indices]
        require(len(cells) == len(set(cells)), 'Duplicate assignment')
        sample = entries[gsm]
        counts = rectangle(paths[gsm], sample['shape'], sample['markers'][7:], cells)
        require(np.array_equal(counts, np.vstack([y for _, y in group])), 'Target values differ')


def audit(sources, root, *, outcomes=False):
    """Replay both sites. Query values remain outside the default calibration audit."""
    sources, root = Path(sources), Path(root)
    check_design(root)
    rosters = packets(root, outcomes)
    entries = inventory(sources)
    paths = source_files(sources, root, entries)
    selections = check_visible(root, entries, paths, rosters)
    check_targets(root, entries, paths, selections, query=False)
    if outcomes:
        require(packets(root, True) == rosters, 'Changed release')
        check_targets(root, entries, paths, selections, query=True)
    report = {}
    for site, roster in rosters.items():
        n = len(roster['donors'])
        batches = Counter(donor['pool'] for donor in roster['donors'].values())
        report[site] = dict(participants=n, visible_values=n*896*7, reference_values=n*128*6,
                            query_cells=n*768, query_values=n*768*6 if outcomes else 0,
                            batch_sizes=dict(sorted(batches.items())))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources', type=Path)
    parser.add_argument('root', type=Path)
    parser.add_argument('--outcomes', action='store_true')
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.sources, args.root, outcomes=args.outcomes), indent=2))
    except Exception as error:
        raise SystemExit(f'Additional packet audit failed ({type(error).__name__})') from None
