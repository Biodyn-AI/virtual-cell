"""Recompare the study 215 reliability forecast in four released 16-reference cohorts."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts import repeat_reduced_replay as reduced
from scripts import repeat_sparse_replay as short
from scripts.repeat_mixture_transfer import paired_studies
from scripts.repeat_oracle_audit import SEED as HINDSIGHT_SEED
from scripts.repeat_sparse_keys import INPUTS, TARGETS
from scripts.repeat_surface_confirmation_replay import columns
from scripts.repeat_surface_score import GRID, envelope


CANDIDATE = 'reliability'
SEED = 219
DRAWS = 65536
SIZES = {215: {'Stanford': 19, 'Berlin': 17}, 218: reduced.SIZES}
METHODS = {
    215: short.field(short.SHORT, protocol=215)[0],
    218: reduced.field(short.SHORT + ['fixed16', 'marker16', 'sparsity16', 'adaptive16'])[0],
}


def load(protocol):
    stem = {215: 'short', 218: 'reduced'}[protocol]
    receipt = Path(f'results/repeat_{stem}_recovery.json')
    archive = Path(f'results/repeat_{stem}_scores.json.gz')
    raw, record = archive.read_bytes(), receipt.read_bytes()
    hashes = {str(archive): sha256(raw).hexdigest(), str(receipt): sha256(record).hexdigest()}
    recovery = json.loads(record)
    if hashes[str(archive)] != recovery['outputs_sha256'][str(archive)]:
        raise ValueError('Different score digest')
    report = json.loads(gzip.decompress(raw))
    sizes = SIZES[protocol]
    if (report['protocol'] != protocol or report['reference_cells'] != 16
            or report['secondary_to'] != {215: 213, 218: 214}[protocol]
            or report['nominee'] != METHODS[protocol][-1] or report['markers'] != list(TARGETS)
            or report['grid'] != GRID.tolist() or report['primary_sites'] != list(sizes)
            or report['secondary_sites'] or set(report['sites']) != set(sizes)
            or report['issued'] != recovery['stages']['issued']
            or report['authorization']['utc'] != recovery['authorized_utc']):
        raise ValueError('Changed task, budget or release')
    for site, count in sizes.items():
        donors = report['sites'][site]['donors']
        if len(donors) != count or any(not key.startswith(site + '-') for key in donors):
            raise ValueError('Different participant roster')
    return report['sites'], hashes


def compare(row, protocol, draws=DRAWS):
    """Align the complete original field by name before computing losses or oracle bounds."""
    names, donors = row['methods'], row['donors']
    blocks = np.asarray(row['marker_scores'])
    scores = np.asarray(row['scores'])
    if (names != METHODS[protocol] or donors != sorted(set(donors))
            or blocks.shape != (len(donors), len(TARGETS), len(names))
            or not np.isfinite(blocks).all() or blocks.min() < 0
            or scores.shape != (len(donors), len(names))
            or not np.allclose(blocks.mean(1), scores, rtol=0., atol=2e-14)):
        raise ValueError('Changed participant order, methods or marker losses')

    index = {name: j for j, name in enumerate(names)}
    fields = dict(common=METHODS[215][:-1], single=short.SHORT[:-1],
                  conventional=columns(short.PREFIX + [CANDIDATE])[:-1])
    if protocol == 218:
        # The later grid also pairs reliability with each of 78 other methods.
        others = [k for k in names if k != CANDIDATE]
        fields['expanded'] = [k for k in others if CANDIDATE not in k.split(':')[-1].split('+')]
        fields['inclusive'] = others
    contrasts = {}
    for key, rivals in fields.items():
        labels = rivals + [CANDIDATE]
        selected = scores[:, [index[k] for k in labels]]
        stats = envelope(selected, labels, len(rivals), draws, seed=SEED,
                         two_sites=True, alpha=.05 / (SEED * (SEED + 1)))
        gains = np.asarray(stats['donor_gains_vs_point_rival'])
        stats.update(wins=int((gains > 0).sum()), ties=int((gains == 0).sum()))
        contrasts[key] = stats
    common = blocks[:, :, [index[k] for k in METHODS[215]]]
    return common, contrasts


def run():
    blocks, sites, hashes = {}, {}, {}
    for protocol, sizes in SIZES.items():
        rows, verified = load(protocol)
        hashes.update(verified)
        for site in sizes:
            row = rows[site]
            blocks[site], contrasts = compare(row, protocol)
            sites[site] = dict(protocol=protocol, donors=row['donors'], pools=row['pools'],
                               contrasts=contrasts)
    # Both hindsight fields use exactly the same individuals at all four sites.
    hindsight = paired_studies(blocks, METHODS[215], short.PREFIX, short.SHORT[:-1], draws=DRAWS)
    return dict(nominee=CANDIDATE, inputs=list(INPUTS), markers=list(TARGETS), grid=GRID.tolist(),
                reference_cells=16, query_cells=768, verified=hashes, sites=sites,
                scope='Retrospective comparison of simultaneous antibody counts on the original participants.',
                original_singles=short.SHORT[:-1], conventional_singles=short.PREFIX,
                expanded_excludes='Reliability and every pair containing it',
                inclusive_excludes='Only the standalone reliability forecast',
                hindsight_seed=HINDSIGHT_SEED, hindsight_draws=DRAWS, hindsight=hindsight,
                hindsight_scope='Population fields refer to reliability. Oracle weights use held answers.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('destination', type=Path)
    args = cli.parse_args()
    if args.destination.exists():
        raise FileExistsError(args.destination)
    out = gzip.compress(json.dumps(run(), allow_nan=False, separators=(',', ':')).encode(), mtime=0)
    with args.destination.open('xb') as stream:
        stream.write(out)
