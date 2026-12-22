"""Verify score agreement between nested contests and export the laboratory-level comparisons."""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from scripts.repeat_surface_confirmation import NOMINEE, SITES
from scripts.repeat_surface_depth_scores import DEPTH


def lines(site, nominee, endpoint, stats):
    """Report unrounded absolute and relative contrasts in common columns."""
    row = dict(site=site, nominee=nominee, endpoint=endpoint, independent_units=stats['donors'],
               competitors=stats['competitors'], rank=stats['rank'], winner=stats['winner'],
               loss=stats['loss'], rival_loss=stats['rival_loss'], gain=stats['gain'],
               gain_pct=stats['percent'], min_leave_one_gain=min(stats['leave_one_gain']),
               max_leave_one_gain=max(stats['leave_one_gain']), serial=stats['serial_bootstrap_lower'],
               alpha=stats['serial_alpha'], draws=stats['draws'], permutation_p=stats.get('permutation_p'))
    for level in ('95', '97_5', '99_375'):
        key = 'interval'+level
        for index, direction in enumerate(('lower','upper')):
            row[direction+'_'+level] = stats[key][index]
            row[direction+'_pct_'+level] = stats['percent_uncertainty'][key][index]
    for margin in (0, 2, 5):
        row[f'passes_{margin}pct_point'] = row['gain_pct'] > margin
        row[f'passes_{margin}pct_lower_97_5'] = row['lower_pct_97_5'] > margin
    return row


def check_subset(smaller, bigger):
    assert smaller['donors'] == bigger['donors']
    lookup = {name: j for j, name in enumerate(bigger['methods'])}
    indices = [lookup[k] for k in smaller['methods']]
    assert len(set(indices)) == len(indices)
    np.testing.assert_allclose(smaller['scores'], np.asarray(bigger['scores'])[:, indices],
                               rtol=0., atol=1e-10)


def summary(folder):
    def load(stem):
        with gzip.open(folder/f'repeat_surface_{stem}.json.gz') as stream:
            return json.load(stream)
    primary = load('confirmation_scores')
    sensitivity = load('confirmation_sensitivity')
    depth = load('depth_scores')
    expanded = load('specialist')
    assert expanded['symmetric_sha256'] == hashlib.sha256(
        (folder/'repeat_surface_depth_scores.json.gz').read_bytes()).hexdigest()
    result = []
    for site in SITES:
        compact = primary['sites'][site]
        extra = sensitivity['sites'][site]
        new = depth['sites'][site]
        full = expanded['sites'][site]
        check_subset(compact, extra)
        check_subset(extra, dict(donors=new['donors'], methods=new['previous_methods'],
                                 scores=new['previous_scores']))
        assert full['donors'] == new['donors'] and primary['markers'] == depth['markers']
        assert compact['pools'] == new['pools']
        for k in ('primary', 'single', 'original'):
            result.append(lines(site, NOMINEE, '208_'+k, compact[k]))
        result.append(lines(site, NOMINEE, '208_development_variants', extra['primary']))
        result.append(lines(site, NOMINEE, '209_symmetric', new['previous']))
        result.append(lines(site, DEPTH, '209_primary', new['primary']))
        for label, study in ((NOMINEE, compact), (DEPTH, new)):
            for k in ('technical_groups', 'assignment', 'median_singles'):
                result.append(lines(site, label, k, study[k]))
            for protein in primary['markers']:
                result.append(lines(site, label, protein, study['by_marker'][protein]))
            result.append(lines(site, label, 'including_cytovi', full[label]))
            result.append(lines(site, label, 'conventional_and_public', full['conventional'][label]))
            np.testing.assert_allclose(study['primary']['loss'], full[label]['loss'],
                                       rtol=0., atol=1e-10)
            assert full[label]['competitors'] == 4656
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path)
    args = cli.parse_args()
    rows = summary(args.folder)
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    out = args.folder/'repeat_surface_transfer_summary.csv'
    if out.exists():
        assert out.read_text() == stream.getvalue()
    else:
        out.write_text(stream.getvalue())
