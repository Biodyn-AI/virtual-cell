"""Reproduce the two growth comparisons from the exported wells using standard Python."""
import argparse
import csv
import json
from collections import defaultdict
from math import fsum, isfinite
from pathlib import Path


POSITIONS = (0, 1, 2, 3, 5, 6, 7, 8)
METHODS = ('frozen', 'common', 'nci')


def summarize(rows):
    """Average eight absolute errors per grid, grids per pair, then pairs per site."""
    grids = {}
    records = set()
    for row in rows:
        center, record, pos = (int(row[k]) for k in ('center_row', 'record_row', 'position'))
        key = (row['site'], row['pair'], row['line'])
        if (key[0] not in ('FF', 'FG') or not all(key) or min(center, record) < 0
                or pos not in POSITIONS or record in records):
            raise ValueError('Invalid well or duplicate record')
        records.add(record)
        identity, errors = grids.setdefault(center, (key, {}))
        if identity != key or pos in errors:
            raise ValueError('Inconsistent grid identity or duplicate position')
        error = [abs(float(row[k])-float(row['measured'])) for k in METHODS]
        if not all(map(isfinite, error)):
            raise ValueError('Expected finite prediction errors')
        errors[pos] = error
    if not grids or not records.isdisjoint(grids):
        raise ValueError('Missing grids or center counted as a scored well')
    sites = defaultdict(lambda: defaultdict(list))
    for (site, pair, _), errors in grids.values():
        if len(errors) != 8:
            raise ValueError('Incomplete eight-position grid')
        sites[site][pair].append([fsum(column)/8 for column in zip(*errors.values())])
    summary = {}
    for site, groups in sites.items():
        count = sum(map(len, groups.values()))
        row = dict(grids=count, pairs=len(groups), measurements=8*count)
        for j, k in enumerate(METHODS):
            means = [fsum(v[j] for v in group)/len(group) for group in groups.values()]
            row[k] = fsum(means)/len(means)
        summary[site] = row
    return summary


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('wells', type=Path)
    with cli.parse_args().wells.open(newline='', encoding='utf-8') as f:
        print(json.dumps(summarize(csv.DictReader(f)), indent=2))
