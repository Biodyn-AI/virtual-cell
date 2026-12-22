"""Issue three common optical channels with zero receiving-study p21 calibration."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import zipfile

from lxml import etree
import numpy as np
from scipy.stats import rankdata, spearmanr

from repeat_p21_cross_sectional_source import SCHEMAS, table
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz

FEATURES = ['prb', 'integrated_dna', 'nuclear_mask_area']
HARVARD = 'harvard_cycif_20236.xlsx'
COLS = {'C', 'I', 'O', 'P', 'Q', 'R', 'U', 'AB', 'AD'}


def worksheet_rows(path):
    # Cell O is carried as uninterpreted text until an explicitly selected marker requests it.
    with zipfile.ZipFile(path) as book:
        strings = [''.join(item.itertext()) for item in etree.fromstring(book.read('xl/sharedStrings.xml'))]
        with book.open('xl/worksheets/sheet3.xml') as sheet:
            for _, row in etree.iterparse(sheet, events=('end',), tag='{*}row'):
                record = {}
                for cell in row:
                    column = cell.attrib.get('r', '').rstrip('0123456789')
                    if column in COLS:
                        value = cell.find('{*}v')
                        if value is not None:
                            record[column] = strings[int(value.text)] if cell.get('t') == 's' else value.text
                if row.get('r') != '1':
                    yield record
                elif record['O'] != 'Measured Fluorescence Intensity (a.u.)':
                    raise ValueError('Different Harvard data worksheet')
                row.clear()
                while row.getprevious() is not None:
                    del row.getparent()[0]


def harvard_cells(rows, wanted):
    cells, targets = {}, {}
    for row in rows:
        field = '/'.join((row['P'], row['Q']))
        key = field + '/' + row['R']
        marker = row.get('AB') or row.get('AD')
        area = float(row['U'])
        cell = cells.setdefault(key, dict(field=field, well=row['P'], dose=row['C'], area=area))
        if (cell['area'], cell['dose']) != (area, row['C']):
            raise ValueError('Changed Harvard object across fluorescence channels')
        if marker == 'p21 Waf1/Cip1' and key in wanted:
            if key in targets:
                raise ValueError('Duplicated Harvard p21')
            targets[key] = float(row['O'])
        if marker == 'Hoechst33342':
            feature = 'dna' if row['I'] == 'Cycle-1' else 'dna2' if row['I'] == 'Cycle-2' else None
            if feature is None or feature in cell:
                raise ValueError('Ambiguous Hoechst channel')
            cell[feature] = float(row['O']) * area
        if marker == 'p-Rb S807/S811':
            if 'prb' in cell:
                raise ValueError('Duplicated pRB')
            cell['prb'] = float(row['O'])
    for cell in cells.values():
        cell['features'] = [cell['prb'], cell['dna'], cell['area']]
    return cells, targets


def source_cells(folder, site, wanted):
    if site == 'harvard':
        src = folder.parent / 'sources_followup/barr_model/optical_sources' / HARVARD
        return harvard_cells(worksheet_rows(src), wanted)
    _, _, key_field, target, _ = SCHEMAS[site]
    columns = (['pRB (nuc median)', 'Int_Intg_DNA_nuc', 'Nuc area'] if site == 'chapel_hill'
               else ['Mean Intensity pRB', 'Total Intensity DAPI1', 'Area'])
    cells, targets = {}, {}
    for row in table(folder, site):
        key = row[key_field].strip()
        if key in cells:
            raise ValueError((site, 'duplicate cell', key))
        try:
            values = [float(row[k]) for k in columns]
        except (ValueError, TypeError):
            continue
        if not np.isfinite(values).all():
            continue
        if site == 'zurich':
            field = row['Well'].strip() + '/' + row['Position'].strip()
        else:
            field = 'pooled'
        cells[key] = dict(field=field, features=values)
        if key in wanted:
            try:
                targets[key] = float(row[target])
            except (TypeError, ValueError):
                targets[key] = np.nan
    return cells, targets


def candidate_roster(site, cells, excluded, per_field):
    eligible = sorted(k for k, c in cells.items() if np.isfinite(c['features']).all())
    if site == 'chapel_hill':
        eligible = [k for k in eligible if k not in excluded]
    groups = {}
    for key in eligible:
        groups.setdefault(cells[key]['field'], []).append(key)
    ids, ranks, labels, raw = [], [], [], []
    for field in sorted(groups):
        all_ids = groups[field]
        values = np.asarray([cells[k]['features'] for k in all_ids])
        percentiles = (rankdata(values, axis=0) - .5) / len(values)
        indices = sorted((i for i,k in enumerate(all_ids) if k not in excluded),
                         key=lambda i: hashlib.sha256(f'88|{site}|{all_ids[i]}'.encode()).digest())[:per_field]
        for i in indices:
            ids.append(all_ids[i]); ranks.append(percentiles[i]); labels.append(field); raw.append(values[i])
    return np.array(ids), np.array(ranks), np.array(labels), np.array(raw)


def roster(folder):
    prior = folder.parent / 'cross_sectional_87'
    root = folder.parent / 'sources_followup/barr_model/optical_sources'
    for site, limit in [('chapel_hill',256), ('harvard',16), ('zurich',129)]:
        excluded = set()
        old = None
        if site != 'harvard':
            old = prior / (site + '_roster.npz')
            with np.load(old) as bank:
                excluded = set(bank['ids'] if site == 'chapel_hill' else bank['ids'][bank['role']=='calibration'])
        cells, untouched = source_cells(folder, site, set())
        if untouched:
            raise ValueError('Feature-only extraction decoded p21')
        ids, ranks, fields, raw = candidate_roster(site, cells, excluded, limit)
        dest = folder / (site + '_roster.npz')
        save_npz(dest, dict(ids=ids, x=ranks, fields=fields, raw=raw, features=np.array(FEATURES)))
        source = root / (HARVARD if site == 'harvard' else SCHEMAS[site][0])
        report = dict(source=source.name, source_sha256=digest(source), registration=digest(folder/'registration.md'),
                      prior_roster=digest(old) if old else None, previous_exclusions=len(excluded),
                      eligible=len(cells), enrolled=len(ids), fields={k:int(sum(fields==k)) for k in sorted(set(fields))},
                      p21_values_decoded=0, roster=digest(dest))
        if site == 'harvard':
            wells = sorted({c['well'] for c in cells.values()})
            report['independent_dna_rounds'] = {}
            for well in wells:
                rows = [c for c in cells.values() if c['well']==well]
                report['independent_dna_rounds'][well] = dict(cells=len(rows), dose_uM=rows[0]['dose'],
                    spearman=float(spearmanr([c['dna'] for c in rows], [c['dna2'] for c in rows]).statistic))
        save_json(dest.with_suffix('.json'), report)


def issue_inputs(folder):
    rosters = {}
    for site in ('chapel_hill','harvard','zurich'):
        path = folder / (site + '_roster.npz')
        record = json.loads(path.with_suffix('.json').read_text())
        if record['roster'] != digest(path) or record['p21_values_decoded'] or record['registration'] != digest(folder/'registration.md'):
            raise ValueError('Different prospective roster')
        with np.load(path) as bank:
            rosters[site] = dict(bank)
    train = rosters['chapel_hill']
    _, labels = source_cells(folder, 'chapel_hill', set(train['ids']))
    observed = np.asarray([labels[k] for k in train['ids']])
    keep = np.isfinite(observed)
    for site in ('harvard','zurich'):
        query = rosters[site]
        packet = folder / (site + '_packet.npz')
        save_npz(packet, dict(x=train['x'][keep], y=(rankdata(observed[keep])-.5)/sum(keep),
                              native=observed[keep], train_ids=np.char.add('chapel_hill/',train['ids'][keep]),
                              q=query['x'], ids=np.char.add(site+'/',query['ids']), fields=query['fields'],
                              features=np.asarray(FEATURES)))
        save_json(packet.with_suffix('.json'), dict(packet=digest(packet), source_p21=int(sum(keep)), query_p21_read=0,
            source_roster=digest(folder/'chapel_hill_roster.npz'), target_roster=digest(folder/(site+'_roster.npz'))))


if __name__ == '__main__':
    mode, raw_folder = sys.argv[1:]
    {'roster':roster, 'inputs':issue_inputs}[mode](Path(raw_folder))
