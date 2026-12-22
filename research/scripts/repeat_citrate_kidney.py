"""Screen new kidney donors without decoding any heavy citrate fractions."""

import argparse
import json
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

from scripts.repeat_citrate_score import checksum

BOOK = '41586_2024_7812_MOESM6_ESM.xlsx'


def closed_spectrum(raw):
    spectrum = np.array(raw, dtype=float)
    if not np.isfinite(spectrum).all() or min(spectrum) < -.01 or abs(spectrum.sum() - 1) > .05:
        return None
    spectrum = np.maximum(0., spectrum)
    return spectrum / spectrum.sum()


def precursor_overlap(x, other):
    nearest = np.max(np.abs(x[:, None] - other[None, :]), axis=2).min(axis=1)
    return dict(within_0_001=int((nearest <= .001).sum()), minimum_sup_distance=float(nearest.min()))


def prepare(root):
    source = root / BOOK
    manifest = json.loads((root / 'matched_source_inventory.json').read_text())
    assert any(item.get('sha256') == checksum(source) for item in manifest['PMC11424252'])
    book = load_workbook(source, read_only=True, data_only=True)
    sheet = book['Tissue Isotopologues']
    rows = list(sheet.iter_rows(max_row=43, values_only=True))
    book.close()
    assert rows[-1][0] == 'Citrate m+0'
    assert [r[0] for r in rows[11:15]] == [f'Lactate m+{i}' for i in range(4)]
    assert [r[0] for r in rows[26:31]] == [f'Malate m+{i}' for i in range(5)]
    ids, groups, kinds, values = [], [], [], []
    tissue = {'Adj_Kid': 'normal', 'Tumor_Primary': 'tumor'}
    metastatic = {patient for patient, role in zip(rows[1], rows[3]) if role == 'Tumor_Met'}
    excluded = {}
    for i, patient in enumerate(rows[1][1:], start=1):
        assert patient and rows[2][i] == '[U-13C]glucose'
        if patient in metastatic:
            excluded[i] = 'donor with metastatic sample'
            continue
        lactate = closed_spectrum([r[i] for r in rows[11:15]])
        malate = closed_spectrum([r[i] for r in rows[26:31]])
        zero = rows[-1][i]
        if lactate is None or malate is None or zero is None or not 0 <= zero <= 1:
            excluded[i] = 'invalid precursor or M+0'
            continue
        ids.append(i)
        groups.append(patient)
        kinds.append(tissue[rows[3][i]])
        values.append(np.r_[lactate, malate, zero])
    x = np.stack(values)
    overlap = {}
    for source in ('clinical_development', 'Texas_inputs', 'Michigan_inputs'):
        with np.load(root / f'{source}.npz') as previous:
            overlap[source] = precursor_overlap(x, previous['x'])
            overlap[source]['matching_ids'] = len(set(previous['donors']) & set(groups))
        if overlap[source]['matching_ids'] or overlap[source]['within_0_001']:
            raise ValueError(f'Check for overlap with {source} before proceeding')
    with (root / 'Kidney_inputs.npz').open('xb') as handle:
        np.savez_compressed(handle, ids=ids, x=x, donors=groups, kind=kinds)
    summary = dict(eligible=len(ids), donors=len(set(groups)), screened=len(rows[1]) - 1,
                   screened_donors=len(set(rows[1][1:])), metastatic_donors=len(metastatic),
                   excluded=excluded, overlap=overlap)
    (root / 'Kidney_eligibility.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    prepare(parser.parse_args().directory)
