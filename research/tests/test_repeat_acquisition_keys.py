"""Synthetic metadata for two independent GEO roster and feature checks."""

import gzip
import json

import pytest

from scripts.repeat_acquisition_keys import inventory, markers


def soft(root):
    roster = {}
    for study, site, count in [('GSE279451', 'Chongqing', 40), ('GSE313642', 'HCC', 23)]:
        rows = []
        for i in range(count):
            gsm = f'GSM{int(study[3:])*10+i}'
            if site == 'Chongqing':
                person = f'Abd-S{i+1}'
                title = 'citeseq '+person
                stem = person+'.'
            else:
                person = f'A-{i+1:02d}'
                title = f'HCC PBMC patient {person} timepoint C1D1 CITE-seq'
                if i == 0:
                    title += ' replicate 1'
                stem = person+('-01_01_FB_' if i == 0 else '-02_FB_')
            prefix = f'ftp://ftp.ncbi.nlm.nih.gov/geo/samples/{gsm[:-3]}nnn/{gsm}/suppl/{gsm}_{stem}'
            urls = {key: prefix+key+ext+'.gz' for key, ext in
                    [('features', '.tsv'), ('matrix', '.mtx'), ('barcodes', '.tsv')]}
            roster[gsm] = dict(site=site, person=person,
                               urls={k: v.replace('ftp:', 'https:') for k, v in urls.items()})
            row = (f'^SAMPLE = {gsm}\n!Sample_title = {title}\n!Sample_geo_accession = {gsm}\n'
                   f'!Sample_series_id = {study}\n!Sample_characteristics_ch1 = time: C1D1\n')
            row += ''.join(f'!Sample_supplementary_file_{n} = {url}\n' for n, url in enumerate(urls.values(), 1))
            if site == 'HCC' and i == 0:
                for j, (old, new) in enumerate([('replicate 1', 'replicate 2'), ('C1D1', 'C1D15'),
                                                ('CITE-seq', 'scRNA-seq')], 1):
                    rows.append(row.replace(gsm, f'GSM900000{j}').replace(old, new).replace('_01_FB_', '_02_FB_'))
            rows.append(row)
        (root/(study+'_gsm.soft')).write_bytes(''.join(rows).replace('\n','\r\n').encode())
    (root/'roster.json').write_text(json.dumps(roster))
    return roster


def test_equals_manifest_from_subject_and_visit_fields_not_file_order(tmp_path):
    assert soft(tmp_path) == inventory(tmp_path)


@pytest.mark.parametrize('bad', ['roster', 'time', 'replicate', 'donor', 'link', 'cut', 'accession'])
def test_reject_bad_registration(tmp_path, bad):
    roster = soft(tmp_path)
    if bad == 'roster':
        next(iter(roster.values()))['person'] = 'another'
        (tmp_path/'roster.json').write_text(json.dumps(roster))
    elif bad in ('donor', 'cut'):
        path = tmp_path/'GSE279451_gsm.soft'
        rows = path.read_text().replace('Abd-S40', 'Res-S1')
        path.write_text(rows if bad == 'donor' else rows.rsplit('^SAMPLE', 1)[0])
        if bad == 'donor':
            (tmp_path/'roster.json').write_text(json.dumps(roster).replace('Abd-S40', 'Res-S1'))
    else:
        path = tmp_path/'GSE313642_gsm.soft'
        old, new = {'time': ('time: C1D1', 'time: C2D1'), 'replicate': ('_01_FB_', '_02_FB_'),
                    'link': ('-02_FB_matrix', '-01_FB_matrix'), 'accession': ('!Sample_geo_accession', '!other')}[bad]
        path.write_text(path.read_text().replace(old, new))
    with pytest.raises(ValueError):
        inventory(tmp_path)


IDS = ('0034 0100 0085 0154 0087 0146 0168 0390 0089 0368 0088 0145 0155 0023 0009 '
       '0032 0171 0143 0144 0160 0072 0046 0081 0050 0047 0063 0159').split()
LABELS = ('CD3 CD20 CD25 CD27 CD45RO CD69 CD57 CD127 TIGIT CD226 CD279 CD103 CD107a CD155 '
          'CD275 CD154 CD278 CD196 CD185 CD1c CD4 CD8 CD14 CD19 CD56 CD45RA HLA-DR').split()


@pytest.mark.parametrize('site', ['Chongqing', 'HCC'])
def test_antibody_rows_prevent_id_swaps_alias_collisions_and_gene_matches(tmp_path, site):
    path = tmp_path/'dictionary.tsv.gz'
    prefix = 'CD3\tCD3\tGene Expression\n'
    rows = []
    for key, label in zip(IDS, LABELS, strict=True):
        antigen = 'anti-human/mouse/rat CD278 (ICOS)' if label == 'CD278' else 'anti-human '+label
        columns = f'C{key}\tC{key}-{label}' if site == 'Chongqing' else f'{label}\t{key} {antigen}'
        rows.insert(0, columns+'\tAntibody Capture\n')
    table = prefix+''.join(rows)
    path.write_bytes(gzip.compress(table.encode()))
    assert markers(path, site) == (28, list(range(27, 0, -1)))
    conflicts = [table+rows[0], table.replace('CD278', 'CD19'), table.replace('0034', '0035'),
                 table.replace('HLA-DR', 'HLA-DR,DP,DQ'), table.removesuffix(rows[-1]),
                 table.replace('CD185\tAntibody', 'CD186\tAntibody')]
    if site == 'HCC':
        conflicts.append(table.replace('(ICOS)', '(CCR6)'))
    for invalid in conflicts:
        path.write_bytes(gzip.compress(invalid.encode()))
        with pytest.raises(ValueError):
            markers(path, site)
