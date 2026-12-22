"""Synthetic metadata only, deliberately without expression or count datasets."""
import csv
import gzip

import h5py
import pytest

from scripts import repeat_sparse_keys as keys


def soft(number, title, labels, links=()):
    gsm = f'GSM{number}'
    lines = [f'^SAMPLE = {gsm}', f'!Sample_geo_accession = {gsm}', f'!Sample_title = {title}',
             '!Sample_organism_ch1 = Homo sapiens']
    lines.extend(f'!Sample_characteristics_ch1 = {k}: {v}' for k, v in labels.items())
    for i, suffix in enumerate(links, 1):
        prefix = f'ftp://ftp.ncbi.nlm.nih.gov/geo/samples/{gsm[:-3]}nnn/{gsm}/suppl/'
        lines.append(f'!Sample_supplementary_file_{i} = {prefix}{gsm}_mock_{suffix}')
    return '\n'.join(lines)+'\n'


def stanford():
    rows = []
    for i in [*range(44), 0, 1]:
        labels = {'tissue':'Blood', 'cell type':'PBMCs', 'participant id':f'Fake{i//2}',
                  'time':('Pre-vaccination', 'Tertiary_Day 1')[i%2],
                  'particiant visit':f'Fake{i//2}_slot{i%2}', 'batch':str(5+len(rows)%3)}
        rows.append(soft(1000000+len(rows), 'mock', labels,
                         ['barcodes.tsv.gz', 'features.tsv.gz', 'matrix.mtx.gz']))
    return ''.join(reversed(rows))


def fixtures(root, defect=''):
    (root/'GSE318946_gsm.soft').write_text(stanford())
    titles, files = [], []
    for i in range(24):
        prefix = f'Z{i:02}'
        files.append(f'<a href="GSE355553_{prefix}_sample_filtered_feature_bc_matrix.h5">file</a>')
        for j, kind in enumerate(['gene expression', 'antibody-derived tags + hashtags', 'TCR V(D)J']):
            title = f'Participant {prefix}, PBMC and CD4+ T cells, V1 and V2, {kind}'
            batch = 'sequencing batch 2' if defect=='batch' and i==j==0 else 'sequencing batch 1'
            titles.append(soft(2000000+3*i+j, title, {'batch':batch}))
    (root/'GSE355553_gsm.soft').write_text(''.join(titles))
    (root/'berlin.html').write_text('\n'.join(files))
    with gzip.open(root/'GSE355553_TS4_cell_metadata.csv.gz', 'wt') as stream:
        writer = csv.writer(stream)
        writer.writerow(['barcode', 'participant', 'gem_well_file_prefix', 'visit', 'fraction'])
        for i in range(1, 33):
            prefix = f'Z{i:02}'
            person = 'mismatch' if defect=='person' and i==1 else prefix
            for j, (visit, fraction) in enumerate([('V1','PBMC'), ('V2','PBMC'), ('V1','CD4+')]):
                base = 'ACG'[0 if defect=='duplicate' else j]
                writer.writerow([base*16+'-1', person, prefix, visit, fraction])


def test_linked_wells_and_ordered_distinct_visits(tmp_path):
    fixtures(tmp_path)
    wells = keys.berlin_ids(tmp_path)
    assert wells == {f'Z{i:02}':{'A'*16+'-1'} for i in range(1, 24)}
    roster = keys.inventory(tmp_path)
    assert len(roster) == 67
    assert 'Z00' not in roster and 'Z24' not in roster
    assert roster['Z01'] == dict(site='Berlin', person='Z01', visit='V1', rank=0,
                                 batch='sequencing batch 1',
                                 urls={'h5':'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE355nnn/'
                                             'GSE355553/suppl/GSE355553_Z01_sample_filtered_feature_bc_matrix.h5'})
    assert 'GSM1000044' not in roster and 'GSM1000045' not in roster
    a, b = roster['GSM1000000'], roster['GSM1000001']
    assert (a['person'], a['visit'], a['batch'], a['rank']) == ('Fake0','Pre-vaccination','5',0)
    assert b['rank']==7 and b['site']=='Stanford'
    assert set(a['urls']) == {'matrix', 'barcodes', 'features'}
    assert a['urls']['features'].startswith('https://ftp.ncbi.nlm.nih.gov/geo/samples/')


@pytest.mark.parametrize('defect', ['person', 'batch', 'duplicate'])
def test_reject_ambiguous_well(tmp_path, defect):
    fixtures(tmp_path, defect)
    with pytest.raises(ValueError):
        keys.inventory(tmp_path)


@pytest.mark.parametrize('old,new', [('Fake0_slot0','Fake0_slot1'), ('Fake0_slot0','Fake0_other'),
                                      ('Tertiary_Day 1','unknown'), ('ftp.ncbi.nlm.nih.gov','wrong.host'),
                                      ('matrix.mtx.gz','features.tsv.gz')])
def test_reject_ambiguous_stanford(tmp_path, old, new):
    fixtures(tmp_path)
    (tmp_path/'GSE318946_gsm.soft').write_text(stanford().replace(old,new,1))
    with pytest.raises(ValueError):
        keys.inventory(tmp_path)


def test_berlin_exact_adt_pair_only(tmp_path):
    path = tmp_path/'mock.h5'
    labels = ['CD3', 'CD16', *(keys.INPUTS+keys.TARGETS)[::-1]]
    with h5py.File(path, 'w') as archive:
        features = archive.create_group('matrix/features')
        features['id'] = labels
        features['name'] = [k+'_TotalSeqC' for k in labels]
        features['feature_type'] = ['Gene Expression']+['Antibody Capture']*14
    assert keys.markers(path,'Berlin') == (15,list(range(14,1,-1)))
    with h5py.File(path, 'r+') as archive:
        archive['matrix/features/name'][2] = 'CD45RO_TotalSeqC'
    with pytest.raises(ValueError):
        keys.markers(path,'Berlin')


def test_stanford_dictionary_and_duplicate(tmp_path):
    codes = '300475 302643 302847 304255 310947 351352 329955 317451 301067 301855 302259 362557 304157'
    antibodies = ('CD3--UCHT1 CD25--BC96 CD27--O323 CD45RO--UCHL1 CD69--FN50 CD127--A019D5 '
                  'CD279_PD-1--EH12-2H7 CD4--OKT4 CD8--RPA-T8 CD14--M5E2 CD19--HIB19 '
                  'CD56--5-1H11 CD45RA--HI100')
    rows = [f'TotalSeq-{code}\t{name}-TSA\tAntibody Capture\n'
            for code, name in zip(codes.split(),antibodies.split(),strict=True)]
    path = tmp_path/'features.tsv.gz'
    with gzip.open(path,'wt') as stream:
        stream.write('CD4\tCD4\tGene Expression\n')
        stream.writelines(rows)
    assert keys.markers(path,'Stanford') == (14,list(range(1,14)))
    with gzip.open(path,'at') as stream:
        stream.write(rows[0])
    with pytest.raises(ValueError):
        keys.markers(path,'Stanford')
