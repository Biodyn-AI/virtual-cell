import io
import pytest
from scripts.protein1107 import panel, matrix_shape, route


def test_exact_aliases():
    p=panel(['CD3','CD4','CD8a','CD127','CD279','CD56 (NCAM)','PD-1','CD19','CD45RO','CD45','CD3e','CD80','CD25','CD14','CD27'])
    assert p['missing']==['CD45RA'] and p['duplicated']==['CD279']
    assert panel(['CD4+','CD45RA','CD45RA','CD8B','CD127'])['duplicated']==['CD45RA']


def test_mtx_stops_before_values():
    f=io.BytesIO(b'%%MatrixMarket matrix coordinate integer general\n% comment\n22 1000 90\nDO NOT READ\n')
    assert matrix_shape(f)==[22,1000]
    assert f.readline()==b'DO NOT READ\n'
    with pytest.raises(ValueError):
        matrix_shape(io.BytesIO(b'bad\n'))


@pytest.mark.parametrize('bad',['GSE183716_RAW.tar','GSE183716_contigs.csv.gz','../GSE144434.tsv.gz','GSE183716_a.fastq.gz'])
def test_block_archives_and_contigs(bad):
    with pytest.raises(ValueError):
        route('GSE183716',bad)


def test_clones_but_not_gene_suffixes():
    p=panel(['CD279:EH12-1-PDCD1-AHS0014-pAbO','CD8:SK1-CD8A-AHS0228-pAbO',
             'CD127-IL7R-AHS0028-pAbO','CD4-TotalSeqB0072_C0072','CD14_Ab','CD3E'])
    assert set(p['present'])=={'CD279','CD8','CD127','CD4','CD14'}


def test_geo_matrix_route():
    assert route('GSE213282','GSE213282_matrix.mtx.gz').endswith('/GSE213nnn/GSE213282/suppl/GSE213282_matrix.mtx.gz')


def test_antibody_column_excludes_similar_rna(tmp_path):
    import h5py
    from scripts.protein1107 import technical
    path=tmp_path/'panel.h5'
    with h5py.File(path,'w') as f:
        m=f.create_group('matrix')
        m.create_dataset('shape',data=[4,99])
        feat=m.create_group('features')
        feat.create_dataset('name',data=[b'CD14',b'CD4',b'CD45RA',b'CD45RA'])
        feat.create_dataset('feature_type',data=[b'Gene Expression',b'Antibody Capture',b'Antibody Capture',b'Antibody Capture'])
        m['data']=h5py.ExternalLink('must_not_follow.h5','/values')
    check=technical(path)
    assert check['shape']==[4,99]
    assert check['panel']['present']==['CD4','CD45RA']
    assert check['panel']['duplicated']==['CD45RA']


def test_ambiguous_matrix_assignment_fails():
    from scripts.protein1107 import link
    with pytest.raises(ValueError):
        link({'A_matrix.mtx.gz':dict(shape=[5,9]),'A_features.tsv.gz':dict(features=4)})


def test_display_and_id_must_not_silently_replace_each_other(tmp_path):
    import gzip
    from scripts.protein1107 import technical
    path=tmp_path/'panel_features.tsv.gz'
    with gzip.open(path,'wt') as f:
        f.write('anti-human_CD8\tCD86\tAntibody Capture\nanti-human_CD127\tIL-7Ra\tAntibody Capture\n')
    check=technical(path)
    assert 'CD8' in check['panel']['missing']
    assert 'CD8' in check['identifier_panel']['present']
    assert 'CD127' in check['panel']['present']
    assert 'CD127' in panel(['CD127_IL-7Ra_TotalSeqC'])['present']


def test_alias_study_deduplication():
    from scripts.protein1107_catalog import overlaps
    def series(s,project,ids):
        return dict(samples=[dict(accession=q) for q in s],bioproject=project,pubmedids=ids)
    entries=dict(a=series(['S1'],'P1',['J1']), b=series(['S1'],'P2',[]),
                 c=series(['S4'],'P1',[]),d=series(['S2'],'P2',['J1']))
    assert overlaps('a',entries)=={'b':['sample'],'c':['project'],'d':['publication']}
