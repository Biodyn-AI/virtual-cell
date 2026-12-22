from scripts import protein1076_sources as source


def test_catalog_is_closed_to_unassigned_people_and_rna():
    names = ['GSM5123955_adt_counts.csv.gz','GSM5123955_rna_counts.h5',
             'GSM8652070_processed_adt.h5ad','GSM8652072_processed_adt.h5ad',
             'GSM4732114_CITE_ADT.tsv.gz','GSM5065529_ADT_allCounts.mtx.gz']
    catalog = '\n'.join('!Sample_supplementary_file_1 = ftp://ftp.ncbi.nlm.nih.gov/geo/samples/'+s[:10]+'/suppl/'+s
                        for s in names)
    assert [s.split('/')[-1] for s in source.select(catalog)] == [names[i] for i in [0,2,4,5]]

import numpy as np
import pytest
from scripts import protein1076_counts as counts


def test_reagent_mapping_does_not_confuse_cd3_and_cd30():
    h = ['CD3.1','CD3.2','CD30','CD4-1','CD4-2','CD8','CD8a','CD56(NCAM)','CD45RO','CD14_protein']
    assert counts.mapping(h)==[[0,1],[],[],[],[],[3,4],[5,6],[9],[],[7],[]]
    assert counts.mapping(['CD19','CD45RA','CD27'])[10]==[1]


def test_counts_modes_agree_and_missing_markers_are_nan(tmp_path):
    import gzip
    path = tmp_path/'a.tsv.gz'
    with gzip.open(path,'wt') as f:
        f.write('barcode\tCD3.1\tCD3.2\tCD19\tCD30\na\t1\t2\t4\t8\nb\t0\t0\t7\t9\n')
    x,total,labels = counts.table(path)
    assert np.isnan(x[:,1]).all() and len(labels[0])==2
    np.testing.assert_array_equal(x[:,0],[3,0])
    np.testing.assert_array_equal(total,[15,16])
    m = tmp_path/'a.mtx.gz'
    with gzip.open(m,'wt') as f:
        f.write('%%MatrixMarket matrix coordinate real general\n%\n2 4 6\n1 1 1\n1 2 2\n1 3 4\n1 4 8\n2 3 7\n2 4 9\n')
    with gzip.open(tmp_path/'a.proteins.txt.gz','wt') as f:
        f.write('CD3-1\nCD3-2\nCD19\nCD30\n')
    y,t,_ = counts.matrix(m)
    np.testing.assert_array_equal(y,x)
    np.testing.assert_array_equal(t,total)


def test_filter_preserves_measured_zeros_and_excludes_non_counts():
    x = np.zeros((5,11))
    x[:,1] = np.nan
    x[0,2] = .5
    with pytest.raises(ValueError):
        counts.select(x,np.ones(5),limit=2)
    x[0,2] = 0.
    x[:,0] = np.arange(5)
    y = counts.select(x,np.array([25,5,39,99,51]),limit=2)
    np.testing.assert_array_equal(sorted(y[:,0]),[3,4])
