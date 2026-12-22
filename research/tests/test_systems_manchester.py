"""Synthetic reference extraction only. No real assays or forecast outcomes."""
import csv
import gzip

import numpy as np
import pytest

from scripts import systems_manchester as ref


def test_registered_protocol_and_manifest_order():
    assert ref.digest(ref.REPO/'docs/systems_manchester_plan.md')==ref.PLAN
    manifest = dict(study='E-MTAB-9881',accessions=ref.RUNS,titles=ref.TITLES,genes=61583,
                    table_sha256=ref.TABLES,index_metadata_sha256=ref.PINS['whole-libraries/index.json'],
                    library_abundance_sha256=dict.fromkeys(ref.RUNS,'test'))
    samples = dict(zip(ref.RUNS,ref.TITLES))
    ref.check_labels(manifest,samples)
    for wrong in [dict(titles=ref.TITLES[::-1]),dict(accessions=ref.RUNS[::-1]),dict(study='OTHER'),
                  dict(genes=10),dict(table_sha256={})]:
        with pytest.raises(ValueError):
            ref.check_labels({**manifest,**wrong},samples)
    with pytest.raises(ValueError):
        ref.check_labels(manifest,{**samples,ref.RUNS[0]:ref.TITLES[1]})


def test_matrix_alignment_and_order_validation(tmp_path):
    path = tmp_path/'sample.tsv.gz'

    def write(run,keys):
        with gzip.open(path,'wt') as stream:
            out = csv.writer(stream,delimiter='\t')
            out.writerow(['ensembl_gene_id',*run])
            for i,g in enumerate(keys):
                out.writerow([g]+[i+1]*12)

    write(ref.RUNS,['b','a'])
    symbols,values = ref.read_matrix(path,ref.digest(path))
    assert symbols==['b','a']
    np.testing.assert_array_equal(values[:,0],[1.,2.])
    with pytest.raises(ValueError):
        ref.read_matrix(path,'wrong')
    for runs,keys in [(ref.RUNS[::-1],['a','b']),(ref.RUNS,['a','a'])]:
        write(runs,keys)
        with pytest.raises(ValueError):
            ref.read_matrix(path,ref.digest(path))


def test_identity_projection_requires_full_unique_stable_ids():
    genes = ['AAA','BBB']
    assert ref.align(genes,{'id1':'BBB','id2':'AAA'},{'id1','id2'})==['id2','id1']
    for mapping,universe in [({'id1':'AAA'},{'id1','id2'}),
                             ({'id1':'AAA','id2':'BBB'},{'id1'}),
                             ({'id1':'AAA','id2':'AAA','id3':'BBB'},{'id1','id2','id3'})]:
        with pytest.raises(ValueError):
            ref.align(genes,mapping,universe)


def test_fractions_guide_weighting_threshold_and_transcriptome_normalization():
    # A majority of non-panel genes follows one library-specific exposure.
    factors = np.tile([1.,2.],6)
    tpm = np.ones((13,12))*factors
    counts = np.full((13,12),120.)*factors
    tpm[0] *= np.array([1.,3.,4.,12.,1.,1.,4.,4., 1.,.25,4.,8.])
    counts[0] *= np.array([1.,1.,4.,4.,1.,1.,.5,.5, 1.,4.,2.,.25])
    counts[1,0] = 10.
    counts[2,0] = 9.9999
    tpm[3,9] = 0.      # Missing NT2 post time erases the entire balanced curve.
    tpm[4,0] = 0.      # One missing NT1 replicate leaves its arithmetic mean positive.
    values = ref.curves(tpm,counts,np.array([0,1,2,3,4]))
    assert tuple(values)==ref.VIEWS
    np.testing.assert_allclose(values['y_nt1'][0],[2.,-1.,1.],atol=1e-14)
    np.testing.assert_allclose(values['y_nt2'][0],[-2.,2.,3.],atol=1e-14)
    np.testing.assert_allclose(values['y'][0],[0.,.5,2.],atol=1e-14)
    np.testing.assert_allclose(values['y_counts'][0],[2.,.5,-1.5],atol=1e-14)
    assert np.isfinite(values['y'][1]).all()
    assert np.isfinite(values['y_finite'][2]).all()
    for name in set(ref.VIEWS)-{'y_finite'}:
        assert np.isnan(values[name][2]).all()
    assert np.isnan(values['y_finite'][3]).all() and np.isnan(values['y_nt2'][3]).all()
    assert np.isfinite(values['y_nt1'][3]).all()
    assert np.isfinite(values['y'][4]).all()
    assert not np.allclose(values['y_unscaled'][0],values['y'][0])


def test_scalar_factor_even_log_median_and_zero_omission():
    matrix = np.ones((3,12))
    matrix[0,0] = 16.
    matrix[2,0] = 0.
    expected = np.full(12,2.**(-1/6))
    expected[0] *= 4.
    np.testing.assert_allclose(ref.scales(matrix),expected)


def test_impossible_gene_labels_and_mask_enforcement():
    with pytest.raises(ValueError):
        ref.curves(np.ones((3,12)),np.ones((4,12)),np.arange(3))
    with pytest.raises(ValueError):
        ref.curves(np.ones((3,12)),np.ones((3,12)),np.array([1,1]))
