from pathlib import Path
import sys
import gzip
from hashlib import sha256
import json
import math

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from foxo3_locus_assignment import canonical, indexed_sequence, lookup_kmers, transcript_windows


def test_seed_inventory_excludes_ambiguous_bases_and_matches_reverse_complements():
    assert canonical('AGC')==canonical('GCT')
    assert indexed_sequence('C'+'A'*10)=='C'
    assert indexed_sequence('CUAAA')=='CTAAA'
    refs={'a1':'AGCAT','a2':'TGCA','b':'GCTCT','unrelated':'ACTGG'}
    owners=lookup_kmers({'a1':refs['a1']},refs.items(),3)
    assert owners==lookup_kmers({'a1':refs['a1']},refs.items(),3,fast=False)
    assert owners[canonical('AGC')]=={'a1','b'}
    assert owners[canonical('CAT')]=={'a1'}


def test_read_intersection_resolves_even_when_no_individual_kmer_does():
    # AAA and AAC separately occur elsewhere. Only the focal transcript has both.
    tx={'a':'AAAC','b':'AAAT','c':'CAAC'}
    owners=lookup_kmers({'a':tx['a']},tx.items(),3)
    report=transcript_windows('a',tx['a'],owners,{'a':'A','b':'B','c':'C'},'B',3,4,[4])
    single=report['single_end']
    assert single['starts']==1 and single['unique_marker']==0 and single['single_locus_compatible']==1
    assert single['paralogue_compatible']==0


def test_paired_ends_do_not_count_a_discriminating_unsequenced_middle():
    tx={'a':'AAACCCGGG','b':'AAATTTGGG'}
    owners=lookup_kmers({'a':tx['a']},tx.items(),3)
    mapping={'a':'A','b':'B'}
    report=transcript_windows('a',tx['a'],owners,mapping,'B',3,3,[9,20])
    assert report['paired_end']['9']=={'starts':1,'unique_marker':0,'single_locus_compatible':0,'paralogue_compatible':1}
    assert report['paired_end']['20']['starts']==0
    assert report['single_end']['unique_marker']>0
    with pytest.raises(ValueError):
        transcript_windows('a','AAAA',owners,mapping,'B',3,2,[4])


def test_pool_sensitivity_preserves_zero_reference_and_offsets_redistribution(tmp_path,monkeypatch):
    import foxo3_locus_assignment as locus
    from export_carrera_gene_matrix import save_gene_matrix

    a=[100,100,80,80,60,60,40,40,100,80,60,40]
    matrix={locus.GENES['FOXO3']:a,locus.GENES['FOXO3B']:[100-x for x in a]}
    matrix.update({f'housekeeping{i}':[i+1]*12 for i in range(4)})
    manifest=tmp_path/'gene-matrix-manifest.json'
    manifest.write_text(json.dumps({'study':'test'}))
    review={'manifest_sha256':sha256(manifest.read_bytes()).hexdigest(),'table_sha256':{},
            'genes':{'FOXO3':{'observed_log2':[math.log2(v) for v in (1,.8,.6,.4)]}}}
    for filename in ('transcript_summed_TPM.tsv.gz','estimated_fragment_counts.tsv.gz'):
        save_gene_matrix(tmp_path/filename,locus.RUNS,matrix)
        review['table_sha256'][filename]=sha256((tmp_path/filename).read_bytes()).hexdigest()
    (tmp_path/'carrera_independent_score_review.json.gz').write_bytes(gzip.compress(json.dumps(review).encode()))
    monkeypatch.setattr(locus,'RESULTS',tmp_path)
    checks=locus.stock_sensitivity(tmp_path)
    for view in checks['normalizations'].values():
        curve=view['guides']['guide_balanced']
        assert curve['FOXO3B']==[None]*4 and curve['pooled']==[0.]*4
        assert curve['pool_minus_FOXO3'][-1]==pytest.approx(-math.log2(.4))
        assert view['FOXO3B_share'][-1]==pytest.approx(.6)
    named=locus.stock_sensitivity(tmp_path,{'FOXO3':locus.GENES['FOXO3'],'alternative':locus.GENES['FOXO3B']})
    assert named['normalizations']['primary']['alternative_share']==checks['normalizations']['primary']['FOXO3B_share']


def test_read_final_log_fragment_means_requires_the_correct_run_and_count():
    from foxo3_locus_assignment import library_geometry
    log=['[quant] will process pair 1: /work/ERR4970268-fifo-test/mate1.fq',
         '[quant] estimated average fragment length: 209.3','ERR4970268 24002711 89.6']
    assert library_geometry(log)=={'ERR4970268':{'mean_fragment_bp':209.3,'completed_pairs':24002711}}
    with pytest.raises(ValueError):
        library_geometry(log[:2]+['ERR4970269 20 89.6'])
    with pytest.raises(ValueError):
        library_geometry(log[:2])


def test_isoform_totals_cover_both_loci_and_reject_allocation_mismatch():
    from foxo3_locus_assignment import check_isoform_totals
    import numpy as np
    assignment={'A1':'A','A2':'A','B1':'B'}
    sample={'A1':np.array([.2,4.5]),'A2':[.3,1.5],'B1':[0.,2.]}
    expected={'A':[.5,6.],'B':[0.,2.]}
    assert check_isoform_totals(assignment,sample,expected)<1e-12
    expected['B']=[0.,3.]
    with pytest.raises(ValueError,match='gene aggregate'):
        check_isoform_totals(assignment,sample,expected)
