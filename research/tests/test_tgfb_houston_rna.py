import io
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from quantify_tgfb_houston_rna import collect_bus, split_spots


def test_physical_reads_keep_technical_barcode_and_cdna():
    records = b''.join(b'@SRR1.7/'+str(i).encode()+b'\n'+base*length+b'\n+\n'+b'I'*length+b'\n'
                       for i, base, length in ((1,b'A',8),(2,b'C',28),(3,b'G',91)))
    barcode, cdna = io.BytesIO(), io.BytesIO()
    split_spots(io.BytesIO(records), (barcode, cdna), 'SRR1', 7, 7)
    assert barcode.getvalue().splitlines()[1] == b'C'*28
    assert cdna.getvalue().splitlines()[1] == b'G'*91
    with pytest.raises(ValueError):
        split_spots(io.BytesIO(records.replace(b'@SRR1.7/3',b'@SRR1.6/3')),
                    (io.BytesIO(),io.BytesIO()),'SRR1',7,7)


def test_bus_retains_exact_author_barcodes_collapses_duplicate_umis_and_excludes_multigene_hits():
    def rec(barcode, umi, group):
        return struct.pack('<QQiIII', barcode, umi, group, 1, 0, 0)
    bus = io.BytesIO(b'BUS\0'+struct.pack('<IIII',1,16,10,0)
                     +rec(8,1,0)+rec(8,1,0)+rec(8,3,0)+rec(99,1,0)+rec(8,2,1))
    reads, molecules, qc = collect_bus(bus, ['ENSG1', None], {8}, 10)
    assert reads == {'ENSG1':3}
    assert molecules == {('ENSG1',8,1),('ENSG1',8,3)}
    assert qc['mapped_records'] == 5
    assert qc['barcode_matched'] == 4
    assert qc['assigned_reads'] == 3


def test_matched_fold_uses_own_batch_control_and_rejects_below_floor():
    from score_tgfb_houston_rna import observed_fold
    assert observed_fold(20,40,1,2) == 0
    assert observed_fold(100,9,1,1) is None
    assert observed_fold(10,20,1,1) == pytest.approx(0.9652346)


def test_ambiguous_barcodes_or_umi_bases_do_not_become_valid_bus_codes(tmp_path):
    import gzip
    from quantify_tgfb_houston_rna import clean_barcodes
    paths=[tmp_path/n for n in ('barcode.gz','rna.gz')]
    with gzip.open(paths[0],'wt') as barcode, gzip.open(paths[1],'wt') as cdna:
        for i,seq in enumerate(('A'*26,'A'*16+'N'*10, 'C'*26)):
            barcode.write(f'@s.{i}/2\n{seq}\n+\n'+'I'*26+'\n')
            cdna.write(f'@s.{i}/3\nGGGG\n+\nIIII\n')
    clean=[tmp_path/n for n in ('filtered1.gz','filtered2.gz')]
    assert clean_barcodes(paths,clean,{'A'*16},10)==1
    with gzip.open(clean[1],'rt') as stream:
        assert stream.read().splitlines()==['@s.0/3','GGGG','+','IIII']


def test_block_coverage_counts_cells_instead_of_fragment_copies(tmp_path):
    import gzip
    from score_tgfb_houston_rna import barcode_coverage
    paths=[]
    for block,sequences in enumerate((['A'*26,'A'*26],['C'*26,'A'*16+'N'*10])):
        path=tmp_path/f'block{block}.gz'
        with gzip.open(path,'wt') as out:
            for i,seq in enumerate(sequences):
                out.write(f'@s.{i}/2\n{seq}\n+\n'+'I'*26+'\n')
        paths.append(path)
    assert barcode_coverage(paths,{'A'*16,'C'*16},10)=={'per_block':[1,1],'union':2,'all_blocks':0}


def test_full_depth_keys_are_global_across_batches_and_unassigned_equivalences_drop():
    from quantify_tgfb_houston_full import assigned_keys, molecule_counts_by_omission
    import numpy as np
    # Two cell identities, two genes, molecular duplicates in two distinct input fractions.
    barcode=np.array([10,10,30,10,10],dtype=np.uint64)
    umi=np.array([5,5,5,8,2],dtype=np.uint64)
    ec=np.array([0,0,0,1,2])
    keys=assigned_keys(barcode,umi,ec,np.array([10,30],dtype=np.uint64),np.array([0,1,-1]))
    reads=np.bincount((keys>>np.uint64(36)).astype(int),minlength=2)
    assert list(reads)==[3,1]
    assert list(molecule_counts_by_omission([np.unique(keys),np.unique(keys[:2])],2)[-1])==[2,1]


def test_full_quarter_omission_keeps_a_shared_molecule_if_any_other_quarter_has_it():
    import numpy as np
    from quantify_tgfb_houston_full import molecule_counts_by_omission
    quarters=[np.array(x,dtype=np.uint64) for x in ([1,2],[2,3],[3],[4])]
    values=molecule_counts_by_omission(quarters,1)
    assert {omit:v.tolist() for omit,v in values.items()}=={-1:[4],0:[3],1:[4],2:[4],3:[3]}


def test_houston_conditioning_has_no_target_leakage_and_clips_external_state():
    from score_tgfb_houston_emt import measured_state
    markers={'FN1':'e1','CDH2':'e2','CDH1':'e3','EPCAM':'e4'}
    changes={'FN1':3.,'CDH2':4.,'CDH1':-2.,'EPCAM':-5.}
    assert measured_state(markers,{'MYC':'e5'},changes,2.5)==2.5
    with pytest.raises(ValueError):
        measured_state(markers,{'alias':'e1'},changes,2.5)


def test_nested_depth_check_uses_each_gene_and_unit():
    from score_tgfb_houston_rna import check_nested_counts
    small={'reads':{'A':3},'umi':{'A':1}}
    middle={'reads':{'A':7,'B':1},'umi':{'A':4}}
    large={'reads':{'A':8,'B':4},'umi':{'A':4,'B':1}}
    assert check_nested_counts(small,middle,large)=={'reads':[3,8,12],'umi':[1,4,5]}
    with pytest.raises(ValueError):
        check_nested_counts(small,{'reads':{'A':2},'umi':{'A':1}},large)


def test_full_receipts_reject_offsetting_duplicate_and_missing_spots():
    from score_tgfb_houston_rna import verify_full_coverage
    first = dict(first=1, last=2, spots=2, segments=[dict(first=1, last=2, spots=2)])
    second = dict(first=3, last=4, spots=2, segments=[dict(first=3, last=3, spots=1), dict(first=4, last=4, spots=1)])
    verify_full_coverage([first, second], 4)
    # The total remains four even though spot 3 is counted twice and spot 4 is absent.
    duplicate = {**second, 'segments': [second['segments'][0], second['segments'][0]]}
    with pytest.raises(ValueError):
        verify_full_coverage([first, duplicate], 4)
