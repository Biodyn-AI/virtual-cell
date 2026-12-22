"""Small synthetic chain/matrix fixtures; no remote data in tests."""
import hashlib
import importlib.util
import io
from pathlib import Path

import pytest


@pytest.fixture
def extractor():
    path = Path(__file__).resolve().parents[1]/'scripts/extract_dusp6_gse24391.py'
    spec = importlib.util.spec_from_file_location('early_rna', path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def test_chain_blocks_preserve_half_open_intervals_and_handle_reverse_query(extractor):
    forward = 'chain 10 chr12 1000 + 100 130 chr12 2000 + 500 530 1\n30\n'
    blocks = extractor.chain_blocks(forward)
    assert extractor.lift('chr12', 105, 115, '-', blocks) == ['chr12', 505, 515, '-']
    reverse = 'chain 10 chr12 1000 + 100 130 chr7 2000 - 500 530 2\n30\n'
    assert extractor.lift('chr12', 105, 115, '-', extractor.chain_blocks(reverse)) == ['chr7', 1485, 1495, '+']
    with pytest.raises(ValueError, match='UNIQUE_FULL_BLOCK'):
        extractor.lift('chr12', 95, 110, '-', blocks)
    with pytest.raises(ValueError, match='UNIQUE_FULL_BLOCK'):
        extractor.lift('chr12', 105, 115, '-', blocks+blocks)


def test_transcript_exon_exclusion_and_same_strand_other_genes(extractor):
    tx = dict(name='D1', name2='DUSP6', chrom='chr12', strand='-', txStart=100, txEnd=200,
              exonStarts='100,180,', exonEnds='120,200,', exonCount=2)
    alt = dict(tx, name='D2', exonStarts='100,140,180,', exonEnds='120,160,200,', exonCount=3)
    assert extractor.classify(130, 135, tx) == 'intron'
    assert extractor.classify(115, 125, tx) == 'exon_overlap'
    assert extractor.unambiguous_intron(130, 135, '-', [tx, alt])
    assert not extractor.unambiguous_intron(145, 150, '-', [tx, alt])
    other = dict(tx, name='OTHER', name2='OTHER', exonStarts='130,', exonEnds='135,', exonCount=1)
    assert not extractor.unambiguous_intron(130, 135, '-', [tx, alt, other])
    assert extractor.unambiguous_intron(130, 135, '-', [tx, alt, dict(other, strand='+')])


def matrix(m, rows=None, bad_header=False):
    ids = ['GSM'+str(i) for i in range(601318, 601339)]
    if bad_header: ids[0], ids[1] = ids[1], ids[0]
    titles = [('untreated MCF10A cells ' if t == 0 else str(t)+'min EGF treated MCF10A cells ')+str(t)+r
              for t in m.TIMES for r in 'ABC']
    def line(key, values): return key+'\t'+'\t'.join('"'+str(v)+'"' for v in values)+'\n'
    text = line('!Sample_geo_accession', ids)+line('!Sample_title', titles)
    text += line('!Sample_platform_id', ['GPL5188']*21)
    text += line('!Sample_characteristics_ch1', ['treatment time(minutes): '+str(t) for t in m.TIMES for _ in 'ABC'])
    text += line('!Sample_data_processing', ['Plier + lowess']*21)
    text += '!series_matrix_table_begin\n'+line('"ID_REF"', ids)
    rows = rows or [('A', [10, 20, 30]+[40]*18), ('B', [2]*3+[6]*18)]
    for name, values in rows: text += line('"'+name+'"', values)
    return (text+'!series_matrix_table_end\n').encode()


def test_selected_raw_rows_and_linear_intensity_fold_are_complete(extractor):
    payload = matrix(extractor)
    result = extractor.extract(io.BytesIO(payload), ['A', 'B'], expected_rows=2)
    a = result['probes']['A']
    assert a['baseline_intensities'] == [10, 20, 30]
    assert a['fold_of_mean_intensity'] == [1]+[2]*6
    assert a['mean_intensity'] == [20]+[40]*6
    assert a['raw_row_sha256'] == hashlib.sha256(a['raw_row'].encode()).hexdigest()
    assert len(a['intensities']) == 21
    group = extractor.group_summary(result['probes'], ['A', 'B'])
    assert group['median_probe_fold'][1] == pytest.approx(2.5)
    assert group['probe_fold_min'][1] == 2 and group['probe_fold_max'][1] == 3


def test_bad_header_missing_or_duplicate_target_never_promotes(extractor):
    with pytest.raises(ValueError, match='SAMPLE'):
        extractor.extract(io.BytesIO(matrix(extractor, bad_header=True)), ['A', 'B'], expected_rows=2)
    with pytest.raises(ValueError, match='COMPLETE_SELECTED'):
        extractor.extract(io.BytesIO(matrix(extractor)), ['MISSING'], expected_rows=2)
    body = matrix(extractor, [('A', [1]*21), ('A', [2]*21)])
    with pytest.raises(ValueError, match='DUPLICATE_SELECTED'):
        extractor.extract(io.BytesIO(body), ['A'], expected_rows=2)


def test_nonpositive_baseline_is_retained_and_unscorable_without_repair(extractor):
    result = extractor.extract(io.BytesIO(matrix(extractor, [('A', [0]*3+[2]*18)])), ['A'], expected_rows=1)
    assert result['probes']['A']['baseline_intensities'] == [0, 0, 0]
    assert result['probes']['A']['fold_of_mean_intensity'] == [None]*7
    assert extractor.group_summary(result['probes'], ['A'])['median_probe_fold'] == [None]*7
