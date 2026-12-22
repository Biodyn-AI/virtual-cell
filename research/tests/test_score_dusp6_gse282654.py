"""Manufactured counts only; no GEO outcomes, network, or persistent inputs."""
import csv
import gzip
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path

import pytest


@pytest.fixture
def scorer():
    path = Path(__file__).resolve().parents[1] / 'scripts/score_dusp6_gse282654.py'
    spec = importlib.util.spec_from_file_location('gse282654_scorer', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def matrix(scorer, rows=None):
    if rows is None:
        rows = [('ENSG00000000001', 'H1', [10, 20, 40, 10, 20, 40]),
                ('ENSG00000000002', 'H2', [20, 40, 80, 20, 40, 80]),
                ('ENSG00000000003', 'H3', [30, 60, 120, 30, 60, 120]),
                ('ENSG00000139318', 'DUSP6', [10, 20, 40, 20, 40, 80])]
    stream = io.StringIO(newline='')
    writer = csv.writer(stream, lineterminator='\n')
    writer.writerow(scorer.HEADER)
    for gene, symbol, counts in rows:
        chosen = dict(zip(scorer.SELECTED_COLUMNS, counts))
        writer.writerow([gene, symbol, 'protein_coding',
                         *[chosen.get(name, 'CLOSED_OTHER_GROUP') for name in scorer.HEADER[3:]]])
    return stream.getvalue().encode()


def test_primary_header_and_six_samples_are_explicit(scorer):
    header = (','.join(scorer.HEADER) + '\n').encode()
    assert len(header) == 701
    assert hashlib.sha256(header).hexdigest() == '57c36b8b41f80ce00fb9987d4aa903794e52e876b89914df2281210b5685a211'
    assert [row['GSM'] for row in scorer.SAMPLES] == [
        'GSM8648211', 'GSM8648220', 'GSM8648229',
        'GSM8648212', 'GSM8648221', 'GSM8648230']
    assert len(set(scorer.SELECTED_COLUMNS)) == 6


def test_six_sample_median_ratios_and_descriptive_skill(scorer):
    result = scorer.score_csv(matrix(scorer), 0.5)
    assert result['observed_log2_EGF_over_PBS'] == pytest.approx(1.)
    assert list(result['size_factors'].values()) == pytest.approx([.5, 1, 2, .5, 1, 2])
    assert result['normalized_group_means']['PBS'] == pytest.approx(20)
    assert result['normalized_group_means']['EGF'] == pytest.approx(40)
    assert result['null_log2'] == 0
    assert result['model_absolute_error_log2'] == pytest.approx(.5)
    assert result['null_absolute_error_log2'] == pytest.approx(1.)
    assert result['absolute_error_skill_log2'] == pytest.approx(.5)
    assert result['p_value'] is None and result['pseudocount'] is None
    assert result['normalization_genes'] == 4
    assert 'raw_counts' not in result


def test_fractional_estimates_not_rounded_and_zero_rows_excluded(scorer):
    rows = [('ENSG00000000001', 'H1', [.5, 1, 2, .5, 1, 2]),
            ('ENSG00000000002', 'H2', [1, 2, 4, 1, 2, 4]),
            ('ENSG00000000003', 'ZERO', [0, 0, 1, 0, 0, 1]),
            ('ENSG00000139318.14', 'DUSP6', [.25, .5, 1, .5, 1, 2])]
    result = scorer.score_csv(matrix(scorer, rows), 1.)
    assert result['normalization_genes'] == 3
    assert result['observed_log2_EGF_over_PBS'] == pytest.approx(1.)
    assert result['target_ensembl_gene_id'] == 'ENSG00000139318.14'


def test_even_median_is_taken_on_log_ratios(scorer):
    factors = scorer.median_ratio_factors([[1., 4.], [1., 16.]])
    assert factors == pytest.approx([1 / math.sqrt(8), math.sqrt(8)])


@pytest.mark.parametrize('counts', [[0]*6, [-1, 1, 1, 1, 1, 1],
                                   [float('nan')]*6, [float('inf')]*6])
def test_invalid_or_unscorable_counts_fail_without_pseudocount(scorer, counts):
    rows = [('ENSG00000139318', 'DUSP6', counts)]
    with pytest.raises(ValueError):
        scorer.score_csv(matrix(scorer, rows), 0.)


def test_target_zero_group_mean_is_unscorable(scorer):
    rows = [('ENSG00000000001', 'H', [1]*6),
            ('ENSG00000139318', 'DUSP6', [0, 0, 0, 1, 1, 1])]
    with pytest.raises(ValueError, match='POSITIVE_GROUP_MEANS'):
        scorer.score_csv(matrix(scorer, rows), 0.)


def test_one_zero_sample_is_retained_when_group_mean_positive(scorer):
    rows = [('ENSG00000000001', 'H', [1]*6),
            ('ENSG00000139318', 'DUSP6', [0, 1, 2, 1, 1, 1])]
    assert scorer.score_csv(matrix(scorer, rows), 0.)['observed_log2_EGF_over_PBS'] == pytest.approx(0.)


@pytest.mark.parametrize('gene,symbol', [('ENSG00000000001', 'DUSP6'),
                                      ('ENSG00000139318', 'OTHER')])
def test_gene_id_and_symbol_must_agree(scorer, gene, symbol):
    with pytest.raises(ValueError, match='DUSP6_IDENTITY'):
        scorer.score_csv(matrix(scorer, [(gene, symbol, [1]*6)]), 0.)


def test_duplicate_versioned_gene_cannot_be_summed_or_selected(scorer):
    rows = [('ENSG00000139318.1', 'DUSP6', [1]*6),
            ('ENSG00000139318.2', 'DUSP6', [2]*6)]
    with pytest.raises(ValueError, match='UNIQUE_GENE'):
        scorer.score_csv(matrix(scorer, rows), 0.)


def test_all_rows_are_checked_even_after_target_and_header_is_fixed(scorer):
    body = matrix(scorer)
    for bad in (body.replace(b'hgnc_symbol', b'gene_symbol', 1), body + b'bad,row\n'):
        with pytest.raises(ValueError):
            scorer.score_csv(bad, 0.)


@pytest.mark.parametrize('prediction', [True, float('nan'), float('inf'), '0'])
def test_prediction_is_not_fitted_or_coerced(scorer, prediction):
    with pytest.raises(ValueError, match='PREDICTION'):
        scorer.score_csv(matrix(scorer), prediction)


def test_null_error_zero_has_defined_absolute_skill(scorer):
    rows = [('ENSG00000139318', 'DUSP6', [1]*6)]
    result = scorer.score_csv(matrix(scorer, rows), .25)
    assert result['observed_log2_EGF_over_PBS'] == 0
    assert result['absolute_error_skill_log2'] == -.25
    assert result['relative_absolute_error_skill'] is None


def test_gzip_bound_is_complete_or_false(scorer):
    body = matrix(scorer)
    assert scorer.unpack_counts(gzip.compress(body), len(body)) == body
    with pytest.raises(ValueError, match='EXPANDED_CAP'):
        scorer.unpack_counts(gzip.compress(body), len(body)-1)
    with pytest.raises((ValueError, EOFError, gzip.BadGzipFile)):
        scorer.unpack_counts(gzip.compress(body)[:-1], len(body))


def test_lock_requires_exact_contract_authorization_and_hash(scorer):
    lock = {'schema': 'dusp6_gse282654_lock_v1', 'status': 'LOCKED',
            'outcome_access_authorized': True, 'prediction_log2_EGF_over_PBS': .1,
            'analysis_contract': scorer.analysis_contract()}
    body = json.dumps(lock, sort_keys=True).encode()
    assert scorer.validate_lock(body, hashlib.sha256(body).hexdigest()) == .1
    with pytest.raises(ValueError, match='LOCK_SHA'):
        scorer.validate_lock(body, '0'*64)
    lock['analysis_contract']['normalization'] = 'TPM'
    bad = json.dumps(lock).encode()
    with pytest.raises(ValueError, match='LOCK_CONTRACT'):
        scorer.validate_lock(bad, hashlib.sha256(bad).hexdigest())


def test_primary_metadata_ids_groups_and_biosamples_are_checked(scorer):
    series = ('^SERIES = GSE282654\n!Series_geo_accession = GSE282654\n'
              '!Series_platform_id = GPL16791\n!Series_pubmed_id = 41054517\n'
              '!Series_overall_design = RNA-seq 24 hours after ligand treatment.\n' +
              ''.join('!Series_sample_id = GSM'+str(i)+'\n' for i in range(8648210, 8648237)))
    samples = {}
    for row in scorer.SAMPLES:
        samples[row['GSM']] = ('^SAMPLE = '+row['GSM']+'\n!Sample_geo_accession = '+row['GSM']+
            '\n!Sample_title = MCF10A_'+row['group']+'_Replicate'+str(row['replicate'])+
            '\n!Sample_source_name_ch1 = MCF10A\n!Sample_series_id = GSE282654\n'
            '!Sample_description = Library name: Sample'+row['column'].rsplit('_S', 1)[1]+
            '\n!Sample_description = '+row['column']+'\n'
            '!Sample_characteristics_ch1 = treatment: '+('PBS' if row['group']=='PBS' else '10ng/mL EGF')+
            '\n!Sample_relation = BioSample: https://www.ncbi.nlm.nih.gov/biosample/'+row['BioSample']+
            '\n!Sample_relation = SRA: https://www.ncbi.nlm.nih.gov/sra?term='+row['SRX']+
            '\n!Sample_data_processing = Kallisto (v. 0.46.2), GENCODE V24, tximport (v. 1.8.0), estimated counts\n')
    assert scorer.verify_geo_metadata(series, samples)['selected_samples'] == 6
    bad = dict(samples)
    bad['GSM8648212'] = bad['GSM8648212'].replace('treatment: 10ng/mL EGF', 'treatment: PBS')
    with pytest.raises(ValueError):
        scorer.verify_geo_metadata(series, bad)
    bad = dict(samples)
    bad['GSM8648212'] = bad['GSM8648212'].replace('RNA200630LH_1_EGF_S3', 'RNA200630LH_2_EGF_S12')
    with pytest.raises(ValueError, match='COLUMN_DESCRIPTION'):
        scorer.verify_geo_metadata(series, bad)


def test_valid_non_target_gencode_identifiers_do_not_filter_reference_genes(scorer):
    rows = [('ENSGR0000229233.1', 'R', [1]*6),
            ('ENSG00000228572.7_PAR_Y', 'Y', [1]*6),
            ('ENSG00000139318', 'DUSP6', [1, 1, 1, 2, 2, 2])]
    result = scorer.score_csv(matrix(scorer, rows), 1.)
    assert result['normalization_genes'] == 3
    assert result['observed_log2_EGF_over_PBS'] == pytest.approx(1.)


def test_all_six_normalized_values_and_nine_fixed_factor_omissions(scorer):
    rows = [('ENSG00000000001', 'H1', [10, 20, 40, 10, 20, 40]),
            ('ENSG00000000002', 'H2', [20, 40, 80, 20, 40, 80]),
            ('ENSG00000000003', 'H3', [30, 60, 120, 30, 60, 120]),
            ('ENSG00000139318', 'DUSP6', [10, 21, 39, 22, 38, 88])]
    result = scorer.score_csv(matrix(scorer, rows), .1)
    normalized = [r['normalized_estimated_counts'] for r in result['normalized_DUSP6_samples']]
    assert normalized == pytest.approx([20, 21, 19.5, 44, 38, 44])
    expected = [math.log2(sum(normalized[3+k] for k in range(3) if k != j)/2)-
                math.log2(sum(normalized[k] for k in range(3) if k != i)/2)
                for i in range(3) for j in range(3)]
    assert [r['observed_log2_EGF_over_PBS'] for r in result['leave_one_per_group']] == pytest.approx(expected)
    assert result['leave_one_per_group_range_log2'] == pytest.approx({'minimum': min(expected), 'maximum': max(expected)})
    assert result['leave_one_per_group_complete'] is result['leave_one_per_group_factors_fixed'] is True


def test_unscorable_omission_is_explicit_not_a_truncated_range(scorer):
    rows = [('ENSGR0000229233.1', 'R', [1]*6),
            ('ENSG00000139318', 'DUSP6', [0, 0, 1, 1, 1, 1])]
    result = scorer.score_csv(matrix(scorer, rows), 0.)
    assert len(result['leave_one_per_group']) == 9
    assert result['leave_one_per_group_complete'] is False
    assert result['leave_one_per_group_range_log2'] is None
    assert sum(r['observed_log2_EGF_over_PBS'] is None for r in result['leave_one_per_group']) == 3


def test_metadata_mode_never_reads_an_outcome(scorer, monkeypatch, capsys):
    class ClosedInput:
        def read(self, *args):
            raise AssertionError('outcome stdin closed')
    monkeypatch.setattr(scorer.sys, 'stdin', ClosedInput())
    assert scorer.main(['--metadata']) == 0
    assert json.loads(capsys.readouterr().out)['series'] == 'GSE282654'
