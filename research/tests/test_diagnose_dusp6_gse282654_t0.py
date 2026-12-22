"""Synthetic post-primary diagnostic; never fetch expression in tests."""
import csv
import importlib.util
import io
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT/'scripts'/name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def modules():
    return load('diagnose_dusp6_gse282654_t0.py'), load('score_dusp6_gse282654.py')


def matrix(diagnostic, scorer, target=None):
    stream = io.StringIO(newline='')
    writer = csv.writer(stream, lineterminator='\n')
    writer.writerow(scorer.HEADER)
    for gene, symbol, values in [
            ('ENSGR00000000001.1', 'H1', [10]*9),
            ('ENSG00000000002.2_PAR_Y', 'H2', [20]*9),
            ('ENSG00000000003', 'H3', [30]*9),
            ('ENSG00000139318', 'DUSP6', target or [10]*3+[2]*3+[20]*3)]:
        selected = dict(zip(diagnostic.COLUMNS, values))
        writer.writerow([gene, symbol, 'protein_coding',
                         *[selected.get(c, 'CLOSED') for c in scorer.HEADER[3:]]])
    return stream.getvalue().encode()


def test_nine_common_factors_separate_labelled_baseline_contrasts(modules):
    diagnostic, scorer = modules
    result = diagnostic.diagnose(matrix(diagnostic, scorer), scorer, {'PBS': .9, 'EGF': 1.1})
    assert result['posthoc'] is True
    assert result['normalized_group_means'] == pytest.approx({'T0': 10, 'PBS': 2, 'EGF': 20})
    assert result['contrasts']['EGF_over_T0']['observed_fold'] == pytest.approx(2)
    assert result['contrasts']['PBS_over_T0']['observed_fold'] == pytest.approx(.2)
    assert result['contrasts']['EGF_over_PBS']['observed_fold'] == pytest.approx(10)
    assert result['contrasts']['EGF_over_T0']['model_fold'] == 1.1
    assert result['contrasts']['PBS_over_T0']['model_fold'] == .9
    assert result['six_vs_nine_EGF_over_PBS_log2_difference'] == pytest.approx(0)
    assert len(result['normalized_DUSP6_samples']) == 9
    assert result['normalization_genes'] == 4


def test_target_uniqueness_and_all_three_group_means_are_required(modules):
    diagnostic, scorer = modules
    body = matrix(diagnostic, scorer)
    bad = body+body.split(b'\n')[-2]+b'\n'
    with pytest.raises(ValueError, match='UNIQUE_GENE'):
        diagnostic.diagnose(bad, scorer, {'PBS': 1, 'EGF': 1})
    with pytest.raises(ValueError, match='POSITIVE_GROUP_MEANS'):
        diagnostic.diagnose(matrix(diagnostic, scorer, [0]*3+[1]*6), scorer, {'PBS': 1, 'EGF': 1})


def test_t0_metadata_maps_columns_without_inventing_harvest_timing(modules):
    diagnostic, scorer = modules
    texts = {}
    for row in diagnostic.T0:
        texts[row['GSM']] = ('^SAMPLE = '+row['GSM']+'\n!Sample_geo_accession = '+row['GSM']+
            '\n!Sample_title = MCF10A_T0Ctrl_Replicate'+str(row['replicate'])+
            '\n!Sample_series_id = GSE282654\n!Sample_characteristics_ch1 = treatment: Null'+
            '\n!Sample_description = Library name: Sample'+row['column'].rsplit('_S', 1)[1]+
            '\n!Sample_description = '+row['column']+
            '\n!Sample_data_processing = Kallisto 0.46.2 GENCODE V24 tximport 1.8.0 counts\n')
    proof = diagnostic.verify_t0(texts, scorer)
    assert proof['columns_verified'] is True
    assert proof['harvest_relative_to_deprivation_verified'] is False
    texts['GSM8648210'] = texts['GSM8648210'].replace('RNA200630LH_1_CTRL_S1', 'WRONG')
    with pytest.raises(ValueError, match='T0_METADATA'):
        diagnostic.verify_t0(texts, scorer)
