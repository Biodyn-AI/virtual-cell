"""Invented platform rows and time courses for a single-array-per-time challenge."""
import gzip
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import score_gse6784_pulses as challenge


def matrix(extra=(), dose_titles=None):
    titles = challenge.TITLES if dose_titles is None else dose_titles
    lines = [['!Sample_title', *titles], ['!Sample_geo_accession', *challenge.SAMPLES],
             ['!Sample_platform_id', *['GPL571'] * 13], ['!series_matrix_table_begin'],
             ['ID_REF', *challenge.SAMPLES], ['OTHER', *['0'] * 13],
             ['209189_at', *[str(100 * 2 ** i) for i in range(7)], *['not_selected'] * 6],
             ['202431_s_at', *[str(100 / 2 ** i) for i in range(7)], *['not_selected'] * 6],
             *extra, ['!series_matrix_table_end']]
    return gzip.compress(('\n'.join('\t'.join(line) for line in lines) + '\n').encode())


def test_select_egf_only_and_transform_positive_linear_intensity_once():
    target = challenge.intensities(matrix())
    observed = challenge.score_gene(target['FOS'], {'native': [1] * 7, 'revised': [2 ** i for i in range(7)]})
    assert observed['observed_log2_fold'] == list(range(7))
    assert observed['scores']['persistence']['mae_log2'] == 1
    assert observed['scores']['native']['mae_log2'] == 3.5
    assert observed['scores']['revised']['mae_log2'] == 0
    assert observed['scores']['native']['signed_error_log2'] == [-i for i in range(1, 7)]
    assert observed['scores']['revised']['skill_vs_persistence_log2'] == 1
    assert target['MYC'][-1] == 100 / 64


def test_duplicate_probe_and_changed_treatment_metadata_rejected():
    extra = [['209189_at', *['1'] * 13]]
    with pytest.raises(ValueError, match='DUPLICATE'):
        challenge.intensities(matrix(extra))
    with pytest.raises(ValueError, match='METADATA'):
        challenge.intensities(matrix(dose_titles=['other'] * 13))


def annotations(extra=''):
    body = ('!platform_table_begin\nID\tGene symbol\tGene ID\tGenBank Accession\n'
            '209189_at\tFOS\t2353\tBC004490\n202431_s_at\tMYC\t4609\tNM_002467\n' +
            extra + '!platform_table_end\n')
    return gzip.compress(body.encode())


def test_detect_conflicting_and_shared_annotations_even_when_symbol_mismatch():
    assert challenge.annotation(annotations())['MYC']['gene_id'] == '4609'
    for extra in ['OTHER\tFOO /// FOS\t999 /// 2353\tAA\n', 'OTHER\tFOO\t4609\tAA\n']:
        with pytest.raises(ValueError, match='MAPPING'):
            challenge.annotation(annotations(extra))


@pytest.mark.parametrize('fault', ['sha', 'grid', 'baseline', 'badfold', 'reserved'])
def test_forecast_validated_before_network(tmp_path, monkeypatch, fault):
    genes = {gene: {'rna_fold': [1] * 7} for gene in ('MYC', 'FOS')}
    frozen = {'rna_minutes': challenge.MINUTES, 'models': {'model': genes}}
    if fault == 'grid':
        frozen['rna_minutes'] = [0, 10]
    elif fault == 'baseline':
        genes['FOS']['rna_fold'][0] = 0.5
    elif fault == 'badfold':
        genes['MYC']['rna_fold'][2] = True
    elif fault == 'reserved':
        frozen['models']['persistence'] = genes
    path = tmp_path / 'frozen.json'
    path.write_text(json.dumps(frozen))
    monkeypatch.setattr(challenge, 'download', lambda *args: pytest.fail('premature outcome access'))
    with pytest.raises(ValueError):
        challenge.evaluate(path, '0' * 64 if fault == 'sha' else challenge.sha(path.read_bytes()))


def test_detection_calls_include_absent_and_marginal_without_editing_height():
    measured = challenge.intensities(matrix())
    blocks = []
    for index, gsm in enumerate(challenge.SAMPLES[:7]):
        blocks.append(f'^SAMPLE = {gsm}\n!sample_table_begin\nID_REF\tVALUE\tABS_CALL\n'
                      f"209189_at\t{measured['FOS'][index]}\t{'A' if index == 0 else 'P'}\n"
                      f"202431_s_at\t{measured['MYC'][index]}\tM\n!sample_table_end\n")
    payload = gzip.compress(''.join(blocks).encode())
    calls = challenge.detection_calls(payload, measured)
    assert calls == {'FOS': ['A'] + ['P'] * 6, 'MYC': ['M'] * 7}
    with pytest.raises(ValueError, match='SIGNAL_MISMATCH'):
        challenge.detection_calls(payload, {**measured, 'FOS': [15] * 7})
