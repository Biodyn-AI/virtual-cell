"""Manufactured observations for the full regulated-gene panel."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import score_gse69822_regulated_rna as scorer


def test_gene_summary_keeps_zero_library_but_records_zero_time_mean():
    values = [0, 2, 4] + [4, 8, 16]*5
    out = scorer.observation(values, [1, 2, 4]*6)
    assert out['mean_normalized_count'] == pytest.approx([2/3, 4, 4, 4, 4, 4])
    assert out['fold'] == pytest.approx([1, 6, 6, 6, 6, 6])
    values[6:9] = [0,0,0]
    invalid = scorer.observation(values, [1,2,4]*6)
    assert invalid['fold'] is None and invalid['zero_mean_minutes'] == [40]


def test_scores_are_equal_gene_time_weight_with_explicit_ties():
    observed = [1,2,4,.5,1,.99]
    model = {'native':[1]*6, 'revised':observed}
    gene = scorer.gene_metrics(observed, model)
    assert gene['revised']['mae_log2'] == 0
    assert gene['native']['direction_correct_exact'] == 1
    assert gene['native']['direction_correct_0p1'] == 2
    assert gene['revised']['direction_correct_0p1'] == 5
    assert gene['native'] == gene['no_change']
    assert gene['persistence']['mae_log2'] > 0
    block = scorer.aggregate({'G1':gene,'G2':gene})
    assert block['genes'] == 2 and block['points'] == 10
    assert block['methods']['revised']['correct_directions_0p1'] == 10
    assert block['methods']['native']['macro_mae_log2'] == gene['native']['mae_log2']


def test_target_only_reader_skips_other_arms_and_non_targets():
    genes = {'A':'ENSG00000000001','B':'ENSG00000000002'}
    header = ','.join(['Gene_ID','mutant',*scorer.COLUMNS])+'\n'
    non_target = 'ENSG00000000003,'+','.join(['masked']*19)+'\n'
    row = 'ENSG00000000001.6,closed,'+','.join(['2']*18)+'\n'
    raw = (header+non_target+row).encode()
    target = scorer.read_targets(raw,genes,scorer.sha(header.encode()))
    assert target == {'A':[2]*18}
    with pytest.raises(ValueError,match='DUPLICATE'):
        scorer.read_targets(raw+row.encode(),genes,scorer.sha(header.encode()))


def test_forecast_requires_all_24_preselected_targets_and_nulls_are_explicit():
    inv = {'A':'Nucleus','B':'Cytoplasm'}
    rows = [{'gene':n,'compartment':c,'native_fold':[1]*6,'revised_fold':[1]*6} for n,c in inv.items()]
    rows[1]['native_fold'] = None
    normalized = scorer.panel_forecasts({'minutes':scorer.MINUTES,'genes':rows},inv)
    assert normalized['B']['native'] is None
    for malformed in [rows[:1],[*rows,rows[0]]]:
        with pytest.raises(ValueError,match='FORECAST_GENE_SET'):
            scorer.panel_forecasts({'minutes':scorer.MINUTES,'genes':malformed},inv)
    rows[0]['native_fold'][0] = 2
    with pytest.raises(ValueError,match='FORECAST_FOLD'):
        scorer.panel_forecasts({'minutes':scorer.MINUTES,'genes':rows},inv)
