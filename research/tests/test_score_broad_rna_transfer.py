import gzip
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import score_broad_rna_transfer as assay


def test_probe_rules_gate_nonunique_targets_and_apply_suffix_hierarchy():
    payload = gzip.compress(('!platform_table_begin\nID\tGene symbol\tGene ID\n'
        'one_at\tEGFR\t1956\ntwo_s_at\tEGFR\t1956\nthree_x_at\tEGFR\t1956\n'
        'four_s_at\tBBC3///MIR3190\t27113///100422899\n!platform_table_end\n').encode())
    table = assay.map_probes(payload, {'EGFR': '1956', 'BBC3': '27113'})
    assert table['EGFR']['primary'] == ['one_at']
    assert table['EGFR']['unique'] == ['one_at','two_s_at','three_x_at']
    assert table['BBC3']['primary'] == [] and table['BBC3']['ambiguous'] == ['four_s_at']


def test_forecast_shape_rejects_partial_panel_wrong_dose_and_leaked_baselines(tmp_path):
    cohort = 'GSE6784'
    forecasting = {a:{g:{'rna_fold':[1.]*7} for g in assay.GENES} for a in ['selected','candidate']}
    document = dict(series=cohort,rna_minutes=assay.TIMES[cohort],bolus_nM=3.12,deprivation_hours=24,models=forecasting)
    assert assay.validate_forecast(document,cohort)==forecasting
    invalid = json.loads(json.dumps(document))
    del invalid['models']['candidate']['JUN']
    with pytest.raises(ValueError): assay.validate_forecast(invalid,cohort)
    with pytest.raises(ValueError): assay.validate_forecast(dict(document,bolus_nM=1.56),cohort)
    with pytest.raises(ValueError): assay.validate_forecast(dict(document,models={'no_change':forecasting['selected']}),cohort)


def test_compact_scores_and_macro_reconstruct_from_individual_fold_curves():
    a = assay.error_scores([0.,1.,2.], {'selected':[1.,1.,1.], 'candidate':[1.,2.,4.]})
    b = assay.error_scores([0.,0.,0.], {'selected':[1.,1.,1.], 'candidate':[1.,2.,1.]})
    assert a['candidate'] == 0 and a['persistence'] == 1 and a['no_change'] == 1.5
    summary = assay.aggregate({'A':a,'B':b}, ['A','B'])
    assert summary['mae']['candidate'] == 0.25
    assert summary['skill_vs_constant']['candidate'] == .5
    assert summary['genes_better_than_constant']['candidate'] == 1
    assert summary['drop_one_skill_range']['candidate'] == [-.5,1.5]


def test_ratio_normalization_requires_integer_assay_and_replays_equal_controls():
    counts = {'other1':[1,2,1,2], 'other2':[4,8,4,8], 'X':[0,2,1,4]}
    factors, used = assay.count_factors(counts.values())
    assert used == 2 and factors[1]/factors[0] == pytest.approx(2.)
    with pytest.raises(ValueError):
        assay.count_factors([[2,-1],[1,2]])


def test_grouped_normalization_uses_means_before_log_and_can_omit_a_replicate_label():
    raw=[1,2,3,2,4,6,4,8,12,3,6,9]
    times=[t for t in assay.TIMES['GSE254479'] for _ in range(3)]
    labels=[1,2,3]*4
    expected=[0.,1.,2.,1.584962500721156]
    assert assay.grouped_log_fold(raw,[1.]*12,times,labels)==pytest.approx(expected)
    assert assay.grouped_log_fold(raw,[1.]*12,times,labels,omit=2)==pytest.approx(expected)
    assert assay.grouped_log_fold([0]*3+raw[3:],[1.]*12,times,labels) is None
    assert assay.error_scores(expected,{'model':[1.,2.,4.,3.]},indices=[1])['persistence']==1.


def test_empty_subset_does_not_manufacture_an_error_estimate():
    assert assay.aggregate({},['absent'])=={'genes':[]}
