"""Check plate grouping, biological T0 and experiment-level comparisons on invented inputs."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import golan_lavi_rppa_replicates as rppa


def samples():
    plate_rows = []
    for replicate in range(1, 5):
        for minute in rppa.MINUTES['protein']:
            # Each experiment starts at a different level. FOS rises by its ID,
            # MYC stays constant. T0 has 3 nested plates with the median at baseline.
            level = 10 * replicate
            for plate, offset in enumerate((-2, 0, 2) if not minute else (0,)):
                plate_rows.append((f'{minute}_{plate}_rep{replicate}', minute, replicate,
                                   level * (replicate if minute else 1) + offset, level + offset))
    return plate_rows


def test_nested_plate_medians_own_experiment_baselines_and_backcheck():
    summary = rppa.summarize(samples())
    fos = summary['FOS']
    assert fos['replicate_log2_fold']['4'] == [0] + [2] * 13
    assert fos['replicate_log2_fold']['3'][1] == pytest.approx(math.log2(3))
    assert fos['reconstructed_log2_median_fold'] == pytest.approx([0] + [math.log2(2.5)] * 13)
    assert fos['replicate_plate_counts']['2'] == [3] + [1] * 13
    assert summary['MYC']['replicate_log2_fold']['1'] == [0] * 14


def test_invalid_measurements_are_retained_and_block_full_cohort_summary():
    rows = samples()
    bad = rows[-1]
    rows[-1] = (*bad[:3], None, -1)
    summary = rppa.summarize(rows)
    assert summary['FOS']['issues'] == [{'sample': bad[0], 'minute': 2880, 'replicate': 4,
                                         'reason': 'missing_or_nonnumeric'}]
    assert summary['MYC']['issues'][0]['reason'] == 'nonpositive'
    assert summary['FOS']['replicate_log2_fold']['4'][-1] is None
    assert summary['FOS']['reconstructed_log2_median_fold'][-1] is None


@pytest.mark.parametrize('change', ['duplicate', 'label', 'grid'])
def test_wrong_sample_identity_fails(change):
    rows = samples()
    label, minute, rep, fos, myc = rows[-1]
    if change == 'duplicate':
        rows.append(rows[-1])
    else:
        rows[-1] = (label, 90 if change == 'grid' else minute, 1 if change == 'label' else rep, fos, myc)
    with pytest.raises(ValueError):
        rppa.summarize(rows)


def test_replicate_comparators_use_that_experiments_previous_measurement():
    summary = rppa.summarize(samples())
    scores = {name: {'predicted_poststim_log2_fold': [0] * 13}
              for name in ('native', 'no_change', 'persistence')}
    primary = {'assays': {'protein': {gene: {'scores': scores,
                                             'observed_log2_fold': summary[gene]['reconstructed_log2_median_fold']}
                                      for gene in rppa.GENES}}}
    evidence = rppa.assess(summary, primary)['FOS']
    assert evidence['all_14_within_1e_minus_6']
    assert evidence['per_experiment_mae_log2']['4'] == {'native': 2, 'no_change': 2,
                                                        'persistence': pytest.approx(2 / 13)}
