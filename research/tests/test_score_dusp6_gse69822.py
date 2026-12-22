"""Synthetic tests for the WT/vehicle RNA challenge. No biological outcomes."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import score_dusp6_gse69822 as challenge


def manufactured_counts(extra=''):
    header = ','.join(['Gene_ID', 'other_genotype', *challenge.COLUMNS]) + '\n'
    lines = []
    size = [1, 2, 4] * 6
    for index, base in enumerate([3, 7, 11]):
        values = [factor * base for factor in size]
        lines.append(','.join([f'ENSG{index:011d}', 'masked', *map(str, values)]))
    target = [factor * (index // 3 + 1) for index, factor in enumerate(size)]
    lines.append(','.join([challenge.TARGET_ID + '.4', 'masked', *map(str, target)]))
    lines.append(','.join(['__ambiguous', 'masked', *['0'] * 18]))
    return (header + '\n'.join(lines) + '\n' + extra).encode(), hashlib.sha256(header.encode()).hexdigest()


def test_factors_and_group_means_use_only_18_selected_libraries():
    payload, digest = manufactured_counts()
    summary = challenge.count_summary(payload, digest)
    assert summary['size_factors'] == pytest.approx([.5, 1, 2] * 6)
    assert summary['mean_normalized_count'] == pytest.approx([2, 4, 6, 8, 10, 12])
    assert summary['fold'] == pytest.approx([1, 2, 3, 4, 5, 6])
    assert summary['factor_genes'] == 4 and summary['excluded_non_ensembl_rows'] == 1
    assert len(summary['target_counts']) == 18


@pytest.mark.parametrize('extra, error', [
    ('ENSG00000139318,masked,' + ','.join(['1'] * 18) + '\n', 'DUPLICATE'),
    ('ENSG00000000008,masked,' + ','.join(['0.7'] * 18) + '\n', 'UNSIGNED_INTEGER'),
    ('ENSG00000000008,masked,2\n', 'ROW_WIDTH')])
def test_count_rows_fail_closed(extra, error):
    payload, digest = manufactured_counts(extra)
    with pytest.raises(ValueError, match=error):
        challenge.count_summary(payload, digest)


def manufactured_rpkm():
    body = 'id hgnc_symbol Condition time RPKM SD\n'
    body += f'{challenge.TARGET_ID} DUSP6 PIK3CA H1047R 0 masked masked\n'
    for i, minute in enumerate(challenge.MINUTES):
        body += f'{challenge.TARGET_ID} DUSP6 WT {minute} {2**i} 0.5\n'
    return body.encode()


def test_rpkm_uses_unique_two_way_identity_and_wt_only():
    payload = manufactured_rpkm()
    assert challenge.rpkm_summary(payload)['fold'] == [1, 2, 4, 8, 16, 32]
    with pytest.raises(ValueError, match='TARGET_MAPPING'):
        challenge.rpkm_summary(payload.replace(b'DUSP6 WT', b'OTHER WT'))
    with pytest.raises(ValueError, match='TIME'):
        challenge.rpkm_summary(payload.replace(b'WT 300', b'WT 180'))


def test_errors_exclude_t0_and_compare_forecasts_to_both_benchmarks():
    observation = [1, 2, 4, 8, 4, 2]
    native = [1] * 6
    model = {'native_fold': native, 'revised_fold': observation, 'closed_loop_fold': [1, 1, 2, 4, 2, 1]}
    scores = challenge.score_folds(observation, model)
    assert scores['native_fold']['mae_log2'] == pytest.approx(1.8)
    assert scores['revised_fold']['mae_log2'] == 0
    assert scores['closed_loop_fold']['mae_log2'] == 1
    assert scores['persistence']['mae_log2'] == 1
    assert scores['revised_fold']['skill_vs_no_change_log2'] == pytest.approx(1.8)
    assert scores['revised_fold']['skill_vs_persistence_log2'] == 1
    assert len(scores['revised_fold']['absolute_error_log2']) == 5


@pytest.mark.parametrize('times, fold', [
    ([0, 15, 40, 90, 180, 299], [1]*6),
    ([0, 15, 40, 90, 180, 300], [0, 1, 1, 1, 1, 1]),
    ([0, 15, 40, 90, 180, 300], [1, 1, 1, True, 1, 1]),
    ([0, 15, 40, 90, 180, 300], [1, 1, 1, 1, 1, float('inf')])])
def test_projection_validated_before_network(times, fold):
    with pytest.raises(ValueError):
        challenge.forecasts({'minutes': times, 'native_fold': fold, 'revised_fold': [1]*6})


def test_wrong_forecast_digest_cannot_trigger_download(tmp_path, monkeypatch):
    path = tmp_path / 'forecast.json'
    path.write_text(json.dumps({'minutes': challenge.MINUTES, 'native_fold': [1]*6, 'revised_fold': [1]*6}))
    def forbidden_fetch(*args):
        pytest.fail('network access before forecast authentication')
    monkeypatch.setattr(challenge, 'fetch', forbidden_fetch)
    with pytest.raises(ValueError, match='FORECAST_SHA'):
        challenge.evaluate(path, '0' * 64)
