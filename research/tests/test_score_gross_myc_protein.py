"""Synthetic Gross RPPA release and kinetics scenarios only."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import score_gross_myc_protein as myc


def frozen():
    return {'hours': [1, 4, 8, 24, 48], 'preincubation_hours': 18, 'egf_nM': 1.56,
            'models': {k: {'egf_over_pbs_fold': [1, 2, 4, 8, 2]} for k in myc.SCENARIOS}}


def test_total_myc_row_and_log_contrasts_use_same_time_controls():
    header = ['antibody', *[f'PBS_{t}' for t in myc.HOURS], *[f'EGF_{t}' for t in myc.HOURS]]
    source = [header, ['MYC_pT58', *['masked'] * 10], ['c-Myc', *map(str, range(5)), '0', '2', '4', '6', '5']]
    grid = '\n'.join(','.join(row) for row in source)
    contrast = myc.observed_contrasts(grid, myc.TARGET)
    assert contrast == [0, 1, 2, 3, 1]
    scores = myc.score(contrast, myc.forecasts(frozen()))
    assert scores['current']['mae_log2'] == 0
    assert scores['current']['skill_vs_no_change_log2'] == pytest.approx(1.4)
    assert scores['persistence']['predicted_log2'] == [0, 0, 1, 2, 3]
    assert scores['persistence']['mae_log2'] == 1


def test_total_myc_annotation_rejects_changed_phosphosite():
    body = 'MDD,Symbols,Sites,MDD_style\nc-Myc-R-C,MYC,NA,c-Myc\n'
    assert myc.annotation(body)['Sites'] == 'NA'
    with pytest.raises(ValueError, match='TOTAL_MYC'):
        myc.annotation(body.replace(',NA,', ',T58,'))


@pytest.mark.parametrize('fault', ['hash', 'dose', 'deprivation', 'times', 'models', 'ratio'])
def test_invalid_inputs_rejected_before_fetch(tmp_path, monkeypatch, fault):
    doc = frozen()
    if fault == 'dose':
        doc['egf_nM'] = 3.12
    if fault == 'deprivation':
        doc['preincubation_hours'] = 24
    if fault == 'times':
        doc['hours'] = [0, 2]
    if fault == 'models':
        del doc['models']['turnover_only']
    if fault == 'ratio':
        doc['models']['current']['egf_over_pbs_fold'][0] = False
    path = tmp_path / 'frozen.json'
    path.write_text(json.dumps(doc))
    monkeypatch.setattr(myc, 'download', lambda *args: pytest.fail('target accessed before freeze'))
    with pytest.raises(ValueError):
        myc.evaluate(path, '0' * 64 if fault == 'hash' else myc.sha(path.read_bytes()))
