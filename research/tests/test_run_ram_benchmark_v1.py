"""The response-access gate must authenticate completed immutable prior stages."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/run_ram_benchmark_v1.py'
spec = importlib.util.spec_from_file_location('ram_benchmark_runner_test', SCRIPT)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def fixture_seal(tmp_path, monkeypatch, stage, passed=True):
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    journal = tmp_path / 'private'
    journal.mkdir(exist_ok=True)
    payload = journal / f'{stage}_payload.json'
    payload.write_text(json.dumps({'passed': passed, 'stage': stage}))
    result = tmp_path / 'runs'
    result.mkdir(exist_ok=True)
    seal = {'passed': passed, 'stage': stage, 'protocol_sha256': 'fixed',
            'payload': {'path': str(payload), 'SHA256': runner.sha(payload)},
            'inventory': {payload.name: {'bytes': payload.stat().st_size, 'SHA256': runner.sha(payload)}}}
    runner.write_new(result / f'ram_benchmark_v1_{stage}.json', seal)
    return payload


def expected_seals(tmp_path, stages):
    return {stage:runner.sha(tmp_path/'runs'/f'ram_benchmark_v1_{stage}.json') for stage in stages}


def test_model_stage_needs_no_response_or_previous_stage(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    assert runner.require_previous({'private_directory': str(tmp_path / 'absent')}, 'model', 'fixed') == {}


def test_development_requires_successful_model_seal(tmp_path, monkeypatch):
    plan = {'private_directory': str(tmp_path / 'private')}
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    with pytest.raises((ValueError, FileNotFoundError)):
        runner.require_previous(plan, 'development', 'fixed', {})
    fixture_seal(tmp_path, monkeypatch, 'model', passed=False)
    with pytest.raises(ValueError):
        runner.require_previous(plan, 'development', 'fixed', expected_seals(tmp_path,['model']))


def test_holdout_cannot_use_only_model_or_changed_calibration(tmp_path, monkeypatch):
    plan = {'private_directory': str(tmp_path / 'private')}
    fixture_seal(tmp_path, monkeypatch, 'model')
    with pytest.raises((ValueError, FileNotFoundError)):
        runner.require_previous(plan, 'score', 'fixed', expected_seals(tmp_path,['model']))
    payload = fixture_seal(tmp_path, monkeypatch, 'development')
    expected = expected_seals(tmp_path,['model','development'])
    assert set(runner.require_previous(plan, 'score', 'fixed', expected)) == {'model', 'development'}
    payload.write_text('{"changed":true}')
    with pytest.raises(ValueError):
        runner.require_previous(plan, 'score', 'fixed', expected)


def test_protocol_mismatch_blocks_development(tmp_path, monkeypatch):
    plan = {'private_directory': str(tmp_path / 'private')}
    fixture_seal(tmp_path, monkeypatch, 'model')
    with pytest.raises(ValueError):
        runner.require_previous(plan, 'development', 'other', expected_seals(tmp_path,['model']))


def test_rewriting_payload_and_self_declared_seal_cannot_change_external_anchor(tmp_path,monkeypatch):
    plan = {'private_directory':str(tmp_path/'private')}
    payload = fixture_seal(tmp_path,monkeypatch,'model')
    expected = expected_seals(tmp_path,['model'])
    payload.write_text('{"passed":true,"changed":true}')
    path = tmp_path/'runs/ram_benchmark_v1_model.json'
    seal = runner.read_json(path)
    seal['payload']['SHA256'] = runner.sha(payload)
    seal['inventory'][payload.name] = {'bytes':payload.stat().st_size,'SHA256':runner.sha(payload)}
    path.write_text(json.dumps(seal))
    with pytest.raises(ValueError):
        runner.require_previous(plan,'development','fixed',expected)


def test_seal_never_overwrites_prior_result(tmp_path):
    path = tmp_path / 'seal.json'
    runner.write_new(path, {'first': True})
    with pytest.raises(FileExistsError):
        runner.write_new(path, {'second': True})


def test_development_reads_only_day1_and_seals_one_gain(tmp_path, monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    cache = tmp_path / 'private'
    cache.mkdir()
    calls = []
    metadata = [[rep, index+1, treatment] for rep in (1,2,3)
                for index,treatment in enumerate(('Imaging Media','EGF0.01ng/ml','EGF0.03164ng/ml',
                    'EGF0.1ng/ml','EGF0.3164ng/ml','EGF1ng/ml','EGF3.164ng/ml','EGF10ng/ml','EGF31.64ng/ml'))]

    def reader(*args, **kwargs):
        calls.append((kwargs['phase'], kwargs['authorized']))
        assert kwargs['phase'] == 'development'
        means = np.zeros((27,22))
        means[:9,11:] = np.arange(9)[:,None] * -2
        return {'well_metadata':metadata, 'sums':means.tolist(),
                'counts':np.ones((27,22),dtype=int).tolist(),
                'blanks':np.zeros((27,22),dtype=int).tolist()}

    monkeypatch.setattr(runner,'load_script',lambda name:SimpleNamespace(read_benchmark=reader))
    native = np.repeat(np.arange(1,9)[:,None],11,axis=1).tolist()
    plan = {'private_directory':str(cache),'data_sources':{
        'erk':{'path':'erk','SHA256':'a'},'tx':{'path':'tx','SHA256':'b'},
        'structural':{'path':'structural','SHA256':'c'}}}
    payload,result = runner.data_stage(plan,'development',{'model':{
        'prediction_contrasts':{'source_zero':native,'withdrawal4h':native}}},'fixed')
    assert calls == [('development',True)]
    assert payload.is_file() and result['passed'] is True
    assert result['gain'] == -2
    assert set(result['calibrated_predictions']) == {'source_zero','withdrawal4h'}
    assert set(result['day1_by_clock']) == {'30','31'}
    assert not (cache/'score_payload.json').exists()


def test_score_keeps_gain_and_reports_tie_without_refitting(tmp_path, monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    import vhcell.ram_benchmark as arithmetic
    cache = tmp_path / 'private'
    cache.mkdir()
    metadata = [[rep,index+1,treatment] for rep in (2,3)
                for index,treatment in enumerate(arithmetic.TREATMENTS)]
    means = np.zeros((18,22))
    means[:,10:] = np.tile(np.arange(9)*-3,2)[:,None]

    def reader(*args, **kwargs):
        assert kwargs['phase'] == 'holdout' and kwargs['authorized'] is True
        return {'well_metadata':metadata,'sums':means.tolist(),
                'counts':np.ones((18,22),dtype=int).tolist(),'blanks':np.zeros((18,22),dtype=int).tolist()}

    monkeypatch.setattr(runner,'load_script',lambda name:SimpleNamespace(read_benchmark=reader))
    monkeypatch.setattr(arithmetic,'fit_day1_gain',lambda *args:pytest.fail('Test days must not refit gain'))
    native = np.repeat(np.arange(1,9)[:,None],11,axis=1)
    by_init = {name:native.tolist() for name in ('source_zero','withdrawal4h')}
    calibrated = {name:{str(clock):(-2*native).tolist() for clock in (30,31)} for name in by_init}
    previous = {'model':{'prediction_contrasts':by_init},'development':{
        'gain':-2,'calibrated_predictions':calibrated,
        'day1_by_clock':{str(clock):(-2*native).tolist() for clock in (30,31)}}}
    plan = {'private_directory':str(cache),'data_sources':{name:{'path':name,'SHA256':name}
            for name in ('erk','tx','structural')}}
    payload,result = runner.data_stage(plan,'score',previous,'fixed')
    assert payload.is_file() and result['gain'] == -2
    assert result['passed'] is True and result['primary_improves_both_days'] is False
    for day in ('2','3'):
        scores = result['scores'][day]
        assert scores['model']['source_zero']['31']['mae'] == 4.5
        assert scores['model']['source_zero']['31']['rmse'] == pytest.approx(np.sqrt(25.5))
        assert scores['primary_lower_MAE_than_both_baselines'] is False
