"""Exercise only the outer receipt with synthetic files; never run its shell."""
import hashlib
import json
from pathlib import Path

import pytest

WRAPPER=Path(__file__).parents[1]/'scripts/run_lm_conformance.sh'


def receipt_functions():
    source=WRAPPER.read_text().split("<<'PY'\n",1)[1].split('\nPY\n',1)[0]
    namespace={'__name__':'pure_receipt_fixture'}
    exec(compile(source,'<conformance-exit-receipt>','exec'),namespace)
    return namespace


def synthetic_job(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path);(tmp_path/'runs').mkdir();(tmp_path/'results').mkdir()
    (tmp_path/'fixture').write_bytes(b'pinned source')
    plan={'input_sha256':{'fixture':hashlib.sha256(b'pinned source').hexdigest()}}
    p=tmp_path/'protocol.json';p.write_text(json.dumps(plan))
    (tmp_path/'results/isosplicer_lm_conformance_v1.json').write_text(json.dumps({'passed':True}))
    (tmp_path/'runs/lm_conformance_v1.log').write_bytes(b'')
    functions=receipt_functions();monkeypatch.setattr(functions['resource'],'getrlimit',lambda _: (0,0))
    return functions,p,hashlib.sha256(p.read_bytes()).hexdigest()


def test_success_seals_final_bytes_and_honest_post_auth_work_CPU_scope(tmp_path,monkeypatch):
    functions,protocol,sha=synthetic_job(tmp_path,monkeypatch)
    receipt=functions['finish'](0,protocol,sha)
    assert receipt['passed'] is True and receipt['core_limits']==[0,0]
    assert 'POST-AUTHENTICATION' in receipt['CPU_budget_scope']
    assert receipt['external_controller_wall_seconds']==65
    assert receipt['source_input_pins_match'] is True
    assert (tmp_path/'results/isosplicer_lm_conformance_v1_exit.json').is_file()
    with pytest.raises(FileExistsError):functions['finish'](0,protocol,sha)


@pytest.mark.parametrize('failure',['timeout','source_mutated','result_rejected','protocol_mutated','oversize_log'])
def test_exit_receipt_cannot_relabel_failure_as_pass(tmp_path,monkeypatch,failure):
    functions,protocol,sha=synthetic_job(tmp_path,monkeypatch);code=0
    if failure=='timeout':code=124
    if failure=='source_mutated':(tmp_path/'fixture').write_bytes(b'changed')
    if failure=='result_rejected':(tmp_path/'results/isosplicer_lm_conformance_v1.json').write_text('{"passed": false}')
    if failure=='protocol_mutated':protocol.write_text('{"input_sha256":{}}')
    if failure=='oversize_log':(tmp_path/'runs/lm_conformance_v1.log').write_bytes(b'x'*(32768+1))
    receipt=functions['finish'](code,protocol,sha)
    assert receipt['passed'] is False
    assert receipt['controller_returncode']==code


def test_outer_shell_has_only_reviewed_timeout_python_and_zero_core_contract():
    text=WRAPPER.read_text()
    assert 'ulimit -c 0' in text
    assert '/usr/bin/timeout --signal=TERM --kill-after=5s 65' in text
    assert 'scripts/reproduce_lm_conformance.py run' in text
    assert '--output results/isosplicer_lm_conformance_v1.json' in text
    assert 'test ! -e results/isosplicer_lm_conformance_v1_exit.json' in text
