"""Exercise the shell's inline receipt on synthetic JSON only."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

WRAPPER = Path(__file__).parents[1]/'scripts/run_isosplicer_native_construction.sh'


def test_wrapper_syntax_and_fixed_external_deadline():
    subprocess.run(['/bin/sh', '-n', str(WRAPPER)], check=True)
    text = WRAPPER.read_text()
    assert 'ulimit -c 0' in text and '--kill-after=5s 65' in text
    assert '--mode run' in text and '--mode engine' not in text


@pytest.mark.parametrize('mutation', ['none', 'controller', 'pin', 'SSA', 'protocol', 'logcap'])
def test_inline_receipt_rejects_any_failed_controller_or_contract(tmp_path, mutation):
    source = WRAPPER.read_text().split("<<'PY'\n", 1)[1].split('\nPY\n', 1)[0]
    (tmp_path/'results').mkdir(); (tmp_path/'runs').mkdir(); (tmp_path/'input').write_text('pinned')
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    plan = {'input_sha256': {'input': sha(tmp_path/'input')}}
    protocol = tmp_path/'protocol.json'; protocol.write_text(json.dumps(plan)); checksum = sha(protocol)
    result = {'passed': True, 'protocol_SHA256': checksum, 'SSA_calls': 0, 'source_or_parameters_modified': False}
    if mutation == 'pin': (tmp_path/'input').write_text('changed')
    if mutation == 'SSA': result['SSA_calls'] = 1
    if mutation == 'protocol': protocol.write_text(json.dumps({'changed': True}))
    (tmp_path/'results/isosplicer_native_construction_v1.json').write_text(json.dumps(result))
    (tmp_path/'runs/isosplicer_native_construction_v1.log').write_bytes(b'x'*(32769 if mutation == 'logcap' else 0))
    prefix = 'import resource\nresource.setrlimit(resource.RLIMIT_CORE,(0,0))\n'
    code = 1 if mutation == 'controller' else 0
    process = subprocess.run([sys.executable, '-c', prefix+source, str(code), str(protocol), checksum],
                             cwd=tmp_path, capture_output=True, text=True)
    assert (process.returncode == 0) == (mutation == 'none')
    receipt = tmp_path/'results/isosplicer_native_construction_v1_exit.json'
    if receipt.exists():
        assert json.loads(receipt.read_text())['passed'] is (mutation == 'none')
