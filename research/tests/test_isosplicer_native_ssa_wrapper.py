"""Exercise only inline synthetic exit receipts; no native source/model job."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import pytest

WRAPPER=Path(__file__).parents[1]/'scripts/run_isosplicer_native_ssa.sh'


def test_wrapper_syntax_and_fixed_whole_deadline():
    subprocess.run(['/bin/sh','-n',str(WRAPPER)],check=True)
    text=WRAPPER.read_text();assert 'ulimit -c 0' in text and '--kill-after=5s 180' in text
    assert '--mode run' in text and '--mode engine' not in text


@pytest.mark.parametrize('mutation',['none','controller','pin','protocol','archive','source','logcap'])
def test_inline_receipt_requires_success_and_exact_raw_archive(tmp_path,mutation):
    for name in ['results','runs','artifacts']:(tmp_path/name).mkdir()
    source=WRAPPER.read_text().split("<<'PY'\n",1)[1].split('\nPY\n',1)[0]
    sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    pinned=tmp_path/'input';pinned.write_bytes(b'input')
    protocol=tmp_path/'protocol.json';protocol.write_text(json.dumps({'input_sha256':{'input':sha(pinned)}}));expected=sha(protocol)
    archive=tmp_path/'artifacts/isosplicer_native_ssa_v1_raw.tar.gz';archive.write_bytes(b'synthetic receipt payload')
    body={'passed':True,'protocol_SHA256':expected,'source_or_kinetic_parameters_modified':False,'raw_archive':{'SHA256':sha(archive)}}
    if mutation=='pin':pinned.write_bytes(b'changed')
    if mutation=='protocol':protocol.write_text('{}')
    if mutation=='archive':archive.write_bytes(b'changed')
    if mutation=='source':body['source_or_kinetic_parameters_modified']=True
    (tmp_path/'results/isosplicer_native_ssa_v1.json').write_text(json.dumps(body))
    (tmp_path/'runs/isosplicer_native_ssa_v1.log').write_bytes(b'x'*(32769 if mutation=='logcap' else 0))
    prefix='import resource\nresource.setrlimit(resource.RLIMIT_CORE,(0,0))\n'
    process=subprocess.run([sys.executable,'-c',prefix+source,'1' if mutation=='controller' else '0',str(protocol),expected],cwd=tmp_path,capture_output=True,text=True)
    assert (process.returncode==0)==(mutation=='none')
