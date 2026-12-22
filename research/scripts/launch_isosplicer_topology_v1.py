"""One bounded, table-only conformance check after pinned root/peer reviews."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
PREFIX=ROOT/'runs/isosplicer_topology_v1'
PROTOCOL='models/isosplicer_topology_protocol_v1.json'
PINS={PROTOCOL:'38e24e2181e1c351b9c27598c1fdf92bf9c768464305b064fa6bacba73a5b15f',
      'results/isosplicer_topology_root_review_v1.json':'4dde1547135c39da1d755d38856fbd8b84a8781f01cc8e2aba53991561a254ec',
      'results/isosplicer_topology_prelaunch_independent_review_v1.json':'c14d5a0a50ab7d3e42ff66613e8b906f79fcad564ad8ded6aac46c6c8574fd68'}
COMMAND=['timeout','--signal=TERM','--kill-after=5s','60s','.venv/bin/python','scripts/run_python.py',
         'scripts/check_isosplicer_topology.py','run','--protocol',PROTOCOL,'--protocol-sha',PINS[PROTOCOL],
         '--output','runs/isosplicer_topology_v1']


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def authenticate(pins):
    for name,expected in pins.items():
        path=ROOT/name
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT) or sha(path)!=expected:
            raise ValueError('Input authentication failed: '+name)


def write(path,value):
    with path.open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def main():
    os.chdir(ROOT);started=time.monotonic();process=None
    if list(ROOT.glob('runs/isosplicer_topology_v1*')):raise ValueError('Fresh output/sidecar paths required')
    authenticate(PINS);plan=json.loads((ROOT/PROTOCOL).read_text());pins={**PINS,**plan['input_sha256']}
    pins[str(Path(__file__).resolve().relative_to(ROOT))]=sha(Path(__file__));authenticate(pins)
    affinity={min(os.sched_getaffinity(0))};os.sched_setaffinity(0,affinity)
    write(Path(str(PREFIX)+'.launch_manifest.json'),{'created_utc':datetime.now(timezone.utc).isoformat(),
        'launcher_pid':os.getpid(),'command_argv':COMMAND,'cwd':str(ROOT),'authenticated_input_sha256':pins,
        'CPU_affinity':sorted(affinity),'limits':plan['limits'],'no_native_engine_or_Excel_calls':True})
    receipt={'passed':False,'protocol_sha256':PINS[PROTOCOL]}
    try:
        process=subprocess.Popen(COMMAND,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,start_new_session=True)
        receipt['timeout_pid']=process.pid
        try:output,_=process.communicate(timeout=65)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGKILL);output,_=process.communicate()
            receipt['supervisor_deadline_exceeded']=True
        with Path(str(PREFIX)+'.launch.log').open('xb') as stream:stream.write(output[:8192])
        authenticate(pins)
        artifact=PREFIX/'topology.json'
        receipt.update({'exit_code':process.returncode,'all_pins_reauthenticated_after':True,
            'passed':process.returncode==0 and len(output)<=8192 and artifact.is_file()
                     and json.loads(artifact.read_text()).get('passed') is True,
            'log_bytes_before_bound':len(output),'artifact_sha256':sha(artifact) if artifact.is_file() else None})
    except BaseException as error:
        if process is not None and process.poll() is None:os.killpg(process.pid,signal.SIGKILL);process.wait()
        receipt.update({'error_type':type(error).__name__,'error':str(error)})
    paths=[p for p in ROOT.glob('runs/isosplicer_topology_v1*') if p.is_file()]
    if PREFIX.exists():paths.extend(p for p in PREFIX.rglob('*') if p.is_file())
    receipt.update({'elapsed_seconds':time.monotonic()-started,'pre_exit_output_bytes':sum(p.stat().st_size for p in paths),
        'artifact_sha256_before_exit':{str(p.relative_to(ROOT)):sha(p) for p in paths},'native_engine_or_SSA_calls':0})
    write(Path(str(PREFIX)+'.exit.json'),receipt)
    if receipt['pre_exit_output_bytes']+Path(str(PREFIX)+'.exit.json').stat().st_size>131072:
        raise RuntimeError('128KiB aggregate output budget exceeded; evidence preserved')
    print(json.dumps(receipt,sort_keys=True))


if __name__=='__main__':main()
