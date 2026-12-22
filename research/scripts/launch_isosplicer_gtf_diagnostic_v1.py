"""Permanent supervisor for one explicitly authorized, unauthenticated prefix diagnostic."""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import selectors
import shutil
import signal
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
PREFIX=ROOT/'runs/isosplicer_gtf_diagnostic_v1'
PROTOCOL='models/isosplicer_gtf_diagnostic_protocol_v1.json'
PROTOCOL_SHA='487591f13bc3405a470b7c22277949a39bc66a04836c204ccd03256c72771451'
COMMAND=['timeout','--signal=TERM','--kill-after=5s','60s','.venv/bin/python','scripts/run_python.py',
 'scripts/diagnose_isosplicer_gtf_prefix.py','run','--protocol',PROTOCOL,'--protocol-sha',PROTOCOL_SHA,
 '--output','runs/isosplicer_gtf_diagnostic_v1']


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def authenticate(pins):
    for name,expected in pins.items():
        path=ROOT/name
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT) or sha(path)!=expected:
            raise ValueError('Diagnostic pin changed: '+name)


def files():
    return [f for p in ROOT.glob('runs/isosplicer_gtf_diagnostic_v1*')
            for f in ([p] if p.is_file() else p.rglob('*')) if f.is_file()]


def used():return sum(p.stat().st_size for p in files())


def budget():
    phase=json.loads((ROOT/'results/resource_budget_phase_v4.json').read_text())
    visible=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file());free=shutil.disk_usage(ROOT).free
    if visible+phase['reserved_future_output_bytes']>=1024**3 or free<1024**3 or used()>98304:
        raise ValueError('Diagnostic project/free/output budget exceeded')
    return {'project_path_visible_bytes':visible,'filesystem_free_bytes':free,'retained_job_bytes':used()}


def write(path,value):
    with path.open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def stop(process):
    if process is not None and process.poll() is None:
        os.killpg(process.pid,signal.SIGTERM)
        try:process.wait(timeout=5)
        except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()


def main():
    os.chdir(ROOT);started=time.monotonic();process=None;pins={PROTOCOL:PROTOCOL_SHA}
    receipt={'supervisor_pid':os.getpid(),'job_completed_within_contract':False,
             'whole_publisher_MD5_authenticated':False,'accepted_Release109_or_gene_fixture':False}
    try:
        if any(p!=Path(str(PREFIX)+'.supervisor.log') or p.stat().st_size for p in files()):
            raise ValueError('Fresh diagnostic output and sidecar paths required')
        authenticate(pins);plan=json.loads((ROOT/PROTOCOL).read_text());pins.update(plan['input_sha256'])
        own=str(Path(__file__).resolve().relative_to(ROOT));pins[own]=sha(Path(__file__));authenticate(pins)
        os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
        write(Path(str(PREFIX)+'.launch_manifest.json'),{'created_utc':datetime.now(timezone.utc).isoformat(),
         'supervisor_pid':os.getpid(),'supervisor':own,'supervisor_sha256':pins[own],
         'authenticated_input_sha256':pins,'command_argv':COMMAND,'CPU_affinity':sorted(os.sched_getaffinity(0)),
         'resources_before':budget(),'maximum_durable_job_bytes':98304,'maximum_log_bytes':4096,
         'authorization_basis':plan['authorization_basis'],'scope':'One bounded prefix diagnostic; no full authentication, fixture, correction or retry.'})
        process=subprocess.Popen(COMMAND,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,start_new_session=True)
        write(Path(str(PREFIX)+'.process.json'),{'supervisor_pid':os.getpid(),'timeout_pid':process.pid})
        selector=selectors.DefaultSelector();selector.register(process.stdout,selectors.EVENT_READ);logged=0;rejection=None
        with Path(str(PREFIX)+'.launch.log').open('xb') as logfile:
            while selector.get_map():
                for key,_ in selector.select(.2):
                    content=os.read(key.fd,16384)
                    if not content:selector.unregister(key.fileobj);continue
                    remaining=4096-logged;logfile.write(content[:remaining]);logfile.flush();logged+=min(len(content),remaining)
                    if len(content)>remaining:rejection='Diagnostic log limit exceeded'
                if used()>98304-8192:rejection='Diagnostic output reserve approached'
                if time.monotonic()-started>70:rejection='Diagnostic supervisor safety deadline'
                if rejection:stop(process)
        code=process.wait();authenticate(pins);after=budget();artifact=PREFIX/'diagnostic.json'
        data=json.loads(artifact.read_text()) if artifact.exists() else None
        if code==0 and (data is None or data.get('whole_publisher_MD5_authenticated') is not False
                       or data.get('accepted_Release109_or_gene_fixture') is not False):
            rejection='Missing or incorrectly labeled unauthenticated diagnostic artifact'
        receipt.update({'exit_code':code,'rejection':rejection,'timeout_pid':process.pid,
         'job_completed_within_contract':code==0 and rejection is None,
         'diagnostic_status':data.get('status') if data else None,'diagnostic_sha256':sha(artifact) if artifact.exists() else None,
         'resources_after':after,'all_pins_reauthenticated_after':True})
    except BaseException as error:
        stop(process);receipt.update({'error_type':type(error).__name__,'error':str(error),
                                      'exit_code':process.returncode if process is not None else None})
        try:authenticate(pins);receipt['all_pins_reauthenticated_after']=True
        except BaseException as error:receipt['all_pins_reauthenticated_after']=False;receipt['post_failure_hash_error']=str(error)
    receipt.update({'elapsed_seconds':time.monotonic()-started,'protocol_sha256':PROTOCOL_SHA,
                    'artifact_sha256_before_exit_receipt':{str(p.relative_to(ROOT)):sha(p) for p in files()}})
    write(Path(str(PREFIX)+'.exit.json'),receipt)
    if used()>98304:raise RuntimeError('Diagnostic output cap exceeded; evidence preserved')


if __name__=='__main__':main()
