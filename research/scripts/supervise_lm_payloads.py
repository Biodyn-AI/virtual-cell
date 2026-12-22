#!/usr/bin/env python3
"""External data-only watchdog; clean only our controller/owned descendants.

Linux subreaper status is local to this supervisor process. It keeps orphaned
decompressor descendants reachable through our own children list even when a
controller/group leader exits; no process-table-wide search or kill is used.
"""
import argparse
import ctypes
import errno
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import selectors
import shutil
import signal
import subprocess
import sys
import time

ROOT=Path('/home/ubuntu/virtual-human-cell')
LOG_CAP=32768
EXIT_CAP=16384


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def process_info(pid):
    try:
        path=Path('/proc')/str(pid);fields=(path/'stat').read_text().rsplit(')',1)[1].split()
        return {'pid':pid,'uid':path.stat().st_uid,'state':fields[0],'ppid':int(fields[1]),
                'pgid':int(fields[2]),'sid':int(fields[3]),'starttime':int(fields[19])}
    except (FileNotFoundError,ProcessLookupError):return None


def owned_descendants():
    """Traverse only children of this process, including adopted orphans."""
    result=[];pending=[os.getpid()];seen=set()
    while pending:
        parent=pending.pop()
        try:children=(Path('/proc')/str(parent)/'task'/str(parent)/'children').read_text().split()
        except (FileNotFoundError,ProcessLookupError):continue
        for value in children:
            pid=int(value)
            if pid in seen:continue
            seen.add(pid);info=process_info(pid)
            if info is None:continue
            if info['uid']!=os.getuid():raise RuntimeError('Unexpected UID in owned child tree')
            result.append(info);pending.append(pid)
            if len(result)>1024:raise RuntimeError('Owned child-count cap')
    return result


def signal_owned(info,signum):
    """Use pidfd identity plus starttime to avoid signaling a reused PID."""
    libc=pidfd_api();handle=libc.pidfd_open(info['pid'],0)
    if handle<0:
        if ctypes.get_errno()==errno.ESRCH:return
        raise OSError(ctypes.get_errno(),'pidfd_open failed')
    try:
        current=process_info(info['pid'])
        if current and current['uid']==os.getuid() and current['starttime']==info['starttime']:
            if libc.pidfd_send_signal(handle,signum,None,0):
                if ctypes.get_errno()!=errno.ESRCH:raise OSError(ctypes.get_errno(),'pidfd_send_signal failed')
    except ProcessLookupError:pass
    finally:os.close(handle)


def pidfd_api():
    # This uv Python was built without Python pidfd wrappers. The verified
    # host glibc2.39 exports the same APIs declared in sys/pidfd.h.
    libc=ctypes.CDLL(None,use_errno=True)
    if not hasattr(libc,'pidfd_open') or not hasattr(libc,'pidfd_send_signal'):
        raise RuntimeError('Host libc pidfd support required')
    libc.pidfd_open.argtypes=[ctypes.c_int,ctypes.c_uint];libc.pidfd_open.restype=ctypes.c_int
    libc.pidfd_send_signal.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_uint]
    libc.pidfd_send_signal.restype=ctypes.c_int
    return libc


def reap_adopted(controller_pid):
    for info in owned_descendants():
        if info['pid']==controller_pid or info['ppid']!=os.getpid():continue
        try:os.waitpid(info['pid'],os.WNOHANG)
        except ChildProcessError:pass


def supervised(command,log_path,wall_seconds=300,grace_seconds=5,probe=lambda:None,log_cap=LOG_CAP,observe=lambda line:None):
    if not sys.platform.startswith('linux'):
        raise RuntimeError('Linux pidfd/subreaper support required before launching')
    libc=pidfd_api();previous=ctypes.c_int()
    descriptor=libc.pidfd_open(os.getpid(),0)
    if descriptor<0:raise OSError(ctypes.get_errno(),'Kernel pidfd support required before launching')
    os.close(descriptor)
    if libc.prctl(37,ctypes.byref(previous),0,0,0) or libc.prctl(36,1,0,0,0):
        raise OSError(ctypes.get_errno(),'Cannot enable process-local child subreaper')
    started=time.monotonic();selector=selectors.DefaultSelector();controller=None
    stop=None;terminated_at=None;written=0;pending=b'';ledger={};external=[];result={}
    old_handlers={key:signal.getsignal(key) for key in [signal.SIGTERM,signal.SIGINT]}
    for key in old_handlers:signal.signal(key,lambda number,frame:external.append(number))
    original_affinity=os.sched_getaffinity(0)
    try:
        # Parent and all descendants inherit this single CPU. Restore it only
        # for the in-process software fixtures after every owned child exits.
        os.sched_setaffinity(0,{min(original_affinity)})
        with Path(log_path).open('xb') as log:
            controller=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                env={'PATH':'/usr/bin:/bin','LC_ALL':'C','PYTHONDONTWRITEBYTECODE':'1'},start_new_session=True)
            os.set_blocking(controller.stdout.fileno(),False);selector.register(controller.stdout,selectors.EVENT_READ)
            while True:
                now=time.monotonic();snapshot=owned_descendants()
                for info in snapshot:ledger[(info['pid'],info['starttime'])]=info
                code=controller.poll()
                alive=[item for item in snapshot if item['state'] not in ['Z','X']
                       and not (code is not None and item['pid']==controller.pid)]
                if stop is None:
                    try:probe()
                    except Exception as error:stop=type(error).__name__+': '+str(error)
                    if external:stop='Supervisor received termination signal '+str(external[0])
                    if now-started>=wall_seconds:stop='External wall deadline'
                    if code is not None and alive:stop='Owned descendants remained after controller exit'
                if stop is not None:
                    if terminated_at is None:
                        terminated_at=now
                        for info in reversed(alive):signal_owned(info,signal.SIGTERM)
                    elif now-terminated_at>=grace_seconds:
                        for info in reversed(alive):signal_owned(info,signal.SIGKILL)
                    if now-terminated_at>grace_seconds+2:
                        raise RuntimeError('Owned descendant cleanup exceeded grace')
                reap_adopted(controller.pid)
                if code is not None and not alive and not selector.get_map():break
                for key,_ in selector.select(.05):
                    try:chunk=os.read(key.fd,8192)
                    except BlockingIOError:continue
                    if not chunk:selector.unregister(key.fileobj);continue
                    room=log_cap-written;log.write(chunk[:max(0,room)]);log.flush();written+=min(len(chunk),max(0,room))
                    if len(chunk)>room and stop is None:stop='Controller log cap'
                    pending+=chunk
                    if len(pending)>log_cap:pending=pending[-log_cap:]
                    while b'\n' in pending:
                        line,pending=pending.split(b'\n',1)
                        try:observe(line)
                        except Exception as error:
                            if stop is None:stop='Observation guard: '+str(error)
            code=controller.wait()
            result={'passed':code==0 and stop is None,'controller_returncode':code,'stop_reason':stop,
                'wall_seconds':time.monotonic()-started,'log_bytes':written,'log_SHA256':digest(log_path),
                'owned_processes':list(ledger.values()),'cleanup_method':'Process-local subreaper; own-child traversal and starttime-checked pidfd signals; no process-table-wide kill'}
    finally:
        # Handle exceptions in I/O/probes as well as the normal watchdog path.
        for info in reversed(owned_descendants()):signal_owned(info,signal.SIGKILL)
        if controller is not None:
            controller.wait();controller.stdout.close()
            until=time.monotonic()+1
            while owned_descendants() and time.monotonic()<until:
                reap_adopted(controller.pid);time.sleep(.01)
        selector.close()
        remaining=owned_descendants()
        result['owned_descendants_remaining_at_exit']=remaining
        if remaining:result.update({'passed':False,'cleanup_error':'Owned descendants remained after cleanup grace'})
        for key,handler in old_handlers.items():signal.signal(key,handler)
        os.sched_setaffinity(0,original_affinity)
        if libc.prctl(36,previous.value,0,0,0):raise OSError(ctypes.get_errno(),'Cannot restore process-local subreaper flag')
    return result


def main():
    if hasattr(os,'sched_setaffinity'):os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--protocol',type=Path,required=True);parser.add_argument('--protocol-sha',required=True)
    args=parser.parse_args();plan=json.loads(args.protocol.read_text())
    spec=importlib.util.spec_from_file_location('stage',ROOT/'scripts/stage_lm_payloads.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.require_frozen(plan,digest(args.protocol),args.protocol_sha);module.authenticate(plan)
    if plan['input_SHA256'].get('scripts/supervise_lm_payloads.py')!=digest(__file__):raise ValueError('Frozen supervisor source pin required')
    if plan['maximum_current_durable_receipt_bytes']+LOG_CAP+EXIT_CAP>128*1024:
        raise ValueError('Freeze controller receipt cap at most80KiB, plus32KiB log/16KiB exit:128KiB total')
    log=ROOT/'runs/lm_payload_stage_v1.log';output=ROOT/'results/isosplicer_lm_payload_stage_v1_exit.json'
    if log.exists() or output.exists():raise ValueError('Fresh outer log/exit required')
    prefixes=[Path(plan['source_private_prefix']),Path(plan['Python_metadata_private_prefix'])];observed=[];last=[0.]
    def observe(line):
        try:entry=json.loads(line)
        except (ValueError,UnicodeError):return
        if 'private_prefix' in entry:
            prefix=Path(entry['private_prefix']);user=Path('/run/user')/str(os.getuid())
            if prefix.parent!=user or not prefix.name.startswith('vhcell-lm-payloads-') or prefix.stat().st_uid!=os.getuid():
                raise ValueError('Unexpected private payload prefix')
            if prefix not in observed:observed.append(prefix)
    def probe():
        if digest(args.protocol)!=args.protocol_sha:raise ValueError('Frozen protocol changed')
        mem=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
        if mem<plan['minimum_MemAvailable_bytes'] or min(shutil.disk_usage(ROOT).free,shutil.disk_usage('/run/user/'+str(os.getuid())).free)<1024**3:
            raise RuntimeError('External RAM/root/tmpfs floor failed')
        if time.monotonic()-last[0]>.5:
            project=sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file())
            if project+plan['other_durable_reserve_bytes']+128*1024>=1024**3:raise RuntimeError('External project/reserved-metadata cap')
            total=sum(path.stat().st_size for prefix in prefixes+observed for path in prefix.rglob('*') if path.is_file())
            if total>plan['phase_private_file_cap_bytes']:raise RuntimeError('External actual private-file cap')
            last[0]=time.monotonic()
    probe()
    command=[sys.executable,str(ROOT/'scripts/stage_lm_payloads.py'),'run','--protocol',str(args.protocol.resolve()),'--protocol-sha',args.protocol_sha]
    try:result=supervised(command,log,wall_seconds=plan['wall_seconds'],probe=probe,observe=observe)
    except Exception as error:result={'passed':False,'supervisor_error':type(error).__name__+': '+str(error)}
    try:
        module.authenticate(plan)
        if digest(args.protocol)!=args.protocol_sha:raise ValueError('Frozen protocol changed at supervisor exit')
        result['frozen_inputs_unchanged_at_exit']=True
    except Exception as error:result['passed']=False;result['exit_integrity_error']=str(error)
    result.update({'protocol_SHA256':args.protocol_sha,'supervisor_SHA256':digest(__file__),
                   'observed_private_payload_prefixes':[str(p) for p in observed],'package_binary_import_install_or_build':False})
    body=json.dumps(result,indent=2)+'\n'
    if len(body.encode())>EXIT_CAP:raise RuntimeError('External exit receipt cap')
    with output.open('x') as handle:handle.write(body)
    print(json.dumps({'passed':result['passed'],'receipt':str(output),'SHA256':digest(output)}))
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()
