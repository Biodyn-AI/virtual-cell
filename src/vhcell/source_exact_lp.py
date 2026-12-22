"""Bounded sparse CLI execution and exact full-source feasible-point checks.

This new stage does not change the frozen small exact_lp adapter. Calling the
CLI requires a separately reviewed recipe; source status is never evidence of
whole-model infeasibility, capacity optimality or physiological prediction.
"""

from fractions import Fraction as F
import hashlib
import json
import os
from pathlib import Path
import resource
import selectors
import subprocess
import time

from .exact_lp import TOOL_RECEIPT_SHA256,parse_solution
from .exact_support import from_csr,lift_flux,verify_flux,axis_bounds


def require_reviewed_plan(plan,actual_sha,requested_sha):
    if actual_sha!=requested_sha or plan.get('status')!='FROZEN_ROOT_REVIEWED':
        raise ValueError('A frozen root-reviewed recipe/hash is required before any CLI call')


def check_phase_budget(project_bytes,used_phase,additional,free_bytes,artifact_cap,metadata_reserve):
    if min(project_bytes,used_phase,additional,free_bytes,artifact_cap,metadata_reserve)<0:
        raise RuntimeError('Invalid phase budget')
    remaining=artifact_cap-used_phase
    if (remaining<additional or project_bytes+remaining+metadata_reserve>=1024**3
            or free_bytes-remaining-metadata_reserve<=1024**3):
        raise RuntimeError('Source phase/project/free-disk budget failed')


def verify_projected_feasibility(full,projection,solution):
    if solution.get('status')!='optimal' or solution.get('objective')!=F(0):
        raise ValueError('No accepted zero-objective feasible point; restricted failure is not full-model infeasibility')
    lifted=lift_flux(solution['primal'],projection['allowed'],len(full.column_ids))
    proof=verify_flux(full,lifted,allowed=projection['allowed'])
    proof.update({'zero_objective_feasible_point':True,'capacity_maximum_claim':False})
    return lifted,proof


def verify_axis_point(full,point,pairs,ceilings,index):
    expected=axis_bounds(full,pairs,ceilings,index)
    if len(point)!=len(full.column_ids):raise ValueError('Full source dimensions required')
    for pair in pairs:
        for j in pair:
            if point[j]!=expected[j][0] or expected[j][0]!=expected[j][1]:
                raise ValueError('Exact axis birth/delivery or cross-owner zero failed')


def wrapped_smoke_fixture():
    """Twelve exact diagonal requests plus one wrapped redundant binary64 row."""
    import numpy as np
    from scipy.sparse import csr_matrix
    matrix=np.vstack((np.eye(12),np.arange(1,13,dtype=np.float64)))
    matrix[-1,0]=.1
    # Also exceed the source's146-character fixed-bound lines, so the parser
    # smoke covers both wrapped expressions and long exact rational bounds.
    long_bound=F((1<<100)+3,(1<<130)+5)
    expected=tuple(F(1,j+2) for j in range(11))+(long_bound,)
    rhs=tuple(sum(F.from_float(float(a))*x for a,x in zip(row,expected)) for row in matrix)
    operator=from_csr(csr_matrix(matrix),[(0,1)]*11+[(long_bound,long_bound)],
        ['smoke_row_'+str(i) for i in range(13)],['smoke_col_'+str(i) for i in range(12)],rhs=rhs)
    return operator,expected


def _digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _verify_tool(tool):
    receipt=tool/'installation_receipt.json'
    if _digest(receipt)!=TOOL_RECEIPT_SHA256:raise ValueError('Pinned tool receipt changed')
    record=json.loads(receipt.read_text())
    if any(_digest(tool/name)!=sha for name,sha in record['file_SHA256'].items()):
        raise ValueError('Pinned tool file changed')


def _bounded_process(command,directory,environment,cpu_seconds,wall_seconds,file_bytes,log_bytes):
    """Drain both pipes concurrently, killing only this child on a hard cap."""
    def limits():
        resource.setrlimit(resource.RLIMIT_CPU,(cpu_seconds,cpu_seconds))
        resource.setrlimit(resource.RLIMIT_FSIZE,(file_bytes,file_bytes))
    started=time.monotonic();selector=selectors.DefaultSelector();process=None
    counts={'stdout':0,'stderr':0}
    with (directory/'stdout.log').open('wb') as stdout,(directory/'stderr.log').open('wb') as stderr:
        try:
            process=subprocess.Popen(command,cwd=directory,env=environment,
                stdout=subprocess.PIPE,stderr=subprocess.PIPE,preexec_fn=limits)
            for pipe,label,handle in [(process.stdout,'stdout',stdout),(process.stderr,'stderr',stderr)]:
                os.set_blocking(pipe.fileno(),False)
                selector.register(pipe,selectors.EVENT_READ,(label,handle))
            while selector.get_map():
                remaining=wall_seconds-(time.monotonic()-started)
                if remaining<=0:raise TimeoutError('Native CLI wall-time cap')
                for key,_ in selector.select(min(.1,remaining)):
                    chunk=os.read(key.fd,8192)
                    if not chunk:selector.unregister(key.fileobj);key.fileobj.close();continue
                    label,handle=key.data;room=log_bytes-counts[label]
                    handle.write(chunk[:max(0,room)]);counts[label]+=min(len(chunk),max(0,room))
                    if len(chunk)>room:raise RuntimeError('Native '+label+' log cap exceeded')
            returncode=process.wait(timeout=max(.01,wall_seconds-(time.monotonic()-started)))
            return {'returncode':returncode,'wall_seconds':time.monotonic()-started,'log_bytes':counts}
        finally:
            selector.close()
            if process is not None:
                if process.poll() is None:process.kill()
                process.wait()
                for pipe in [process.stdout,process.stderr]:
                    if pipe is not None and not pipe.closed:pipe.close()


def invoke_sparse_cli(lp_text,tool_directory,output_directory,*,rows,columns,
                      cpu_seconds,wall_seconds,file_bytes,log_bytes,phase_guard):
    """Execute only when called by a frozen reviewed driver; retain failures."""
    if (any(type(x) is not int for x in [cpu_seconds,wall_seconds,file_bytes,log_bytes,rows,columns])
            or not 1<=cpu_seconds<=60 or not 1<=wall_seconds<=70
            or not 1<=file_bytes<=512*1024 or not 1<=log_bytes<=64*1024
            or not 1<=rows<=20000 or not 1<=columns<=20000):
        raise ValueError('Explicit bounded child/resource dimensions required')
    payload=lp_text.encode()
    if len(payload)>file_bytes:raise ValueError('LP input exceeds declared per-file cap')
    # Reserve worst-case solution, both logs, input and compact receipts BEFORE
    # starting a child. The controller additionally enforces its whole phase.
    phase_guard(len(payload)+file_bytes+2*log_bytes+16384)
    tool=Path(tool_directory).resolve();output=Path(output_directory).resolve()
    _verify_tool(tool);output.mkdir(parents=True,exist_ok=False)
    (output/'problem.lp').write_bytes(payload)
    command=[str(tool/'usr/bin/esolver'),'-L','-O','solution.sol','problem.lp']
    limits={'cpu_seconds':cpu_seconds,'wall_seconds':wall_seconds,'per_file_bytes':file_bytes,'each_log_bytes':log_bytes}
    (output/'invocation.json').write_text(json.dumps({'command':command,'limits':limits,
        'LP_SHA256':hashlib.sha256(payload).hexdigest(),'tool_receipt_SHA256':TOOL_RECEIPT_SHA256},indent=2)+'\n')
    try:
        environment=dict(os.environ,LD_LIBRARY_PATH=str(tool/'usr/lib/x86_64-linux-gnu'),LC_ALL='C')
        exit_record=_bounded_process(command,output,environment,cpu_seconds,wall_seconds,file_bytes,log_bytes)
        (output/'exit.json').write_text(json.dumps(exit_record,indent=2)+'\n')
        _verify_tool(tool)
        if exit_record['returncode']!=0:raise RuntimeError('Native CLI nonzero exit; raw artifacts preserved')
        solution_path=output/'solution.sol'
        if solution_path.stat().st_size>file_bytes:raise RuntimeError('Native solution file cap exceeded')
        solution=parse_solution(solution_path.read_text(),columns,rows)
        (output/'cli_receipt.json').write_text(json.dumps({'status':solution['status'],
            'source_wrapper_SHA256':_digest(Path(__file__)),'tool_receipt_SHA256':TOOL_RECEIPT_SHA256,
            'file_SHA256':{p.name:_digest(p) for p in output.iterdir() if p.is_file()}},indent=2)+'\n')
        phase_guard(0)
        return solution
    except Exception as error:
        (output/'failure.json').write_text(json.dumps({'error':str(error),
            'source_wrapper_SHA256':_digest(Path(__file__)),'source_model_infeasibility_claim':False},indent=2)+'\n')
        raise
