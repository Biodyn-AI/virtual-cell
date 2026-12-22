"""Read-only source arithmetic on individual zero-pool boundary points."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import time

from vhcell.rbc_boundary_faces import audit_initial_boundary_faces
from vhcell.rbc_numerics import parse_source

ROOT=Path(__file__).resolve().parents[1]
SOURCE=Path('/run/user/1000/vhcell-rbc-source-xuruoe30/masspy_784bda55a745/WholeCellRBC_MA_Rates.xml')
SOURCE_SHA='2c75bdcc2cffd8abc1a6fad60c6699a9ead7a39e965c189bf60260c5e6f6428d'
OUTPUT=ROOT/'results/rbc_initial_boundary_faces_v1.json'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if OUTPUT.exists():raise ValueError('Fresh diagnostic output required')
    if sha(SOURCE)!=SOURCE_SHA:raise ValueError('Unchanged pinned MA source required')
    phase=ROOT/'results/resource_budget_phase_v4.json'
    if sha(phase)!='ae60cddd74f01eff9e15a57dfd382d2a8f022bece7686d2fcb6264020f2c1e73':
        raise ValueError('Registered phase4 budget required')
    visible=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
    if visible+3*1024**2+65536>=1024**3 or shutil.disk_usage(ROOT).free-65536<1024**3:
        raise ValueError('Project/reserve/free-space guards')
    inputs=[SOURCE,phase,Path(__file__),ROOT/'src/vhcell/rbc_numerics.py',
        ROOT/'src/vhcell/rbc_boundary_faces.py',ROOT/'tests/test_rbc_boundary_faces.py',
        ROOT/'results/rbc_ma_saved_independent_review_v2.json']
    pins={str(p):sha(p) for p in inputs}
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_CPU,(15,20))
    resource.setrlimit(resource.RLIMIT_AS,(256*1024**2,)*2)
    started=time.monotonic()
    model=parse_source(SOURCE.read_bytes())
    if len(model['dynamic'])!=107 or len(model['reactions'])!=143:raise ValueError('Accepted source shape required')
    report=audit_initial_boundary_faces(model)
    if any(sha(Path(p))!=expected for p,expected in pins.items()):raise ValueError('Diagnostic inputs changed')
    report.update({'created_UTC':datetime.now(timezone.utc).isoformat(),'input_sha256':pins,
        'elapsed_seconds':time.monotonic()-started,'project_bytes_before':visible,
        'test_first':'Missing-module failure then four synthetic tests passed before source arithmetic.',
        'scope':'Individual zero-pool source-coordinate points; all other species retain source initials. No JIT, ODE, intervention forecast or new physical-unit interpretation.',
        'interpretation':'Numerical outward cases constrain depletion-domain claims. Passing other sampled faces is not a global positivity proof. Existing accepted v2 trajectories remain unchanged.'})
    body=json.dumps(report,indent=2,allow_nan=False)+'\n'
    if len(body.encode())>65536:raise ValueError('64KiB diagnostic output cap')
    with OUTPUT.open('x') as f:f.write(body)
    print(json.dumps({'faces':report['faces_checked'],'outward':len(report['outward_cases']),
        'undefined':len(report['undefined_cases']),'receipt_sha256':sha(OUTPUT)}))


if __name__=='__main__':main()
