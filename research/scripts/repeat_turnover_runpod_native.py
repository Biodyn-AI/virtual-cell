"""Run one original protein comparison in the private Linux CPU environment."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workspace', type=Path)
    parser.add_argument('family')
    parser.add_argument('case')
    parser.add_argument('engine', choices=('kumo_small','kumo_medium','tabdpt'))
    parser.add_argument('label')
    args = parser.parse_args()
    root = args.workspace.resolve()
    cutoff=root/'new_calls_until.txt'
    if cutoff.exists() and datetime.now(timezone.utc)>=datetime.fromisoformat(cutoff.read_text().strip()):
        sys.exit(75)
    stage = root/'analyses'/args.family/'originals'
    post = root/'analyses/2026-12-07-repeat-tabdpt-gpu/post_reboot'
    packet = json.loads((stage/(args.case+'_packet.json')).read_text())
    if args.engine not in packet['engines'] or packet['held_protein_outcomes'] != 0:
        raise ValueError('Unregistered engine or receiving outcomes in packet')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', HF_HUB_CACHE=str(root/'cache/hub'),
               VCELL_TURNOVER_CHUNK_LOCK=str(root/'turnover-chunks.lock'),
               OMP_NUM_THREADS='2', OMP_THREAD_LIMIT='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2',
               PYTHONPATH=os.pathsep.join(map(str,(root/'scripts',root/'cache/runtime'))))
    command = ['taskset','-c','56,57','prlimit','--as=4294967296',str(root/'venv/bin/python'),'-u',
               str(root/'scripts/repeat_turnover_change_originals.py'),str(stage),str(post),args.case,args.engine]
    start = time.monotonic()
    with (root/(args.label+'.log')).open('a') as log:
        status = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    receipt = dict(command=command, chunk_lock=env['VCELL_TURNOVER_CHUNK_LOCK'],
                   elapsed_seconds=time.monotonic()-start, maximum_rss_bytes=1024*usage.ru_maxrss,
                   cpu_seconds=usage.ru_utime+usage.ru_stime, status=status, packet=packet['packet'])
    (root/(args.label+'_resources.json')).write_text(json.dumps(receipt,indent=2)+'\n')
    sys.exit(status)
