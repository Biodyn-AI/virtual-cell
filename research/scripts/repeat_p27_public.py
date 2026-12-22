"""Issue all registered local and pooled original regressors with one bounded numerical job at a time."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from repeat_p21_cross_sectional_public import run, sha


def dispatch(folder, physical,marker='p27'):
    stage=folder/'public';stage.mkdir(exist_ok=True)
    spec=physical/'f76_fast_original/hydrated_originals.json'
    cache=Path(json.loads(spec.read_text())['directory'])
    if (cache/'cache_verification.json').read_bytes()!=spec.read_bytes():
        raise ValueError('Different published weights or scientific runtime')
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',OMP_NUM_THREADS='1',
             OMP_THREAD_LIMIT='1',MKL_NUM_THREADS='1',OMP_WAIT_POLICY='PASSIVE',KMP_BLOCKTIME='0',
             HF_HUB_CACHE=str(cache/'hub'),HF_HUB_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',
             PYTHONPATH=os.pathsep.join((str(cache/'runtime'),str(Path(__file__).parent))),
             VCELL_JOB_LOCK='/tmp/vcell-kumo-erk-resident-footprint.lock')
    remaining={'unc','cambridge'};queue=[]
    while queue or remaining:
        for site in sorted(remaining):
            record=folder/(site+'_packets.json')
            if record.exists():
                packets=json.loads(record.read_text())['packets']
                queue.extend((label,engine,digest) for label,digest in packets.items()
                             for engine in ('kumo_medium','tabicl'))
                remaining.remove(site)
        if not queue:
            time.sleep(10);continue
        label,engine,packet=queue.pop(0)
        if sha(folder/(label+'_packet.npz'))!=packet:raise ValueError(label)
        side=stage/(label+'_'+engine+'.json')
        if side.exists():
            if json.loads(side.read_text())['packet']!=packet:raise ValueError('Mismatched recovered public fit')
            continue
        guard=stage/(label+'_'+engine+'_footprint.json')
        command=[sys.executable,physical/'guard_job.py','1.5',guard,'/usr/bin/nice','-n','10',sys.executable,'-u',
                 Path(__file__), 'run', folder,physical,label,engine,marker]
        with side.with_suffix('.log').open('ab') as stream:
            subprocess.run(list(map(str,command)),env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
    report={}
    for site in ('unc','cambridge'):
        packets=json.loads((folder/(site+'_packets.json')).read_text())['packets']
        for name,digest in packets.items():
            for engine in ('kumo_medium','tabicl'):
                side=stage/(name+'_'+engine+'.json')
                rec=json.loads(side.read_text())
                if rec['packet']!=digest or rec['output']!=sha(side.with_suffix('.npz')) or rec['query_'+marker+'_read']:
                    raise ValueError(name)
                report[side.name]=sha(side)
    dst=stage/'public_complete.json';part=dst.with_suffix('.partial')
    part.write_text(json.dumps(report,indent=2)+'\n');part.replace(dst)


def grouped_run(folder,physical,label,engine,marker='p27'):
    # The outer guard admits at most four small independent initializations per visit.
    # Each official process releases all estimator state before its successor starts.
    if '_w' not in label:
        run(folder,physical,engine,label,target_marker=marker)
        return
    site=label.split('_w')[0]
    roster=json.loads((folder/(site+'_packets.json')).read_text())['packets']
    stage=folder/'public'
    candidates=[label]+[n for n in roster if '_w' in n and n!=label]
    batch=[n for n in candidates if not (stage/(n+'_'+engine+'.json')).exists()][:4]
    completed={}
    for name in batch:
        if sha(folder/(name+'_packet.npz'))!=roster[name]:raise ValueError(name)
        sub=[sys.executable,'-u',__file__,'single',str(folder),str(physical),name,engine,marker]
        subprocess.run(sub,check=True)
        proof=stage/(name+'_'+engine+'.json')
        row=json.loads(proof.read_text())
        if row['packet']!=roster[name] or row['query_'+marker+'_read'] or row['output']!=sha(proof.with_suffix('.npz')):raise ValueError(name)
        completed[name]=sha(proof)
    note=stage/('group_'+label+'_'+engine+'.json')
    note.write_text(json.dumps(dict(receipts=completed,guard=label+'_'+engine+'_footprint.json',shared_guard_gib=1.5),indent=2)+'\n')


if __name__=='__main__':
    mode,folder,physical=sys.argv[1:4];folder,physical=Path(folder),Path(physical)
    if mode=='run':grouped_run(folder,physical,sys.argv[4],sys.argv[5],*sys.argv[6:])
    elif mode=='single':run(folder,physical,sys.argv[5],sys.argv[4],target_marker=(sys.argv[6] if len(sys.argv)>6 else 'p27'))
    elif mode=='dispatch':dispatch(folder,physical,*sys.argv[4:])
    else:raise ValueError(mode)
