"""Run one isolated Linux model process under the granted one-core host-memory ceiling."""
import json
from datetime import datetime,timezone
from pathlib import Path
import subprocess
import sys
import time


def run(receipt,command):
    if receipt.is_file():
        previous=json.loads(receipt.read_text())
        if previous['command']!=command:raise ValueError('Different command already owns this GPU receipt')
        return previous['status']
    cutoff=Path('/workspace/f115/new_calls_until.txt')
    if cutoff.exists() and datetime.now(timezone.utc)>=datetime.fromisoformat(cutoff.read_text().strip()):
        return 75
    # The two engines share the larger limit only for serial wide CPU references.
    medium_cpu=command[-4]=='kumo_medium' and command[-3] in ('cpu','cpu_spilled') and command[-2:] in (['256','wide_cpu_reference'],['256','wide_spilled_cpu'])
    tabicl_cpu=command[-3:]==['cpu','192','wide_cpu']
    accepted=Path('/workspace/f115/gpu/scientific_eight_controls.json')
    wide_gpu=(len(command)>=5 and '_raw_' in command[-5] and command[-4] in ('kumo_small','kumo_medium') and
              command[-3:-1]==['gpu','0'] and accepted.is_file() and len(json.loads(accepted.read_text()))==8)
    transfer_129=(len(command)>=5 and command[-5] in ('/workspace/f115/transfer129/spilled/repeat_turnover_24h_transfer129_fit.py',
                  '/workspace/f115/transfer129/native_layout/repeat_turnover_24h_transfer129_fit.py')
                  and command[-2] in ('kumo_medium','kumo_large') and command[-1] in ('first','repeat'))
    peak=0;limit=(6 if medium_cpu or tabicl_cpu or wide_gpu or transfer_129 else 3)*2**30;start=time.monotonic()
    # The paid pod's actual cgroup includes cache and jobs from every project lane.
    cgroup=Path('/sys/fs/cgroup');ceiling=int((cgroup/'memory.max').read_text());current=int((cgroup/'memory.current').read_text())
    while ceiling-current<limit+2**30:
        if cutoff.exists() and datetime.now(timezone.utc)>=datetime.fromisoformat(cutoff.read_text().strip()):return 75
        time.sleep(2);current=int((cgroup/'memory.current').read_text())
    with subprocess.Popen(command) as process:
        while process.poll() is None:
            try:
                values=Path(f'/proc/{process.pid}/status').read_text().splitlines()
            except FileNotFoundError:continue
            rss=next((int(line.split()[1])*1024 for line in values if line.startswith('VmRSS:')),0)
            peak=max(peak,rss)
            if peak>limit:process.kill()
            time.sleep(.075)
        status=process.wait()
    receipt.write_text(json.dumps(dict(command=command,status=status,peak_rss=peak,limit=limit,
                       cgroup_limit=ceiling,cgroup_at_admission=current,elapsed=time.monotonic()-start),indent=2)+'\n')
    return status


if __name__=='__main__':sys.exit(run(Path(sys.argv[1]),sys.argv[2:]))
