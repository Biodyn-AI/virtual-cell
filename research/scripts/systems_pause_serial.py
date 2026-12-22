"""Scheduling-only recovery for 1022 when simultaneous processes cannot resume."""
from contextlib import contextmanager
import subprocess
import sys
import time

from scripts import systems_pause_score as assessment
from scripts import systems_pause_verify as review


def enough(level,available):
    return level in (1,2) and available>=40


def wait_serial():
    if sys.platform!='darwin':
        return
    while True:
        level = int(subprocess.check_output(['sysctl','-n','kern.memorystatus_vm_pressure_level']))
        report = subprocess.check_output(['/usr/bin/memory_pressure','-Q'],text=True)
        available = int(report.strip().split()[-1].rstrip('%'))
        if enough(level,available):
            print('Serial memory check',level,available,flush=True)
            return
        time.sleep(10)


def pending(folder,keys):
    remaining = []
    for key in keys:
        if not (folder/key).exists():
            remaining.append(key)
        elif not (folder/key/'comparisons.json.gz').is_file():
            raise ValueError(f'Incomplete existing output {key}')
    return remaining


@contextmanager
def serial():
    # Preserve the frozen scoring calculations. Only the inter-panel scheduler
    # changes in this dedicated process. Never use with concurrent panel workers.
    assert assessment.prev is review.historical
    original = assessment.prev.normal_pressure
    wait_serial()
    try:
        assessment.prev.normal_pressure = wait_serial
        yield
    finally:
        assessment.prev.normal_pressure = original


def resume(lock,issue,manifest):
    tab = assessment.approved(lock,issue,manifest)
    todo = pending(assessment.OUT,tab['files'])
    assert all(k.rsplit('_',1)[0].endswith('protein') for k in todo)
    selected = dict(tab,files={k:tab['files'][k] for k in todo})
    for part in assessment.PARTS:
        if any(k.endswith('_'+part) for k in todo):
            assessment.score(selected,part)
    assert not pending(assessment.OUT,tab['files'])


if __name__=='__main__':
    with serial():
        if len(sys.argv)==2:
            review.main(sys.argv[1])
        else:
            resume(*sys.argv[1:])
