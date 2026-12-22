"""Repeat an unchanged protein-model fit in the larger shared slot after measured exhaustion."""
import json
from pathlib import Path
import shutil
import subprocess
import sys


def exceeded_footprint(receipt, gib):
    if not receipt.is_file():
        return False
    report = json.loads(receipt.read_text())
    return (report['limit'] == int(gib * 1024**3)
            and report['reason'] == 'footprint or swap limit'
            and report['status'] != 0
            and report['peak_observed_physical_bytes'] > report['limit'])


def guarded_tabicl(guard, receipt, fit, environment, log):
    receipt = Path(receipt)
    first_attempt = receipt.with_name(receipt.stem + '_small_attempt.json')
    if not first_attempt.exists():
        if not exceeded_footprint(receipt, 1.5):
            original = [sys.executable, guard, '1.5', receipt, *fit]
            run = subprocess.run(original, env=environment, stdout=log, stderr=subprocess.STDOUT)
            if run.returncode == 0:
                return
            if run.returncode != 75 or not exceeded_footprint(receipt, 1.5):
                run.check_returncode()
        shutil.copy2(receipt, first_attempt)
    if not exceeded_footprint(first_attempt, 1.5):
        raise ValueError('The retained attempt did not exceed the first footprint allocation')

    # The larger individual limit remains inside the existing, serialized primary allocation.
    shared = dict(environment, VCELL_JOB_LOCK='/tmp/vcell-primary-inference.lock')
    middle_attempt = receipt.with_name(receipt.stem + '_middle_attempt.json')
    if not middle_attempt.exists():
        if not exceeded_footprint(receipt, 2.5):
            retry = [sys.executable, guard, '2.5', receipt, *fit]
            run = subprocess.run(retry, env=shared, stdout=log, stderr=subprocess.STDOUT)
            if run.returncode == 0:
                return
            if run.returncode != 75 or not exceeded_footprint(receipt, 2.5):
                run.check_returncode()
        shutil.copy2(receipt, middle_attempt)
    if not exceeded_footprint(middle_attempt, 2.5):
        raise ValueError('The retained second attempt did not exceed its allocation')
    retry = [sys.executable, guard, '3.5', receipt, *fit]
    subprocess.run(retry, env=shared, stdout=log, stderr=subprocess.STDOUT, check=True)
