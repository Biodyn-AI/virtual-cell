import json
import sys
import subprocess

from repeat_turnover_guarded_retry import exceeded_footprint, guarded_tabicl


def test_existing_second_footprint_is_preserved_before_a_larger_serial_retry(tmp_path,monkeypatch):
    p=tmp_path/'cpu.json'
    for name,gib in ((tmp_path/'cpu_small_attempt.json',1.5),(p,2.5)):
        limit=int(gib*2**30)
        name.write_text(json.dumps(dict(limit=limit,reason='footprint or swap limit',
                                        status=-15,peak_observed_physical_bytes=limit+20)))
    calls=[]
    def checked(command,**kwargs):
        calls.append((command,kwargs['env']))
        return subprocess.CompletedProcess(command,0)
    monkeypatch.setattr(subprocess,'run',checked)
    guarded_tabicl('guard.py',p,['native','design'],{},None)
    assert len(calls)==1 and calls[0][0][2]=='3.5'
    assert calls[0][1]['VCELL_JOB_LOCK']=='/tmp/vcell-primary-inference.lock'
    assert exceeded_footprint(tmp_path/'cpu_middle_attempt.json',2.5)


def test_retry_requires_a_measured_footprint_breach(tmp_path):
    receipt = tmp_path / 'guard.json'
    assert not exceeded_footprint(receipt, 1.5)
    limit = int(1.5 * 1024**3)
    for reason, peak, status, expected in (
        ('child exited', limit + 1, 0, False),
        ('footprint or swap limit', limit - 1, -15, False),
        ('footprint or swap limit', limit + 1, -15, True),
    ):
        receipt.write_text(json.dumps(dict(reason=reason, peak_observed_physical_bytes=peak,
                                           status=status, limit=limit)))
        assert exceeded_footprint(receipt, 1.5) == expected
        assert not exceeded_footprint(receipt, 2.5)


def test_fallback_preserves_the_original_fit_and_moves_to_the_existing_serial_slot(tmp_path):
    guard = tmp_path / 'guard.py'
    guard.write_text("""import json, os, sys
from pathlib import Path
gib, dest = sys.argv[1:3]
limit = int(float(gib) * 1024**3)
fail = gib == '1.5'
Path(dest).write_text(json.dumps(dict(limit=limit, reason='footprint or swap limit' if fail else 'child exited',
    peak_observed_physical_bytes=limit+1 if fail else 1000, status=-15 if fail else 0,
    arguments=sys.argv[3:], allocation=os.environ['VCELL_JOB_LOCK'])))
sys.exit(75 if fail else 0)
""")
    receipt = tmp_path / 'physical.json'
    fit = [sys.executable, 'native-unchanged', 'physical-packet']
    with (tmp_path / 'issue.log').open('wb') as log:
        guarded_tabicl(guard, receipt, fit, {'VCELL_JOB_LOCK': 'small'}, log)
    prior = receipt.with_name('physical_small_attempt.json')
    small, large = (json.loads(path.read_text()) for path in (prior, receipt))
    assert small['arguments'] == large['arguments'] == fit
    assert small['allocation'] == 'small'
    assert large['allocation'] == '/tmp/vcell-primary-inference.lock'
    assert exceeded_footprint(prior, 1.5) and large['status'] == 0
