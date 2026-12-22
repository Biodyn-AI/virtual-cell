"""Linux-only trusted Python children exercise external deadline/cleanup."""
import importlib.util
from pathlib import Path
import os
import sys
import tempfile
import time
import unittest
from unittest import mock

SPEC=importlib.util.spec_from_file_location('lm_supervisor',Path(__file__).resolve().parents[1]/'scripts/supervise_lm_payloads.py')
MODULE=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(MODULE)


@unittest.skipUnless(sys.platform.startswith('linux'),'Linux subreaper/pidfd supervisor')
class ExternalSupervisor(unittest.TestCase):
    def gone(self,pid):
        with self.assertRaises(ProcessLookupError):os.kill(pid,0)

    def test_wall_timeout_cleans_new_session_descendant_after_leader_exit(self):
        code='import subprocess,sys,os;child=subprocess.Popen([sys.executable,"-c","import time;time.sleep(5)"],start_new_session=True);print(os.getpid(),child.pid,flush=True)'
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'log';started=time.monotonic()
            receipt=MODULE.supervised([sys.executable,'-u','-c',code],path,wall_seconds=.4,grace_seconds=.1)
            leader,descendant=map(int,path.read_text().split())
            self.assertLess(time.monotonic()-started,2)
            self.assertFalse(receipt['passed']);self.gone(leader);self.gone(descendant)
            self.assertTrue(receipt['owned_processes'])

    def test_resource_probe_interrupts_a_blocked_controller(self):
        started=time.monotonic()
        def probe():
            if time.monotonic()-started>.15:raise RuntimeError('resource floor')
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'log'
            code='import os,signal,socket;signal.signal(signal.SIGTERM,signal.SIG_IGN);a,b=socket.socketpair();print(os.getpid(),flush=True);a.recv(1)'
            receipt=MODULE.supervised([sys.executable,'-u','-c',code],
                path,wall_seconds=2,grace_seconds=.1,probe=probe)
            self.assertFalse(receipt['passed']);self.assertIn('resource floor',receipt['stop_reason'])
            self.assertEqual(receipt['controller_returncode'],-9)
            self.gone(int(path.read_text().strip()))

    def test_log_cap_keeps_prefix_and_stops_owned_controller(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'log'
            receipt=MODULE.supervised([sys.executable,'-u','-c','import time;print("x"*10000,flush=True);time.sleep(5)'],
                path,wall_seconds=2,grace_seconds=.1,log_cap=64)
            self.assertEqual(path.read_bytes(),b'x'*64);self.assertFalse(receipt['passed'])
            self.assertIn('log',receipt['stop_reason'])

    def test_fast_exit_between_snapshot_and_poll_is_not_an_orphan(self):
        real_popen=MODULE.subprocess.Popen;real_descendants=MODULE.owned_descendants;captured={};injected=[]
        def launch(*args,**kwargs):
            process=real_popen(*args,**kwargs);captured['process']=process;return process
        def stale_snapshot():
            process=captured.get('process')
            if process is not None and not injected:
                nodes=real_descendants();own=next((row for row in nodes if row['pid']==process.pid),None)
                if own is not None:
                    # Keep the valid pre-exit ownership record, then force the
                    # exact race: exit/reap before the supervisor calls poll.
                    snapshot=[{**own,'state':'R'}];process.wait(timeout=2);injected.append(True);return snapshot
            return real_descendants()
        with tempfile.TemporaryDirectory() as folder,mock.patch.object(MODULE.subprocess,'Popen',launch),mock.patch.object(MODULE,'owned_descendants',stale_snapshot):
            receipt=MODULE.supervised([sys.executable,'-u','-c','print("fast-exit")'],Path(folder)/'log',wall_seconds=2,grace_seconds=.1)
        self.assertTrue(injected);self.assertTrue(receipt['passed'],receipt)

    def test_parent_and_controller_share_one_cpu_then_restore_parent(self):
        original=os.sched_getaffinity(0)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'log'
            receipt=MODULE.supervised([sys.executable,'-u','-c','import os,json;print(json.dumps(sorted(os.sched_getaffinity(0))))'],path,wall_seconds=2,grace_seconds=.1)
            import json
            self.assertTrue(receipt['passed']);self.assertEqual(json.loads(path.read_text()),[min(original)])
        self.assertEqual(os.sched_getaffinity(0),original)


if __name__=='__main__':unittest.main()
