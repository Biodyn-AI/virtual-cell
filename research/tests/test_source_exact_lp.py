"""Pure bounded-runner/full-source checks; no CLI is invoked by these tests."""

from fractions import Fraction as F
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix

from vhcell.exact_support import from_csr,restrict_operator,sparse_lp
from vhcell.source_exact_lp import (
    check_phase_budget,verify_projected_feasibility,verify_axis_point,
    wrapped_smoke_fixture,require_reviewed_plan,
    _bounded_process,
)


class SourceExactLPTests(unittest.TestCase):
    def test_full_source_check_rejects_row_omitted_by_reduced_problem(self):
        full=from_csr(csr_matrix([[1.,-1.],[0.,1.]]),[(0,2),(0,2)],['a','b'],['x','y'])
        projection={'allowed':(0,1)}
        with self.assertRaises(ValueError):
            verify_projected_feasibility(full,projection,{'status':'optimal','objective':F(0),'primal':(F(1),F(1))})

    def test_literal_lifting_source_bounds_and_zero_objective(self):
        full=from_csr(csr_matrix([[1.,-1.,0.]]),[(0,2),(0,2),(0,1)],['a'],['x','y','off'])
        projection=restrict_operator(full,(0,1))
        lifted,proof=verify_projected_feasibility(full,projection,
            {'status':'optimal','objective':F(0),'primal':(F(1,3),F(1,3))})
        self.assertEqual(lifted,(F(1,3),F(1,3),F(0)))
        self.assertTrue(proof['full_source_exact_feasibility'])
        for status,obj,point in [('infeasible',F(0),(F(1),F(1))),
               ('optimal',F(1,10**27),(F(1),F(1))),('optimal',F(0),(F(3),F(3)))]:
            with self.subTest(status=status,obj=obj,point=point),self.assertRaises(ValueError):
                verify_projected_feasibility(full,projection,{'status':status,'objective':obj,'primal':point})

    def test_axis_ownership_rejects_balanced_tiny_cross_owner_offset(self):
        matrix=np.zeros((4,8))
        for i in range(4):matrix[i,2*i]=1;matrix[i,2*i+1]=-1
        full=from_csr(csr_matrix(matrix),[(0,10)]*8,list('abcd'),list('ABCDEFGH'))
        pairs=((0,1),(2,3),(4,5),(6,7));ceilings=(F(1),)*4
        point=(F(4),F(4),F(0),F(0),F(0),F(0),F(0),F(0))
        verify_axis_point(full,point,pairs,ceilings,0)
        changed=list(point);changed[2]=changed[3]=F(1,10**27)
        with self.assertRaises(ValueError):verify_axis_point(full,changed,pairs,ceilings,0)

    def test_phase_budget_accounts_for_used_output_only_once(self):
        cap=1024**3;artifact=4*1024**2;metadata=1024**2
        check_phase_budget(cap-artifact-metadata-1000,0,500,cap*2,artifact,metadata)
        # The same physical project after1MiB of this phase is written has
        # only3MiB remaining, rather than reserving the source budget twice.
        check_phase_budget(cap-artifact-metadata-1000+1024**2,1024**2,500,
                           cap*2,artifact,metadata)
        for used,additional,project,free in [(artifact,1,1,cap*2),(0,1,cap,cap*2),(0,1,1,cap)]:
            with self.subTest(used=used,project=project,free=free),self.assertRaises(RuntimeError):
                check_phase_budget(project,used,additional,free,artifact,metadata)

    def test_wrapped_smoke_is_small_exact_and_needs_no_optimizer(self):
        operator,expected=wrapped_smoke_fixture()
        projection=restrict_operator(operator,tuple(range(12)))
        lifted,_=verify_projected_feasibility(operator,projection,
            {'status':'optimal','objective':F(0),'primal':expected})
        self.assertEqual(lifted,expected)
        text=sparse_lp(operator,line_width=60)
        self.assertLess(len(text.encode()),16384)
        self.assertEqual(len(operator.row_ids),13)
        self.assertIn('\n  +',text)
        self.assertIn(str(F(*(.1).as_integer_ratio())),text)
        # The source's exact fixed-demand bound lines reach146 characters.
        # Exercise at least that length before trying any source LP parser.
        self.assertGreaterEqual(max(map(len,text.splitlines())),146)

    def test_draft_or_wrong_hash_cannot_authorize_a_cli_call(self):
        for status,actual,requested in [('DRAFT_ROOT_REVIEW_REQUIRED','a','a'),
                ('FROZEN_ROOT_REVIEWED','a','b')]:
            with self.subTest(status=status),self.assertRaises(ValueError):
                require_reviewed_plan({'status':status},actual,requested)
        require_reviewed_plan({'status':'FROZEN_ROOT_REVIEWED'},'a','a')


class BoundedPythonChildTests(unittest.TestCase):
    @contextmanager
    def child(self,script,*,wall=3,file_bytes=4096,log_bytes=16384,pipe_bytes=None):
        """Capture only our own real Python child; never run esolver here."""
        captured=[];real_popen=subprocess.Popen
        def start(*args,**kwargs):
            if pipe_bytes is not None:kwargs['pipesize']=pipe_bytes
            process=real_popen(*args,**kwargs);captured.append(process)
            if pipe_bytes is not None:
                import fcntl
                process.test_pipe_bytes=fcntl.fcntl(process.stdout.fileno(),fcntl.F_GETPIPE_SZ)
            return process
        with tempfile.TemporaryDirectory() as name:
            directory=Path(name)
            with patch('vhcell.source_exact_lp.subprocess.Popen',side_effect=start):
                try:
                    yield lambda:_bounded_process([sys.executable,'-c',script],directory,
                        dict(os.environ),2,wall,file_bytes,log_bytes),directory,captured
                finally:
                    for process in captured:
                        if process.returncode is None:
                            process.kill();process.wait()
                            self.fail('Bounded wrapper left its child unreaped')

    def assert_reaped(self,process):
        self.assertIsNotNone(process.returncode)
        with self.assertRaises(ChildProcessError):os.waitpid(process.pid,os.WNOHANG)

    @unittest.skipUnless(sys.platform.startswith('linux'),'explicit pipe capacity control is Linux-specific')
    def test_both_pipes_are_drained_without_deadlock(self):
        script="import os;os.write(1,b'A'*12000);os.write(2,b'B'*12000)"
        with self.child(script,pipe_bytes=4096) as (run,directory,children):
            result=run()
            self.assertEqual(children[0].test_pipe_bytes,4096)
            self.assertEqual(result['returncode'],0)
            self.assertEqual((directory/'stdout.log').read_bytes(),b'A'*12000)
            self.assertEqual((directory/'stderr.log').read_bytes(),b'B'*12000)
            self.assert_reaped(children[0])

    def test_log_cap_preserves_exact_prefix_and_reaps_own_child(self):
        script="import os,time;os.write(1,b'PREFIX'+b'Z'*12000);time.sleep(10)"
        with self.child(script,log_bytes=64) as (run,directory,children):
            with self.assertRaisesRegex(RuntimeError,'stdout log cap'):run()
            self.assertEqual((directory/'stdout.log').read_bytes(),(b'PREFIX'+b'Z'*12000)[:64])
            self.assertLess(children[0].returncode,0)
            self.assert_reaped(children[0])

    def test_wall_timeout_kills_and_waits_only_its_own_child(self):
        script="import os,time;os.write(1,b'ready\\n');time.sleep(10)"
        with self.child(script,wall=.5) as (run,directory,children):
            started=time.monotonic()
            with self.assertRaisesRegex(TimeoutError,'wall-time'):run()
            self.assertLess(time.monotonic()-started,3)
            self.assertEqual((directory/'stdout.log').read_bytes(),b'ready\n')
            self.assertLess(children[0].returncode,0)
            self.assert_reaped(children[0])

    def test_child_regular_file_limit_fails_without_affecting_parent_logs(self):
        script="import os;f=os.open('large.bin',os.O_CREAT|os.O_WRONLY,0o600);os.write(f,b'A'*4096);os.write(f,b'B'*4096)"
        with self.child(script,file_bytes=1024) as (run,directory,children):
            result=run()
            self.assertNotEqual(result['returncode'],0)
            self.assertLessEqual((directory/'large.bin').stat().st_size,1024)
            self.assert_reaped(children[0])


if __name__=='__main__':unittest.main()
