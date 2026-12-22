"""Synthetic data-only staging controls; never download/install a package."""
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import time
import unittest
import zipfile

SPEC = importlib.util.spec_from_file_location('payload_stage', Path(__file__).resolve().parents[1] / 'scripts/stage_lm_payloads.py')
MODULE = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(MODULE)


class StagingControls(unittest.TestCase):
    def budget(self, cap=1000000): return MODULE.ReserveBudget(cap, {'native':cap, 'wheel':cap, 'metadata':cap}, live_check=lambda:None)

    def test_phase_and_group_caps_are_checked_before_reservation(self):
        budget = MODULE.ReserveBudget(100, {'native':60, 'wheel':100}, initial=10, live_check=lambda:None)
        budget.reserve(40, 'native')
        with self.assertRaises(RuntimeError): budget.reserve(30, 'native')
        self.assertEqual(budget.total, 50)
        budget.reserve(50, 'wheel')
        with self.assertRaises(RuntimeError): budget.reserve(1, 'wheel')
        self.assertEqual(budget.total, 100)

    def test_filesystem_and_memory_reserve_before_a_write(self):
        def insufficient(count):
            if count>5:raise RuntimeError('remaining free floor')
        budget=MODULE.ReserveBudget(100,{'native':100},reserve_check=insufficient)
        with self.assertRaises(RuntimeError):budget.reserve(6,'native')
        self.assertEqual(budget.total,0)

    def test_protocol_cannot_change_publisher_hash_or_expansion(self):
        native={'private_packages':{'pkg':{'Version':'1','Size':'3','SHA256':'a'*64,'Filename':'pool/pkg.deb'}}}
        python={'packages':[{'name':'py','version':'2','source':'planned_official_PyPI_wheel_not_acquired','url':'https://files.pythonhosted.org/x.whl','publisher_SHA256':'b'*64,'new_archive_bytes':4,'new_expanded_bytes':7,'ZIP_entry_count':2}]}
        rows=[{'id':'native_pkg','name':'pkg','version':'1','kind':'deb','url':'https://archive.ubuntu.com/ubuntu/pool/pkg.deb','bytes':3,'SHA256':'a'*64},
              {'id':'wheel_py','name':'py','version':'2','kind':'wheel','url':'https://files.pythonhosted.org/x.whl','bytes':4,'SHA256':'b'*64,'expanded_bytes':7,'expected_ZIP_entries':2}]
        MODULE.validate_artifacts(rows,native,python)
        for key,value in [('SHA256','0'*64),('expanded_bytes',8)]:
            changed=[dict(x) for x in rows];changed[1][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):MODULE.validate_artifacts(changed,native,python)

    def test_frozen_status_and_hash_required_before_any_action(self):
        for status in ['DRAFT_ROOT_REVIEW_REQUIRED', 'FROZEN_ROOT_REVIEWED']:
            with self.subTest(status=status), self.assertRaises(ValueError):
                MODULE.require_frozen({'status':status,'action':'acquire_unpack_inventory_only'}, 'wrong', 'expected')
        with self.assertRaises(ValueError): MODULE.require_frozen({'status':'DRAFT_ROOT_REVIEW_REQUIRED'}, 'x', 'x')

    def test_archive_paths_and_normalized_aliases(self):
        self.assertEqual(MODULE.safe_path('./usr/include/a.h'), 'usr/include/a.h')
        for path in ['../escape','/absolute','usr/../escape','usr\\bad','bad\0path']:
            with self.subTest(path=path), self.assertRaises(ValueError): MODULE.safe_path(path)

    def test_exact_download_and_mismatch_preserved_without_retry(self):
        class Response(io.BytesIO):
            status=200; url='https://files.pythonhosted.org/fixture.whl'; headers={'Content-Length':'3'}
            def __enter__(self):return self
            def __exit__(self,*args):self.close()
        artifact={'url':Response.url,'bytes':3,'SHA256':hashlib.sha256(b'abc').hexdigest(),'kind':'wheel'}
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder)/'payload'; calls=[]
            MODULE.download_payload(artifact,output,self.budget(),lambda request,timeout:(calls.append(1) or Response(b'abc')))
            self.assertEqual(output.read_bytes(),b'abc');self.assertEqual(len(calls),1)
        artifact['SHA256']='0'*64
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder)/'payload';calls=[]
            with self.assertRaises(ValueError): MODULE.download_payload(artifact,output,self.budget(),lambda request,timeout:(calls.append(1) or Response(b'abc')))
            self.assertEqual(output.read_bytes(),b'abc');self.assertEqual(len(calls),1)

    def test_native_links_are_only_inventory_and_regular_files_nonexecutable(self):
        stream=io.BytesIO()
        with tarfile.open(fileobj=stream,mode='w') as archive:
            item=tarfile.TarInfo('./usr/include/a.h');item.size=3;item.mode=0o755;archive.addfile(item,io.BytesIO(b'abc'))
            link=tarfile.TarInfo('./usr/lib/alias');link.type=tarfile.SYMTYPE;link.linkname='/outside/never-created';archive.addfile(link)
        stream.seek(0)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);records=MODULE.unpack_native_tar(stream,root,self.budget())
            self.assertEqual((root/'usr/include/a.h').read_bytes(),b'abc')
            self.assertEqual((root/'usr/include/a.h').stat().st_mode&0o777,0o600)
            self.assertFalse((root/'usr/lib/alias').exists())
            self.assertTrue(next(x for x in records if x['path']=='usr/lib/alias')['link_deferred'])

    def test_native_escape_special_and_overlap_fail(self):
        for name,kind in [('../escape',tarfile.REGTYPE),('usr/fifo',tarfile.FIFOTYPE)]:
            stream=io.BytesIO()
            with tarfile.open(fileobj=stream,mode='w') as archive:
                item=tarfile.TarInfo(name);item.type=kind;archive.addfile(item)
            stream.seek(0)
            with tempfile.TemporaryDirectory() as folder,self.subTest(name=name),self.assertRaises(ValueError):
                MODULE.unpack_native_tar(stream,Path(folder),self.budget())
        stream=io.BytesIO()
        with tarfile.open(fileobj=stream,mode='w') as archive:
            for name in ['a','./a']:
                item=tarfile.TarInfo(name);item.size=1;archive.addfile(item,io.BytesIO(b'x'))
        stream.seek(0)
        with tempfile.TemporaryDirectory() as folder,self.assertRaises((ValueError,FileExistsError)):
            MODULE.unpack_native_tar(stream,Path(folder),self.budget())

    def test_existing_parent_symlink_cannot_redirect_a_write(self):
        with tempfile.TemporaryDirectory() as folder,tempfile.TemporaryDirectory() as outside:
            root=Path(folder);(root/'usr').symlink_to(outside,target_is_directory=True)
            with self.assertRaises(ValueError): MODULE.write_regular(root,'usr/escape',io.BytesIO(b'x'),1,self.budget(),'native')
            self.assertEqual(list(Path(outside).iterdir()),[])

    def test_wheel_expansion_crc_path_notice_and_pth_preservation(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);archive=root/'payload.whl'
            with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as target:
                target.writestr('pkg/a.py',b'not executed');target.writestr('pkg-1.dist-info/LICENCE',b'notice')
                target.writestr('distutils-precedence.pth',b'not executed either')
            expected=sum(x.file_size for x in zipfile.ZipFile(archive).infolist())
            rows=MODULE.unpack_wheel(archive,root/'unpacked',expected,self.budget())
            self.assertTrue(next(x for x in rows if x['path'].endswith('LICENCE'))['notice'])
            self.assertTrue((root/'unpacked/distutils-precedence.pth').exists())
            with self.assertRaises(ValueError): MODULE.unpack_wheel(archive,root/'bad',expected-1,self.budget())

    def test_wheel_unsafe_path_and_symlink_are_rejected(self):
        for path,symlink in [('../escape',False),('pkg/alias',True)]:
            with tempfile.TemporaryDirectory() as folder:
                root=Path(folder);archive=root/'x.whl'
                with zipfile.ZipFile(archive,'w') as target:
                    item=zipfile.ZipInfo(path)
                    if symlink:item.create_system=3;item.external_attr=(0o120777<<16)
                    target.writestr(item,b'x')
                with self.subTest(path=path),self.assertRaises(ValueError): MODULE.unpack_wheel(archive,root/'unpacked',1,self.budget())

    def test_native_trailing_padding_is_fully_drained(self):
        stream=io.BytesIO()
        with tarfile.open(fileobj=stream,mode='w') as archive:
            item=tarfile.TarInfo('a');item.size=1;archive.addfile(item,io.BytesIO(b'x'))
        body=stream.getvalue()+b'\0'*(1024*1024)
        source=io.BytesIO(body)
        with tempfile.TemporaryDirectory() as folder: MODULE.unpack_native_tar(source,Path(folder),self.budget())
        self.assertEqual(source.tell(),len(body))

    @unittest.skipUnless(sys.platform.startswith('linux'),'Linux resource/owned-child guard')
    def test_trusted_child_timeout_kills_and_reaps_own_process(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);started=time.monotonic()
            with self.assertRaises(TimeoutError):
                with MODULE.bounded_stream([sys.executable,'-u','-c','import os,time;print(os.getpid());time.sleep(5)'],root/'stderr',self.budget(),wall_seconds=.2) as stream:
                    pid=int(stream.readline())
                    stream.read(1)
            self.assertLess(time.monotonic()-started,2)
            import os
            with self.assertRaises(ProcessLookupError):os.kill(pid,0)

    @unittest.skipUnless(sys.platform.startswith('linux'),'Linux owned-process-group deadline')
    def test_dead_leader_descendant_holding_stdout_is_still_killed(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);started=time.monotonic()
            code='import os,subprocess,sys;child=subprocess.Popen([sys.executable,"-c","import time;time.sleep(5)"]);print(os.getpid(),child.pid,flush=True)'
            with self.assertRaises(TimeoutError):
                with MODULE.bounded_stream([sys.executable,'-u','-c',code],root/'stderr',self.budget(),wall_seconds=.2) as stream:
                    leader,descendant=map(int,stream.readline().split())
                    stream.read(1)
            self.assertLess(time.monotonic()-started,2)
            import os
            with self.assertRaises(ProcessLookupError):os.kill(leader,0)
            state=Path('/proc')/str(descendant)/'stat'
            # SIGKILL delivery and /proc disappearance can lag context return.
            # Retain the original total two-second deadline, including cleanup.
            while True:
                try: descendant_state=state.read_text().rsplit(')',1)[1].split()[0]
                except (FileNotFoundError,ProcessLookupError): break
                if descendant_state in ['Z','X']: break
                self.assertLess(time.monotonic(),started+2,'Own descendant remained active past total deadline')
                time.sleep(.001)
            self.assertLess(time.monotonic()-started,2)


if __name__=='__main__':unittest.main()
