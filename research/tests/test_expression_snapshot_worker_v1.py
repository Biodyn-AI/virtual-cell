"""Synthetic preservation/gating fixtures only; no real journal intake."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

SCRIPT=Path(__file__).resolve().parents[1]/'scripts/run_expression_snapshot_v1.py'
spec=importlib.util.spec_from_file_location('snapshot_worker',SCRIPT)
worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)


class WorkerTests(unittest.TestCase):
    def test_preserve_signed_nonfinite_array_without_conversion(self):
        with tempfile.TemporaryDirectory() as parent:
            prefix=Path(parent)/'fresh';worker.create_journal(prefix)
            original=np.array([[[-2.,np.nan,np.inf]]],dtype='<f8')
            worker.save_private_array(prefix,'rates_mol_s.npy',original)
            actual=np.load(prefix/'rates_mol_s.npy',allow_pickle=False)
            np.testing.assert_array_equal(actual,original)
            self.assertEqual(actual.dtype,original.dtype)
            self.assertEqual((prefix/'rates_mol_s.npy').stat().st_mode&0o777,0o600)
            self.assertEqual(prefix.stat().st_mode&0o777,0o700)

    def test_fresh_path_and_object_dtype_fail_closed(self):
        with tempfile.TemporaryDirectory() as parent:
            prefix=Path(parent)/'fresh';worker.create_journal(prefix)
            with self.assertRaises(FileExistsError):worker.create_journal(prefix)
            with self.assertRaises(ValueError):worker.save_private_array(prefix,'rates_mol_s.npy',np.array([object()],object))
            self.assertEqual(list(prefix.iterdir()),[])
            (Path(parent)/'dangling').symlink_to(Path(parent)/'missing')
            with self.assertRaises(FileExistsError):worker.create_journal(Path(parent)/'dangling')

    def test_guard_failure_after_write_preserves_actual_file(self):
        with tempfile.TemporaryDirectory() as parent:
            prefix=Path(parent)/'fresh';worker.create_journal(prefix);calls=[]
            def guard():
                calls.append(1)
                if len(calls)==2:raise ValueError('post-write fixture')
            with self.assertRaisesRegex(ValueError,'post-write'):
                worker.save_private_array(prefix,'rates_mol_s.npy',np.array([-1.]),guard)
            np.testing.assert_array_equal(np.load(prefix/'rates_mol_s.npy',allow_pickle=False),[-1.])

    def test_private_cap_and_symlink_are_measured(self):
        with tempfile.TemporaryDirectory() as parent:
            prefix=Path(parent)/'fresh';worker.create_journal(prefix)
            with self.assertRaises(ValueError):worker.save_private_array(prefix,'rates_mol_s.npy',np.zeros(worker.PRIVATE_CAP//8+1))
            (prefix/'metadata.json').symlink_to(Path(parent)/'missing')
            with self.assertRaises(ValueError):worker.private_inventory(prefix)

    def test_old_eight_hashes_are_exact_and_other_columns_do_not_enter(self):
        rates=np.arange(6*10*80,dtype='<f8').reshape(6,10,80)
        expected={name:hashlib.sha256(a[:,:8].copy(order='C').tobytes()).hexdigest()
            for name,a in zip(worker.CONDITIONS,rates)}
        worker.verify_projection_hashes(rates,expected)
        rates[:,:,79]=-99.;worker.verify_projection_hashes(rates,expected)
        rates[1,2,7]+=1
        with self.assertRaises(ValueError):worker.verify_projection_hashes(rates,expected)

    def test_draft_or_changed_contract_rejected_before_intake(self):
        contract={'schema':'expression_snapshot_v1','maximum_code_bytes':163840}
        plan=contract|{'status':'DRAFT','input_sha256':dict.fromkeys(worker.INPUTS,'a'*64),
            'phase_files':[worker.RUN_DIRECTORY+'/manifest.json',worker.RUN_DIRECTORY+'/summary.json'],
            'approval_sha256':dict.fromkeys(worker.APPROVALS,'b'*64)}
        with patch.object(worker,'profile_contract',return_value=contract):
            with self.assertRaises(ValueError):worker.require_plan(plan)
            plan['status']='FROZEN';worker.require_plan(plan)
            plan['maximum_code_bytes']=999
            with self.assertRaises(ValueError):worker.require_plan(plan)
        with tempfile.TemporaryDirectory() as parent:
            path=Path(parent)/'plan.json';path.write_text(json.dumps(plan|{'status':'DRAFT'}))
            with patch.object(worker,'profile_contract',return_value=contract),patch.object(worker,'intake',side_effect=AssertionError('must not enter')):
                with self.assertRaises(ValueError):worker.run(path,worker.digest(path))

    def test_bad_direct_source_pin_rejected_before_inherited_json_is_read(self):
        with tempfile.TemporaryDirectory() as parent:
            path=Path(parent)/'source.json';path.write_text('{}')
            plan={'input_sha256':{'source.json':'a'*64}}
            with patch.object(worker,'FIXED_PINS',{'source.json':'a'*64}),\
                    patch.object(worker,'_input',return_value=path),\
                    patch.object(worker,'inherited_pins',side_effect=AssertionError('untrusted JSON must not be read')):
                with self.assertRaises(ValueError):worker.authenticate(plan)

    def test_failure_summary_survives_repeated_live_guard_failure_but_keeps_caps(self):
        with tempfile.TemporaryDirectory() as parent:
            root=Path(parent);path=root/'summary.json'
            plan={'phase_files':['summary.json'],'project_output_caps':{'summary.json':256},'maximum_code_bytes':256}
            with patch.object(worker,'ROOT',root),patch.object(worker,'resources',side_effect=ValueError('memory floor')):
                with self.assertRaisesRegex(ValueError,'memory floor'):worker.write_project(path,{'passed':False},plan)
                self.assertFalse(path.exists())
                worker.write_project(path,{'passed':False},plan,failure_receipt=True)
                self.assertEqual(json.loads(path.read_text()),{'passed':False})
                with self.assertRaisesRegex(ValueError,'cap'):
                    worker.write_project(path,{'failure':'x'*300},plan,failure_receipt=True)


if __name__=='__main__':unittest.main()
