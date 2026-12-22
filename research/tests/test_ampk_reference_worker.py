"""Pure worker guards; no original class, runtime dependency or solver is called."""
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_ampk_reference as worker


class WorkerScope(unittest.TestCase):
    def valid(self):
        return {'schema':worker.SCHEMA,'status':'FROZEN_ROOT_REVIEWED',
            'action':'literal_source_coordinate_diagnostic','bounds':worker.BOUNDS,
            'environment':worker.ENVIRONMENT,'conditions':worker.CONDITIONS,
            'solver':worker.SOLVER,'criteria':worker.CRITERIA,'automatic_retries':0,
            'private_prefix':str(worker.PRIVATE),'run_directory':'runs/ampk_reference_v1',
            'physical_units_assigned':False,'calibrated_or_publication_profile_equivalence':False}

    def test_exact_reviewed_scope(self):
        worker.require_reference(self.valid(),'a','a')
        changes={'schema':'old','status':'DRAFT','action':'fit',
            'physical_units_assigned':True,'automatic_retries':1,
            'calibrated_or_publication_profile_equivalence':True,'private_prefix':'/tmp/old'}
        for key,value in changes.items():
            with self.subTest(key=key):
                plan=dict(self.valid(),**{key:value})
                with self.assertRaises(ValueError):worker.require_reference(plan,'a','a')
        with self.assertRaises(ValueError):worker.require_reference(self.valid(),'a','b')

    def test_no_tolerance_or_resource_changes(self):
        for field in ['bounds','environment','conditions','solver','criteria']:
            with self.subTest(field=field):
                altered=copy.deepcopy(self.valid());altered[field]['unreviewed']=1
                with self.assertRaises(ValueError):worker.require_reference(altered,'a','a')

    def test_dependencies_include_executed_init_and_all_numeric_helpers(self):
        self.assertEqual(len(worker.INPUT_NAMES),len(set(worker.INPUT_NAMES)))
        for name in ['src/vhcell/__init__.py','src/vhcell/ampk_reference_validation.py',
            'src/vhcell/ampk_cpu_contract.py','scripts/stage_ampk_cpu_runtime.py',
            'models/ampk_cpu_runtime_stage_v1.json','runs/ampk_runtime_recovery_v1/summary.json']:
            self.assertIn(name,worker.INPUT_NAMES)


if __name__=='__main__':unittest.main()
