"""Pure launcher contracts; no child, source model or optimizer call."""
import importlib.util
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location('resource_outer',ROOT/'scripts/launch_three_gene_resources.py')
outer=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(outer)


class LaunchTests(unittest.TestCase):
    def test_all_outer_files_are_charged_to_the_complete_source_phase(self):
        for suffix in ['_launch.json','_exit.json','.log']:
            self.assertIn('runs/three_gene_resources_v1'+suffix,outer.CODE_FILES)

    def test_both_python_levels_disable_bytecode_and_arguments_stay_literal(self):
        command=outer.worker_command('/python','a path/protocol.json','a'*64)
        self.assertEqual(command[:5],['/python','-B',str(ROOT/'scripts/run_python.py'),'-B',str(ROOT/'scripts/run_three_gene_resources.py')])
        self.assertEqual(command[5:],['--run','a path/protocol.json','--sha256','a'*64])

    def test_distinct_exact_reviews_and_bounded_finite_receipt(self):
        approvals=dict.fromkeys(outer.APPROVALS,'a'*64);outer.validate_approvals(approvals)
        with self.assertRaises(ValueError):outer.validate_approvals({outer.APPROVALS[0]:'a'*64})
        with self.assertRaises(ValueError):outer.receipt_bytes({'invalid':float('nan')})
        with self.assertRaises(ValueError):outer.receipt_bytes({'too_big':'x'*4096})
        self.assertLess(len(outer.receipt_bytes({'passed':True})),4096)


if __name__=='__main__':unittest.main()
