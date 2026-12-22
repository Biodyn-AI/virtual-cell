"""Pure watchdog-path tests; no solver/source/runtime code is called."""
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from launch_ampk_cpu_contract import checked_prefix, private_usage, phase_files_bytes, DURABLE_PHASE_BYTES


class PrivatePaths(unittest.TestCase):
    def test_complete_phase_budget_matches_root_approved_256_kib(self):
        from run_ampk_cpu_contract import DURABLE_PHASE_BYTES as controller_budget
        self.assertEqual(DURABLE_PHASE_BYTES,256*1024)
        self.assertEqual(controller_budget,DURABLE_PHASE_BYTES)

    def test_phase_counts_nested_summary_and_excludes_unrelated_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);nested=root/'runs/ampk_cpu_contract_v1';nested.mkdir(parents=True)
            (nested/'summary.json').write_bytes(b'proof')
            (root/'other').write_bytes(b'unrelated')
            cache=root/'tests/__pycache__';cache.mkdir(parents=True);(cache/'derived.pyc').write_bytes(b'cache')
            self.assertEqual(phase_files_bytes(root,['runs/ampk_cpu_contract_v1/summary.json',
                'tests/__pycache__/derived.pyc','future.json']),5)
            with self.assertRaises(ValueError):phase_files_bytes(root,['../outside'])

    def test_only_owned_direct_private_prefix_is_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            good=root/'vhcell-ampk-contract-toy';good.mkdir(mode=0o700)
            self.assertEqual(checked_prefix(str(good),root),good)
            bad=root/'foreign';bad.mkdir(mode=0o700)
            with self.assertRaises(ValueError):checked_prefix(str(bad),root)
            nested=good/'vhcell-ampk-contract-nested';nested.mkdir(mode=0o700)
            with self.assertRaises(ValueError):checked_prefix(str(nested),root)
            good.chmod(0o755)
            with self.assertRaises(ValueError):checked_prefix(str(good),root)

    def test_usage_counts_blocks_and_rejects_links_or_overflow(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);file=root/'small';file.write_bytes(b'x')
            proof=private_usage([root],1024**2)
            self.assertEqual(proof['logical_bytes'],1)
            self.assertGreaterEqual(proof['allocated_bytes'],1)
            with self.assertRaises(RuntimeError):private_usage([root],0)
            (root/'link').symlink_to(file)
            with self.assertRaises(ValueError):private_usage([root],1024**2)


if __name__=='__main__':unittest.main()
