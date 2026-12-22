"""Preserve both license spellings and publisher-declared notice files."""
import importlib.util
from pathlib import Path
import unittest

SPEC = importlib.util.spec_from_file_location('notice_metadata', Path(__file__).resolve().parents[1] / 'scripts/audit_lm_notice_metadata.py')
MODULE = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(MODULE)


class NoticePaths(unittest.TestCase):
    def test_british_spelling_and_declared_author_notice(self):
        paths = ['pkg/a.py', 'pkg-1.dist-info/LICENCE.rst', 'pkg-1.dist-info/AUTHORS.txt', 'pkg-1.dist-info/licenses/']
        self.assertEqual(MODULE.notice_paths(paths, ['LICENCE.rst', 'AUTHORS.txt']),
                         ['pkg-1.dist-info/LICENCE.rst', 'pkg-1.dist-info/AUTHORS.txt'])

    def test_existing_american_notices_and_no_directory(self):
        paths = ['pkg/fonts/LICENSE_STIX', 'pkg-1.dist-info/licenses/', 'pkg-1.dist-info/licenses/LICENSE', 'pkg/copying.txt']
        self.assertEqual(MODULE.notice_paths(paths, []), [paths[0], paths[2], paths[3]])


if __name__ == '__main__': unittest.main()
