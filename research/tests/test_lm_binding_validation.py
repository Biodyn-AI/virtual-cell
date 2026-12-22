"""Saved-proxy/plan controls; never import LM or acquired dependencies."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1]/'scripts/validate_lm_cpu_binding.py'
SPEC = importlib.util.spec_from_file_location('binding_validation', SCRIPT)
PROXY = '''from sys import version_info as _swig_python_version_info
if __package__ or "." in __name__:
    from . import _pythonlm
else:
    import _pythonlm
try:
    import builtins as __builtin__
except ImportError:
    import __builtin__
import weakref
'''
SYMBOLS = '00000000000b98c0 T PyInit__pythonlm\n000123 T _ZN29SwigDirector_GillespieDSolver10initializeE\n'


class BindingValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(cls.module)

    def test_exact_swig_compatibility_fallback_is_accepted(self):
        audit = self.module.verify_binding(PROXY, SYMBOLS)
        self.assertEqual(audit['binding_module'], '_pythonlm')
        self.assertEqual(audit['compatibility_fallbacks'], 1)
        self.assertEqual(audit['initializer'], 'PyInit__pythonlm')

    def test_only_the_exact_compatibility_pattern_is_allowed(self):
        variations = [PROXY.replace('except ImportError:', 'except Exception:'),
            PROXY.replace('except ImportError:', 'except ImportError as error:'),
            PROXY.replace('import builtins as __builtin__', 'import builtins'),
            PROXY.replace('import __builtin__', 'import __builtin__ as other'),
            PROXY + '\nimport __builtin__\n', PROXY + '\nimport builtins as __builtin__\n',
            PROXY + '\ntry:\n    import builtins as __builtin__\nexcept ImportError:\n    import __builtin__\n',
            PROXY.replace('import weakref', 'else:\n    pass\nimport weakref'),
            PROXY.replace('import weakref', 'finally:\n    pass\nimport weakref')]
        for proxy in variations:
            with self.subTest(proxy=proxy), self.assertRaises(ValueError):
                self.module.verify_binding(proxy, SYMBOLS)

    def test_unexpected_private_imports_and_wrong_initializers_fail(self):
        for text in ['import _other', 'from . import _other', 'from package import _other',
                     'from _other import public', 'import _pythonlm as replacement']:
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.module.verify_binding(PROXY+'\n'+text+'\n', SYMBOLS)
        for proxy,symbols in [(PROXY.replace('_pythonlm','_lm'),SYMBOLS),
                (PROXY,SYMBOLS.replace('PyInit__pythonlm','init_pythonlm')),
                (PROXY,SYMBOLS.replace(' T PyInit',' U PyInit')),
                (PROXY,SYMBOLS+'000001 T PyInit__lm\n')]:
            with self.subTest(proxy=proxy,symbols=symbols), self.assertRaises(ValueError):
                self.module.verify_binding(proxy,symbols)

    def test_tree_fingerprint_preserves_link_text_and_does_not_follow_targets(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); old=root/'old';old.mkdir();target=root/'borrowed';target.write_bytes(b'one')
            (old/'file').write_bytes(b'fixed');(old/'alias').symlink_to(target)
            first=self.module.tree_fingerprint(old)
            target.write_bytes(b'two');self.assertEqual(first,self.module.tree_fingerprint(old))
            (old/'file').write_bytes(b'changed');self.assertNotEqual(first,self.module.tree_fingerprint(old))

    def test_saved_environment_requires_explicit_clean_env_and_unique_keys(self):
        argv=['/usr/bin/env','-i','HOME=/original','PATH=/private/bin:/usr/bin:/bin','/usr/bin/nm','-D']
        self.assertEqual(self.module.saved_environment(argv),{'HOME':'/original','PATH':'/private/bin:/usr/bin:/bin'})
        for bad in [argv[1:], argv[:3]+['HOME=/other']+argv[3:], ['/usr/bin/env','PATH=/bin','/bin/echo']]:
            with self.subTest(argv=bad), self.assertRaises(ValueError):self.module.saved_environment(bad)

    def test_draft_and_bad_digest_are_rejected_before_runtime_actions(self):
        for status,actual,expected in [('DRAFT_ROOT_PEER_REVIEW_REQUIRED','x','x'),('FROZEN_ROOT_REVIEWED','x','y')]:
            with self.subTest(status=status),self.assertRaises(ValueError):
                self.module.require_frozen({'status':status,'action':'validate_existing_binding_and_one_direct_import'},actual,expected)

    def test_proc_map_parser_preserves_file_identity_and_rejects_deleted_or_conflicting_rows(self):
        path=SCRIPT.parent/'probe_lm_direct_import.py'
        spec=importlib.util.spec_from_file_location('probe_parser',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        maps='1000-2000 r--p 0000 00:af 123 /private/lib.so\n2000-3000 r-xp 1000 00:af 123 /private/lib.so\n3000-4000 rw-p 0000 00:00 0 [heap]\n'
        rows=module.mapped_files(maps)
        self.assertEqual(len(rows),1);self.assertEqual(rows[0]['path'],'/private/lib.so');self.assertEqual(rows[0]['inode'],123)
        for text in [maps.replace('/private/lib.so','/private/lib.so (deleted)'),maps.replace('00:af 123 /private/lib.so\n2000','00:af 124 /private/lib.so\n2000')]:
            with self.subTest(text=text),self.assertRaises(ValueError):module.mapped_files(text)


if __name__=='__main__': unittest.main()
