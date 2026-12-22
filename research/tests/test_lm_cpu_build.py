"""Pure guard tests: no CMake, package imports, or native builds."""
import importlib.util
import ast
import hashlib
from pathlib import Path
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/build_lm_cpu.py'
SPEC = importlib.util.spec_from_file_location('lm_build', SCRIPT)


class BuildGuards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = importlib.util.module_from_spec(SPEC)
        SPEC.loader.exec_module(cls.module)

    def test_cache_requires_actual_values_and_no_install_to_shared_prefix(self):
        required = {'OPT_CUDA': 'OFF', 'OPT_PYTHON': 'ON',
                    'CMAKE_INSTALL_PREFIX': '/private/python',
                    'HDF5_LIBRARIES': '/payload/libcpp.so;/payload/libc.so'}
        cache = '\n'.join(f'{k}:STRING={v}' for k, v in required.items())
        self.assertEqual(self.module.check_cache(cache, required), required)
        for key in required:
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.module.check_cache(cache.replace(required[key], '/usr/wrong'), required)

    def test_cache_duplicate_and_missing_are_rejected(self):
        for text in ['OPT_PYTHON:BOOL=ON\nOPT_PYTHON:BOOL=OFF', '# OPT_PYTHON:BOOL=ON']:
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.module.check_cache(text, {'OPT_PYTHON': 'ON'})

    def test_alias_is_inside_fresh_prefix_and_target_is_allowlisted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); runtime = root / 'runtime'; runtime.mkdir()
            payload = root / 'payload'; payload.mkdir(); library = payload / 'lib.so.1.2'
            library.write_bytes(b'not executable'); library.chmod(0o600)
            alias = runtime / 'lib' / 'lib.so.1'
            self.module.readonly_alias(alias, library, runtime, [payload])
            self.assertTrue(alias.is_symlink())
            self.assertEqual(alias.resolve(), library.resolve())
            for invalid in [root / 'outside', runtime / '..' / 'outside']:
                with self.subTest(alias=invalid), self.assertRaises(ValueError):
                    self.module.readonly_alias(invalid, library, runtime, [payload])
            with self.assertRaises(ValueError):
                self.module.readonly_alias(runtime / 'bad', root / 'other', runtime, [payload])
            with self.assertRaises(FileExistsError):
                self.module.readonly_alias(alias, library, runtime, [payload])

    def test_alias_cannot_follow_an_existing_parent_link(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); runtime = root / 'runtime'; runtime.mkdir()
            payload = root / 'payload'; payload.mkdir(); target = payload / 'file'; target.touch()
            (runtime / 'redirect').symlink_to(payload, target_is_directory=True)
            with self.assertRaises(ValueError):
                self.module.readonly_alias(runtime / 'redirect' / 'bad', target, runtime, [payload])
            self.assertFalse((payload / 'bad').exists())

    def test_private_size_counts_links_not_external_target_contents(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); private = root / 'private'; private.mkdir()
            external = root / 'external'; external.mkdir(); (external / 'big').write_bytes(b'x' * 10000)
            (private / 'own').write_bytes(b'123'); (private / 'borrowed').symlink_to(external, target_is_directory=True)
            self.assertEqual(self.module.private_bytes(private), 3 + len(str(external).encode()))

    def test_proxy_and_python3_initializer_must_match(self):
        proxy = 'from . import _pythonlm\nimport _pythonlm\n'
        symbols = '000000001234 T PyInit__pythonlm\n'
        self.module.check_binding(proxy, symbols)
        for proxy, symbols in [('import _lm\n', symbols),
                               (proxy, '000000 T init_pythonlm\n'),
                               (proxy, symbols + '000000 T PyInit__lm\n')]:
            with self.subTest(proxy=proxy, symbols=symbols), self.assertRaises(ValueError):
                self.module.check_binding(proxy, symbols)

    def test_target_help_requires_exact_dynamic_target(self):
        self.module.check_target_help('... _pythonlm\n... _pythonlmstatic\n... all\n')
        for text in ['... _pythonlmstatic\n', '... pythonlm\n']:
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.module.check_target_help(text)

    def test_build_commands_never_install_or_default_all(self):
        commands = self.module.build_commands('/usr/bin/cmake', Path('/private/build'))
        self.assertEqual(commands, [
            ['/usr/bin/cmake', '--build', '/private/build', '--target', 'help'],
            ['/usr/bin/cmake', '--build', '/private/build', '--target', '_pythonlm', '--parallel', '1', '--verbose']])

    def test_hdf5_configuration_uses_real_release_locations_and_dependencies(self):
        aliases = {name: '/payload/' + name + '.actual' for name in [
            'libhdf5_serial.so.103', 'libhdf5_serial_cpp.so.103',
            'libhdf5_serial_hl.so.100', 'libhdf5_serial_hl_cpp.so.100']}
        text = self.module.hdf5_config('/payload/include', aliases)
        self.assertEqual(text.count('add_library('), 4)
        self.assertEqual(text.count('IMPORTED_LOCATION_RELEASE'), 4)
        self.assertIn('hdf5::hdf5_cpp;hdf5::hdf5_hl', text)
        for name, location in aliases.items():
            self.assertIn(location, text)
        with self.assertRaises(ValueError):
            self.module.hdf5_config('/payload/include', {})
        with self.assertRaises(ValueError):
            self.module.hdf5_config('/path;injection', aliases)

    def test_frozen_execution_gate(self):
        for plan, actual, expected in [({'status':'DRAFT_ROOT_PEER_REVIEW_REQUIRED'}, 'a', 'a'),
                                       ({'status':'FROZEN_ROOT_REVIEWED'}, 'a', 'b')]:
            with self.subTest(plan=plan), self.assertRaises(ValueError):
                self.module.require_frozen(plan, actual, expected)
        self.module.require_frozen({'status':'FROZEN_ROOT_REVIEWED',
            'action':'configure_build_dynamic_and_direct_binding_import_only'}, 'a', 'a')

    def test_environment_preserves_original_home_and_isolates_task_caches(self):
        environment = self.module.build_environment(Path('/private/run'), ['/wheels'],
            Path('/payload/native'), Path('/base'), '/original/home')
        self.assertEqual(environment['HOME'], '/original/home')
        self.assertEqual(environment['TMPDIR'], '/private/run/tmp')
        for key in ['XDG_CACHE_HOME','XDG_CONFIG_HOME','MPLCONFIGDIR']:
            with self.subTest(key=key): self.assertTrue(environment[key].startswith('/private/run/'))
        self.assertEqual(environment['PYTHONNOUSERSITE'], '1')
        self.assertEqual(environment['PYTHONDONTWRITEBYTECODE'], '1')
        self.assertNotIn('CODEX_HOME', environment)

    def test_real_cython_cli_is_derived_from_console_metadata(self):
        metadata = '[console_scripts]\ncython = Cython.Compiler.Main:setuptools_main\ncythonize = Cython.Build.Cythonize:main\n'
        script = self.module.cython_console_script(metadata, '/private/python/bin/python')
        self.assertTrue(script.startswith('#!/private/python/bin/python\n'))
        tree = ast.parse(script)
        imports = [node for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
        self.assertEqual([(node.module, [x.name for x in node.names]) for node in imports],
                         [('Cython.Compiler.Main', ['setuptools_main'])])
        calls = [node.func.id for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)]
        self.assertEqual(calls, ['setuptools_main'])
        for text in [metadata.replace('setuptools_main', 'other'), metadata.replace('cython =', 'wrong ='),
                     metadata + 'cython = Cython.Compiler.Main:setuptools_main\n']:
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.module.cython_console_script(text, '/private/python/bin/python')
        with self.assertRaises(ValueError):
            self.module.cython_console_script(metadata, '/private/python\nmalicious')

    def test_cython_cli_authentication_and_exclusive_write(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); metadata = root/'entry_points.txt'
            metadata.write_text('[console_scripts]\ncython = Cython.Compiler.Main:setuptools_main\n')
            expected = hashlib.sha256(metadata.read_bytes()).hexdigest(); executable = root/'cython'
            with self.assertRaises(ValueError):
                self.module.write_cython_cli(metadata, '0'*64, '/private/python/bin/python', executable)
            self.assertFalse(executable.exists())
            record = self.module.write_cython_cli(metadata, expected, '/private/python/bin/python', executable)
            self.assertEqual(record['SHA256'], hashlib.sha256(executable.read_bytes()).hexdigest())
            self.assertEqual(executable.stat().st_mode & 0o777, 0o700)
            with self.assertRaises(FileExistsError):
                self.module.write_cython_cli(metadata, expected, '/private/python/bin/python', executable)


if __name__ == '__main__':
    unittest.main()
