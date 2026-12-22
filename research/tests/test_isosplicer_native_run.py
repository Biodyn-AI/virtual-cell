"""Pure registration/runtime-closure guards; never call source or an engine."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

SPEC = importlib.util.spec_from_file_location('gene_construction', Path(__file__).parents[1] / 'scripts/reproduce_isosplicer_native_construction.py')


@pytest.fixture
def runner():
    module = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(module)
    return module


def frozen(runner):
    return {'schema': 'vhcell.isosplicer_native_construction.v1', 'status': 'FROZEN_ROOT_REVIEWED',
            'action': 'source_AST_genuine_CME_construction_and_save_only',
            'native_construction_and_save_authorized': True, 'SSA_authorized': False,
            'PYTHONHASHSEED': '0', 'limits': runner.LIMITS,
            'selected_source_functions': sorted(runner.FUNCTIONS),
            'source_sha256': runner.SOURCE_SHA, 'dry_sha256': runner.DRY_SHA,
            'expected_dimensions': {'species': 75, 'reactions': 82}}


def test_only_a_separate_frozen_construction_only_protocol_can_enter(runner):
    plan = frozen(runner); runner.validate_plan(plan)
    for field, value in [('schema', 'old'), ('status', 'DRAFT_ROOT_PEER_REVIEW_REQUIRED'),
                         ('SSA_authorized', True), ('native_construction_and_save_authorized', False),
                         ('PYTHONHASHSEED', 'random'), ('source_sha256', 'wrong'),
                         ('selected_source_functions', ['mapIsoforms'])]:
        changed = dict(plan); changed[field] = value
        with pytest.raises(ValueError): runner.validate_plan(changed)


def test_runtime_tree_receipt_covers_bytes_names_and_membership(runner, tmp_path):
    package = tmp_path/'package'; package.mkdir(); (package/'a.py').write_text('value=1\n')
    original = runner.tree_receipt(package)
    assert original['files'] == 1 and original['bytes'] == 8
    (package/'a.py').write_text('value=2\n')
    assert runner.tree_receipt(package)['SHA256'] != original['SHA256']
    (package/'b.py').write_bytes(b'')
    assert runner.tree_receipt(package)['files'] == 2
    (package/'b.py').unlink(); (package/'a.py').rename(package/'renamed.py')
    assert runner.tree_receipt(package)['SHA256'] != original['SHA256']


def test_runtime_tree_does_not_follow_an_unregistered_link(runner, tmp_path):
    package = tmp_path/'package'; package.mkdir(); (package/'escape').symlink_to(tmp_path/'elsewhere')
    with pytest.raises(ValueError): runner.tree_receipt(package)


def test_accepted_compatibility_requires_true_result_exit_and_new_schema(runner):
    result = {'passed': True, 'source_or_native_library_patches': False,
              'human_gene_or_cell_model_executed': False, 'protocol_SHA256': 'registered'}
    exit_ = {'passed': True, 'controller_returncode': 0, 'result_SHA256': 'result'}
    protocol = {'schema': 'vhcell.pylm_mixed_hdf5_preparation.v2', 'status': 'FROZEN_ROOT_REVIEWED'}
    runner.check_compatibility(result, exit_, protocol, 'result', 'registered')
    for index, field, value in [(0, 'passed', False), (1, 'controller_returncode', 1),
                               (2, 'schema', 'vhcell.pylm_mixed_hdf5_preparation.v1')]:
        objects = [dict(result), dict(exit_), dict(protocol)]; objects[index][field] = value
        with pytest.raises(ValueError): runner.check_compatibility(*objects, 'result', 'registered')


def test_same_version_from_an_unregistered_package_path_is_rejected(runner):
    plan = {'borrowed_runtime_trees': {'/borrowed/numpy': {}, '/borrowed/pandas': {}},
            'XLSX_archives': ['/staged/wheel_openpyxl.wheel', '/staged/wheel_et-xmlfile.wheel']}
    compat = {'reader_import_path': '/validated_reader'}
    modules = {key: SimpleNamespace(__file__=value) for key, value in {
        'numpy': '/borrowed/numpy/__init__.py', 'pandas': '/borrowed/pandas/__init__.py',
        'h5py': '/validated_reader/h5py/__init__.py',
        'openpyxl': '/staged/wheel_openpyxl.wheel/openpyxl/__init__.py',
        'et_xmlfile': '/staged/wheel_et-xmlfile.wheel/et_xmlfile/__init__.py'}.items()}
    runner.check_module_origins(modules, plan, compat)
    for key in modules:
        changed = dict(modules); changed[key] = SimpleNamespace(__file__='/unregistered/'+key+'/__init__.py')
        with pytest.raises(ValueError): runner.check_module_origins(changed, plan, compat)
