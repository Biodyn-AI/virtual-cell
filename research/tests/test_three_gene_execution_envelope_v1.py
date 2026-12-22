"""Only metadata, guard and record fixtures; no cell model or process launch."""
import importlib.util
import json
from pathlib import Path
import pytest

ROOT=Path(__file__).parents[1]
spec=importlib.util.spec_from_file_location('execution_envelope',ROOT/'scripts/launch_three_gene_execution_envelope_v1.py')
controller=importlib.util.module_from_spec(spec);spec.loader.exec_module(controller)


def fixture():
    source=json.loads((ROOT/controller.SOURCE_PROTOCOL).read_text())
    envelope={'schema':'three_gene_execution_envelope_v1','status':'FROZEN',
        'source_protocol':controller.SOURCE_PROTOCOL,'source_sha256':controller.SOURCE_SHA,
        'source_approvals':controller.SOURCE_APPROVALS,'limits':controller.LIMITS.copy(),
        'input_sha256':{n:'a'*64 for n in controller.INPUTS}}
    return source,envelope


def test_narrower_runtime_caps_keep_the_frozen_source_contract():
    source,envelope=fixture();controller.require_envelope(envelope,source)
    assert envelope['limits']['RSS_bytes']<=source['limits']['RSS_bytes']
    assert envelope['limits']['prelaunch_MemAvailable_bytes']>=envelope['limits']['live_MemAvailable_bytes']+envelope['limits']['RSS_bytes']
    for key in ['CPU_seconds','child_wall_seconds','whole_wall_seconds']:
        assert envelope['limits'][key]==source['limits'][key]


@pytest.mark.parametrize('key',['RSS_bytes','prelaunch_MemAvailable_bytes','live_MemAvailable_bytes','CPU_seconds'])
def test_changed_caps_reject(key):
    source,envelope=fixture();envelope['limits'][key]+=1
    with pytest.raises(ValueError):controller.require_envelope(envelope,source)


def test_source_identity_and_approval_changes_reject():
    source,envelope=fixture();envelope['source_sha256']='f'*64
    with pytest.raises(ValueError):controller.require_envelope(envelope,source)
    source,envelope=fixture();envelope['source_approvals']={}
    with pytest.raises(ValueError):controller.require_envelope(envelope,source)


def test_memory_boundary_and_live_floor_are_distinct():
    controller.check_memory(8589934592,2147483648,prelaunch=True)
    with pytest.raises(RuntimeError):controller.check_memory(8589934591,0,prelaunch=True)
    controller.check_memory(6442450944,2147483648)
    with pytest.raises(RuntimeError):controller.check_memory(6442450943,0)
    with pytest.raises(RuntimeError):controller.check_memory(8589934592,2147483649)


def test_launch_record_binds_both_protocols_and_actual_controller():
    source,envelope=fixture();record=controller.launch_record('b'*64,{},['frozen_worker'],{},source)
    assert record['source_protocol_sha256']==controller.SOURCE_SHA
    assert record['envelope_sha256']=='b'*64
    assert record['launcher_sha256']==controller.digest(controller.__file__)
    assert record['source_launcher_sha256']==source['input_sha256']['scripts/launch_three_gene_expression_v5.py']
    assert record['source_approval_sha256']==controller.SOURCE_APPROVALS
    assert record['limits']==controller.LIMITS
    assert record['durable_phase_files']==controller.SOURCE_FILES
    assert len(controller.ENVELOPE_FILES)==9
    assert not any(n.startswith('runs/') for n in controller.ENVELOPE_FILES)


def test_fresh_paths_reject_existing_and_dangling_symlink(tmp_path):
    path=tmp_path/'output';controller.require_fresh([path])
    path.write_bytes(b'x')
    with pytest.raises(ValueError):controller.require_fresh([path])
    path.unlink();path.symlink_to(tmp_path/'absent')
    with pytest.raises(ValueError):controller.require_fresh([path])


def test_exact_distinct_passed_approvals_are_required():
    approvals={n:'a'*64 for n in controller.APPROVAL_PATHS}
    reports={n:{'passed':True} for n in approvals}
    controller.require_approvals(approvals,reports)
    with pytest.raises(ValueError):controller.require_approvals({'other':'a'*64},reports)
    with pytest.raises(ValueError):controller.require_approvals(dict(list(approvals.items())[:1]),reports)
    reports[controller.APPROVAL_PATHS[0]]={'passed':1}
    with pytest.raises(ValueError):controller.require_approvals(approvals,reports)
