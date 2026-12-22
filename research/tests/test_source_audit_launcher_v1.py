"""Resource accounting for the two bounded source-audit jobs."""
import importlib.util
from pathlib import Path
import pytest

SOURCE = Path(__file__).parents[1]/'scripts/launch_source_audit_v1.py'
spec = importlib.util.spec_from_file_location('source_audit_launcher', SOURCE)
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)
POLICY = {
    'open_phases': {'one': {'maximum_complete_project_bytes': 10000, 'remaining_bytes': 10000},
                    'two': {'remaining_bytes': 20000}},
    'reserved_future_output_bytes': 0, 'maximum_project_path_visible_bytes': 2**30+2**24,
    'minimum_filesystem_free_bytes': 2**30,
    'new_private_caches': {'/one': 1000000, '/two': 3000000},
}

def check(**changes):
    arguments = dict(code=2000, project=2**30, free=2**30+10000000,
                     memory=8*2**30, private=500000, private_cap=1000000, prelaunch=True)
    arguments.update(changes)
    return launcher.budget_forecast(POLICY, 'one', **arguments)

def test_credits_only_this_phase_and_reserves_other_private_cache():
    result = check()
    assert result == {'remaining_project_bytes': 28000, 'remaining_private_bytes': 3500000}

@pytest.mark.parametrize('changes', [dict(code=10001), dict(private=1000001),
    dict(project=2**30+2**24), dict(free=2**30), dict(memory=6*2**30), dict(code=-1)])
def test_rejects_each_resource_boundary(changes):
    with pytest.raises(ValueError):
        check(**changes)

def test_live_memory_floor_is_separate():
    assert check(memory=6*2**30, prelaunch=False)
    with pytest.raises(ValueError):
        check(memory=6*2**30, prelaunch=True)

def test_supervisor_setup_failure_is_available_for_exit_receipt():
    class BrokenSupervisor:
        @staticmethod
        def supervised(*args, **kwargs):
            raise OSError('fixture process setup failed')
        @staticmethod
        def owned_descendants():
            return []
    result = launcher.supervise(BrokenSupervisor, ['fixture'], Path('unused'), 90, lambda: None)
    assert result['passed'] is False
    assert result['supervisor_error'] == 'OSError: fixture process setup failed'
    assert result['owned_descendants_remaining_at_exit'] == []
