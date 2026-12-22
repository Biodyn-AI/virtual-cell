"""Complete evidence/private reserves for the larger common operator."""
import importlib.util
from pathlib import Path
import pytest

PATH = Path(__file__).parents[1]/'scripts/launch_cytoplasmic_resources_v1.py'
spec = importlib.util.spec_from_file_location('cytoplasmic_launcher', PATH)
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)
POLICY = {'open_phases': {
    'cytoplasmic_resources_v1': {'maximum_complete_project_bytes': 524288, 'remaining_bytes': 524288},
    'docs': {'remaining_bytes': 16384}, 'metadata': {'remaining_bytes': 16384}},
    'reserved_future_output_bytes': 0, 'maximum_project_path_visible_bytes': 1090519040,
    'minimum_filesystem_free_bytes': 1073741824}

def check(**changes):
    arguments = dict(code=65536, project=1074000000, free=1260000000,
                     memory=8*1024**3, private=1000000, prelaunch=True)
    arguments.update(changes)
    return launcher.budget_forecast(POLICY, **arguments)

def test_reserves_complete_phase_and_all_unwritten_endpoint_bytes():
    assert check() == {'remaining_project_bytes': 491520, 'remaining_private_bytes': 32554432}

@pytest.mark.parametrize('changes', [dict(code=524289), dict(private=33554433),
    dict(project=1090519039), dict(free=1073741824), dict(memory=6*1024**3), dict(code=-1)])
def test_rejects_each_resource_boundary(changes):
    with pytest.raises(ValueError):
        check(**changes)

def test_credits_private_data_once_and_preserves_live_memory_floor():
    assert check(code=524288, private=33554432, memory=6*1024**3, prelaunch=False) == {
        'remaining_project_bytes': 32768, 'remaining_private_bytes': 0}
    with pytest.raises(ValueError):
        check(code=524288, private=33554432, memory=6*1024**3)
