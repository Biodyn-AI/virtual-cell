"""Cumulative CPU must survive child exits as well as resource reservations."""
import importlib.util
from pathlib import Path
import pytest

SOURCE = Path(__file__).parents[1]/'scripts/launch_cytoplasmic_resources_v2.py'
spec = importlib.util.spec_from_file_location('cytoplasmic_v2_launcher', SOURCE)
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)

def stat_line(pid, own, waited, start, state='S'):
    fields = ['0']*40
    fields[0] = state
    for index, value in [(11, own), (13, waited), (19, start)]:
        fields[index] = str(value)
    return str(pid)+' (fixture worker) name) '+' '.join(fields)

def test_cpu_includes_waited_batches_without_double_counting_live_children(tmp_path, monkeypatch):
    class Watch:
        children = [{'pid': 20, 'starttime': 200}, {'pid': 30, 'starttime': 300}]
        def owned_descendants(self):
            return self.children
    watch = Watch()
    monkeypatch.setattr(launcher.os, 'getpid', lambda: 10)
    def put(pid, own, waited, start):
        directory = tmp_path/str(pid); directory.mkdir(exist_ok=True)
        (directory/'stat').write_text(stat_line(pid, own, waited, start))
    put(10, 10, 20, 100); put(20, 5, 30, 200); put(30, 7, 0, 300)
    assert launcher.owned_cpu_seconds(watch, tmp_path, ticks_per_second=1) == 72
    watch.children = [{'pid': 20, 'starttime': 200}]
    put(20, 5, 37, 200)
    assert launcher.owned_cpu_seconds(watch, tmp_path, ticks_per_second=1) == 72
    watch.children = []; put(10, 10, 62, 100)
    assert launcher.owned_cpu_seconds(watch, tmp_path, ticks_per_second=1) == 72

def test_reused_pid_does_not_charge_an_unrelated_process(tmp_path, monkeypatch):
    class Watch:
        def owned_descendants(self):
            return [{'pid': 20, 'starttime': 200}]
    monkeypatch.setattr(launcher.os, 'getpid', lambda: 10)
    for pid, own, start in [(10, 4, 100), (20, 999, 201)]:
        directory = tmp_path/str(pid); directory.mkdir()
        (directory/'stat').write_text(stat_line(pid, own, 0, start))
    assert launcher.owned_cpu_seconds(Watch(), tmp_path, ticks_per_second=1) == 4

@pytest.mark.parametrize('state', ['X', 'x'])
def test_dead_row_is_already_in_parent_waited_cpu(tmp_path, monkeypatch, state):
    class Watch:
        def owned_descendants(self):
            return [{'pid': 20, 'starttime': 200}, {'pid': 30, 'starttime': 300}]
    monkeypatch.setattr(launcher.os, 'getpid', lambda: 10)
    for pid, own, waited, start, status in [(10, 10, 20, 100, 'S'),
        (20, 5, 37, 200, 'S'), (30, 7, 0, 300, state)]:
        directory = tmp_path/str(pid); directory.mkdir()
        (directory/'stat').write_text(stat_line(pid, own, waited, start, status))
    assert launcher.owned_cpu_seconds(Watch(), tmp_path, ticks_per_second=1) == 72

POLICY = {'open_phases': {'cytoplasmic_resources_v2': {'maximum_complete_project_bytes': 1048576},
    'docs': {'remaining_bytes': 16384}, 'metadata': {'remaining_bytes': 16384}},
    'reserved_future_output_bytes': 0, 'maximum_project_path_visible_bytes': 1090519040,
    'minimum_filesystem_free_bytes': 1073741824}
def check(**changes):
    arguments = dict(code=100000, project=1074500000, free=1250000000,
        memory=8*1024**3, private=1000000, prelaunch=True)
    arguments.update(changes)
    return launcher.budget_forecast(POLICY, **arguments)

def test_complete_new_phase_and_private_allowance_are_reserved():
    assert check() == {'remaining_project_bytes': 981344, 'remaining_private_bytes': 66108864}

@pytest.mark.parametrize('changes', [dict(code=1048577), dict(private=67108865),
    dict(project=1090519039), dict(free=1073741824), dict(memory=6*1024**3), dict(code=-1)])
def test_resource_boundaries(changes):
    with pytest.raises(ValueError):
        check(**changes)
