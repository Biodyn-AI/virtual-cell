"""Worker plumbing on synthetic arrays only; no real source or engine import."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


PATH = Path(__file__).resolve().parents[1] / "scripts/run_analytic_source_binding_v1.py"
SPEC = importlib.util.spec_from_file_location("analytic_binding_worker_test", PATH)
worker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(worker)


class TinyNative:
    kept_indices = (0, 2)

    def reconstruct(self, time, retained):
        return np.array([retained[0], time + 1., retained[1]])


class IdentityCoordinates:
    def decode(self, values): return np.asarray(values)


def solution(success=True, y=None, times=None):
    return SimpleNamespace(success=success, message="synthetic return", t=np.array([0., 1.]) if times is None else times,
        y=np.array([[2., 3.], [0., 4.]]) if y is None else y)


def test_solver_return_and_reconstruction_saved_before_status_assessment():
    saved = {}
    def save(name, array): saved[name] = np.asarray(array).copy()
    with pytest.raises(RuntimeError):
        worker.preserve_return(solution(success=False), TinyNative(), IdentityCoordinates(), [0., 1.], save)
    assert list(saved) == ["solver_times", "solver_coordinates", "full_concentrations"]
    np.testing.assert_array_equal(saved["full_concentrations"], [[2., 1., 0.], [3., 2., 4.]])


@pytest.mark.parametrize("bad", [np.array([[1., np.nan], [0., 1.]]),
                                  np.ones((3, 2)), np.ones((2, 2), dtype=np.complex128)])
def test_unreconstructible_returns_still_preserve_original_arrays(bad):
    saved = {}
    with pytest.raises(ValueError):
        worker.preserve_return(solution(y=bad), TinyNative(), IdentityCoordinates(), [0., 1.],
                               lambda name, array: saved.setdefault(name, np.asarray(array).copy()))
    np.testing.assert_array_equal(saved["solver_coordinates"], bad)
    assert "solver_times" in saved


def test_partial_return_gets_full_partial_journal_before_grid_failure():
    saved = {}
    with pytest.raises(ValueError):
        worker.preserve_return(solution(y=np.array([[2.], [0.]]), times=np.array([0.])),
            TinyNative(), IdentityCoordinates(), [0., 1.], lambda n, a: saved.setdefault(n, a.copy()))
    assert saved["full_concentrations"].shape == (1, 3)


def test_successful_return_retains_actual_grid_and_coordinates():
    saved = {}
    full = worker.preserve_return(solution(), TinyNative(), IdentityCoordinates(), [0., 1.],
                                 lambda n, a: saved.setdefault(n, a.copy()))
    np.testing.assert_array_equal(full, saved["full_concentrations"])


def test_parent_assessment_trace_keeps_required_solver_statistics():
    returned = solution()
    returned.nfev, returned.njev, returned.nlu = 11, 2, 3
    observer = SimpleNamespace(species=("P", "counter"), events=("birth",), volume_litre=4.)
    trace = worker.make_trace(returned, np.ones((2, 2)), np.ones((2, 1)), observer)
    assert [trace[k] for k in ("nfev", "njev", "nlu")] == [11, 2, 3]
    np.testing.assert_array_equal(trace["cumulative_birth_mol"], returned.y[-1:].T)


def test_private_array_writer_is_lossless_fresh_and_bounded(tmp_path):
    prefix = tmp_path / "journal"
    prefix.mkdir(mode=0o700)
    original = np.array([[np.nan, np.inf, -1e-30]], dtype=np.float64)
    record = worker.save_array(prefix, "returned", original, maximum_bytes=65536)
    saved = np.load(prefix / "returned.npy", allow_pickle=False)
    np.testing.assert_array_equal(saved.view(np.uint64), original.view(np.uint64))
    assert record["shape"] == [1, 3]
    with pytest.raises(FileExistsError): worker.save_array(prefix, "returned", original, maximum_bytes=65536)
    with pytest.raises(ValueError): worker.save_array(prefix, "oversized", np.ones(8192), maximum_bytes=65536)
    assert not (prefix / "oversized.npy").exists()


def test_failed_payload_converts_nonfinite_diagnostics_without_losing_fields():
    value = worker.safe_json({"error": np.inf, "nested": [np.nan, np.float64(-1.)]})
    assert value == {"error": "inf", "nested": ["nan", -1.]}
    json.dumps(value, allow_nan=False)


def test_comparison_uses_native_and_all_counter_thresholds_separately():
    old = np.array([[1., 2., 0., 0.], [1., 2., 2., 3.]])
    new = old.copy()
    new[1, 3] += .01
    with pytest.raises(ValueError): worker.compare_full(new, old, native_count=2, counter_factor=1e-20)
    assert worker.compare_full(old, old, native_count=2, counter_factor=1e-20)["all_counters"] == 0


def test_comparison_reports_promoter_retained_and_each_counter_without_relaxation():
    old = np.array([[1., 2., 0., 0.], [1., 2., 2., 3.]])
    report = worker.compare_full(old, old, native_count=2, counter_factor=1e-20, promoter_indices=(0,))
    assert report["promoter_native"] == report["retained_native"] == 0.
    assert report["per_counter"] == [0., 0.]
    for bad in (0., np.nan, np.inf):
        with pytest.raises(ValueError): worker.compare_full(old, old, native_count=2, counter_factor=bad)


def test_direct_hash_failure_precedes_any_inherited_metadata_parse(tmp_path, monkeypatch):
    (tmp_path / "direct").write_text("changed")
    monkeypatch.setattr(worker, "ROOT", tmp_path)
    reached = []
    monkeypatch.setattr(worker, "inherited_pins", lambda: reached.append(True) or {})
    with pytest.raises(ValueError): worker.authenticate({"input_sha256": {"direct": "0" * 64}})
    assert reached == []


def test_unfrozen_plan_fails_before_runtime_loading_or_output_creation(tmp_path, monkeypatch):
    protocol = tmp_path / "draft.json"
    protocol.write_text(json.dumps({"schema": "test", "status": "DRAFT"}))
    monkeypatch.setattr(worker, "profile_contract", lambda: {"schema": "test"})
    reached = []
    monkeypatch.setattr(worker, "load_runtime", lambda: reached.append(True))
    with pytest.raises(ValueError): worker.run(protocol, worker.digest(protocol))
    assert reached == []


def test_point_gate_preserves_both_returned_derivatives_before_verdict():
    class Reduced:
        kept_indices = (0, 2)
        def reconstruct(self, t, retained): return np.array([retained[0], 1., retained[1]])
        def __call__(self, t, retained): return np.array([99., 4.])
    saved = {}
    with pytest.raises(ValueError):
        worker.point_gate(Reduced(), lambda t, full: np.array([2., 3., 4.]),
            [(0., np.array([2., 0.]))], lambda n, a: saved.setdefault(n, a.copy()))
    assert set(saved) == {"point_inputs", "point_full_derivatives", "point_reduced_derivatives"}
    np.testing.assert_array_equal(saved["point_reduced_derivatives"], [[99., 4.]])


@pytest.mark.parametrize("changed", [False, True])
def test_runtime_constant_binding_covers_nonpromoter_parameters(changed):
    parameter = SimpleNamespace(getId=lambda: "other_kinase", getConstant=lambda: True, getValue=lambda: .3)
    volume = SimpleNamespace(getId=lambda: "C", getConstant=lambda: True, getSize=lambda: 4.)
    model = SimpleNamespace(getListOfParameters=lambda: [parameter], getListOfCompartments=lambda: [volume])
    actual = {"other_kinase": np.nextafter(.3, np.inf) if changed else .3, "C": 4.}
    if changed:
        with pytest.raises(ValueError): worker.verify_runtime_constants(model, actual.__getitem__)
    else:
        result = worker.verify_runtime_constants(model, actual.__getitem__)
        assert result["parameter_count"] == 1
        assert result["compartment_count"] == 1
