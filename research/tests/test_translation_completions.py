"""Observation-only completion counts with exact event/horizon controls."""

import hashlib
import ctypes
from pathlib import Path

import numpy as np
import pytest

from vhcell.translation import simulate_trajectory
from vhcell.translation_completions import (
    compile_observer, expected_completion_mean, first_completion_time,
    instrument_texts, prepare_observer_sources, simulate_completions,
)


@pytest.fixture(scope="session")
def observer(tmp_path_factory):
    native = Path("artifacts/translation/native")
    if not (native / "ssa_translation_c_w_lowmem.cpp").is_file():
        pytest.skip("Pinned sources are retained only in the remote workspace")
    folder = tmp_path_factory.mktemp("translation-completion-observer")
    manifest = prepare_observer_sources(native, folder / "instrumented")
    build = compile_observer(folder / "instrumented", native.parent, folder / "build")
    return {"library": build["library"], "manifest": manifest,
            "native_library": native.parent / "build/librsnap.so"}


def test_instrumentation_rejects_unpinned_source_before_any_change():
    with pytest.raises(ValueError, match="pinned"):
        instrument_texts(b"arbitrary source", b"arbitrary header")


def test_instrumentation_is_reversible_and_preserves_original_files(observer):
    native = Path("artifacts/translation/native")
    originals = {name: (native / name).read_bytes() for name in observer["manifest"]["original_assets"]}
    transformed, manifest = instrument_texts(originals["ssa_translation_c_w_lowmem.cpp"],
                                             originals["ssa_translation_c_w_lowmem.h"])
    for name, content in transformed.items():
        restored = content
        for insertion in reversed([change for change in manifest["insertions"] if change["file"] == name]):
            assert restored.count(insertion["new"].encode()) == 1
            restored = restored.replace(insertion["new"].encode(), insertion["old"].encode(), 1)
        assert restored == originals[name]
        assert hashlib.sha256((native / name).read_bytes()).hexdigest() == manifest["original_assets"][name]["sha256"]


def test_zero_initiation_is_exactly_absorbing_without_loading_foreign_code():
    observed = simulate_completions("/does/not/exist.so", [5], [0, 1, 2], [1], initiation=0)
    assert observed["probe_counts"].dtype == np.int32
    assert observed["completed_chain_counts"].dtype == np.int64
    np.testing.assert_array_equal(observed["probe_counts"], 0)
    np.testing.assert_array_equal(observed["completed_chain_counts"], 0)


def test_checked_counter_increment_rejects_int64_overflow(observer):
    library = ctypes.CDLL(observer["library"])
    checked = library.vhcell_test_checked_increment
    checked.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_int64)]
    checked.restype = ctypes.c_int
    maximum = np.iinfo(np.int64).max
    output = ctypes.c_int64(0)
    assert checked(maximum - 1, ctypes.byref(output)) == 0
    assert output.value == maximum
    assert checked(maximum, ctypes.byref(output)) == 2
    assert output.value == maximum


def test_one_codon_mean_has_initial_zero_and_correct_long_time_flux():
    times = np.array([0, 1e-8, 1, 100000.0])
    mean = expected_completion_mean(times, initiation=0.5, termination=1)
    assert mean[0] == 0
    assert mean[1] > 0
    assert mean[-1] / times[-1] == pytest.approx(1 / 3, rel=1e-5)
    np.testing.assert_array_equal(expected_completion_mean(times, initiation=0, termination=1), 0)


def test_count_is_right_continuous_at_termination_and_excludes_overshoot(observer):
    options = {"initiation": 0.5, "termination": 1.0, "seed": 17}
    event = first_completion_time(observer["library"], **options)
    before = np.nextafter(event, -np.inf)
    after = np.nextafter(event, np.inf)
    observed = simulate_completions(observer["library"], [5], [0, before, event, after], [1], **options)
    np.testing.assert_array_equal(observed["completed_chain_counts"], [0, 0, 1, 1])
    # Exactly-at-horizon completion is recorded even though the legacy probe
    # recorder may leave its final equal-time sample untouched.
    exact = simulate_completions(observer["library"], [5], [0, before, event], [1], **options)
    np.testing.assert_array_equal(exact["completed_chain_counts"], [0, 0, 1])
    truncated = simulate_completions(observer["library"], [5], [0, before], [1], **options)
    np.testing.assert_array_equal(truncated["completed_chain_counts"], [0, 0])
    for times, variant in [([0, before, event, after], observed), ([0, before, event], exact), ([0, before], truncated)]:
        native = simulate_trajectory(observer["native_library"], [5], times, [1], **options)
        np.testing.assert_array_equal(variant["probe_counts"], native)


def test_recording_time_origin_is_the_empty_transcript_start(observer):
    times = np.linspace(0, 100, 101)
    first = simulate_completions(observer["library"], [5], times, [1], initiation=0.5, termination=1, seed=37)
    shifted = simulate_completions(observer["library"], [5], times + 123, [1], initiation=0.5, termination=1, seed=37)
    np.testing.assert_array_equal(first["completed_chain_counts"], shifted["completed_chain_counts"])
    assert first["completed_chain_counts"][0] == shifted["completed_chain_counts"][0] == 0
    assert np.all(np.diff(first["completed_chain_counts"]) >= 0)


def test_crowded_supported_path_preserves_every_native_probe_value(observer):
    rates, times, probe = np.full(40, 5.0), np.arange(101.0), np.ones(40)
    options = {"initiation": 2.0, "termination": 10.0, "footprint": 1, "seed": 17}
    native = simulate_trajectory(observer["native_library"], rates, times, probe, **options)
    observed = simulate_completions(observer["library"], rates, times, probe, **options)
    np.testing.assert_array_equal(observed["probe_counts"], native)
    assert observed["completed_chain_counts"][-1] > 0
    assert np.all(np.diff(observed["completed_chain_counts"]) >= 0)
