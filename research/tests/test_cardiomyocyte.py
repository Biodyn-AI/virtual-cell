"""Test the structural normalization and numerical boundary, not cardiac biology."""

import numpy as np
import pytest

from vhcell.cardiomyocyte import (
    NativeModel, native_apd, normalize_connections, pacing_segments, readout_features, state_convergence,
)

CELLML = '''<model xmlns="http://www.cellml.org/cellml/1.0#" name="fixture">
<component name="A"><variable name="x" units="dimensionless" initial_value="1"/>
<variable name="y" units="dimensionless"/>
<math xmlns="http://www.w3.org/1998/Math/MathML"><apply><eq/><ci>y</ci><ci>x</ci></apply></math></component>
<component name="B"><variable name="x" units="dimensionless"/>
<variable name="y" units="dimensionless"/></component>
<connection><map_components component_1="A" component_2="B"/>
<map_variables variable_1="x" variable_2="x"/></connection>
<connection><map_components component_1="A" component_2="B"/>
<map_variables variable_1="y" variable_2="y"/></connection></model>'''


def test_disjoint_connection_merge_preserves_every_component_and_mapping():
    normalized, audit = normalize_connections(CELLML)
    assert audit["merged_connection_elements"] == 1
    assert audit["component_content_unchanged"]
    assert audit["mapping_content_unchanged"]
    assert normalized.count("<connection>") == 1
    assert normalized.count("map_variables") == 2
    assert '<math xmlns="http://www.w3.org/1998/Math/MathML"><apply><eq/><ci>y</ci><ci>x</ci></apply></math>' in normalized


def test_conflicting_or_repeated_connection_maps_are_rejected():
    for invalid in [CELLML.replace('variable_1="y"', 'variable_1="x"'),
                    CELLML.replace('variable_2="y"', 'variable_2="x"'),
                    CELLML.replace('variable_1="y" variable_2="y"',
                                   'variable_1="x" variable_2="x"')]:
        with pytest.raises(ValueError, match="disjoint"):
            normalize_connections(invalid)


def test_protocol_segments_include_every_native_pulse_edge():
    assert pacing_segments(0, 1000, 1, 2) == [(0, 1), (1, 1000), (1000, 1001), (1001, 2000)]
    with pytest.raises(ValueError):
        pacing_segments(0, 1000, 1000, 2)


def test_apd_matches_native_first_above_sample_and_final_crossing_interpolation():
    # Native DataReporter uses the last voltage as baseline and starts at the
    # first sample above threshold (no upstroke interpolation).
    assert native_apd([0, 1, 2, 3, 4, 5], [-80, -80, 20, 0, -40, -80], 0.9) == pytest.approx(2.75)
    assert native_apd([0, 1, 2], [-80, -80, -80], 0.9) is None


def test_readouts_keep_ms_mv_millimolar_and_kpa_distinct():
    features = readout_features([0, 1, 2, 3, 4], [-80, 20, 0, -40, -80],
                               [0.0001, 0.0002, 0.0004, 0.0002, 0.0001], [0, 1, 3, 1, 0])
    assert features["peak_voltage_mV"] == 20
    assert features["peak_cai_nM"] == pytest.approx(400)
    assert features["peak_active_tension_kPa"] == 3
    assert features["apd90_ms_native_reporter"] == pytest.approx(2.75)


@pytest.mark.parametrize("times,voltage", [([0, 0], [0, 1]), ([0, 1], [0, np.nan])])
def test_feature_extraction_rejects_invalid_samples(times, voltage):
    with pytest.raises(ValueError):
        readout_features(times, voltage, [0, 1], [0, 1])


def test_invalid_native_state_buffers_are_rejected_before_library_access():
    model = NativeModel.__new__(NativeModel)
    model.initial_states = np.zeros(93)
    for time, states in [(0, np.zeros(92)), (0, np.full(93, np.nan)), (np.nan, np.zeros(93))]:
        with pytest.raises(ValueError):
            model.evaluate(time, states)


def test_native_coordinate_lookup_requires_exact_unique_unit_annotations():
    model = NativeModel.__new__(NativeModel)
    entry = {"component": "membrane", "name": "v", "units": "millivolt"}
    model.metadata = {"states": [entry]}
    assert model.index("states", "membrane", "v", "millivolt") == 0
    with pytest.raises(ValueError):
        model.index("states", "membrane", "v", "volt")
    model.metadata["states"].append(entry.copy())
    with pytest.raises(ValueError):
        model.index("states", "membrane", "v", "millivolt")


def test_full_state_convergence_checks_each_sample_with_native_unit_tolerances():
    metadata = [{"component": "fixture", "name": "a", "units": "dimensionless"},
                {"component": "fixture", "name": "v", "units": "millivolt"}]
    audit = state_convergence([[0, -80], [1, 20]], [[0.5e-6, -80.00001], [1.00001, 20]], metadata)
    assert audit["passed"]
    assert audit["state_count"] == 2
    assert audit["states"][0]["absolute_tolerance_native_units"] == 1e-6
    failed = state_convergence([[0, -80], [1, 20]], [[-0.01, -80], [1, 20]], metadata)
    assert not failed["passed"]
    assert failed["states"][0]["max_abs_difference_native_units"] == 0.01
    assert failed["states"][0]["worst_sample_index"] == 0


def test_full_state_convergence_rejects_unrecognized_units_and_incomplete_arrays():
    with pytest.raises(ValueError):
        state_convergence([[0], [1]], [[0], [1]], [{"units": "unknown"}])
    with pytest.raises(ValueError):
        state_convergence([[0], [1]], [[0]], [{"units": "dimensionless"}])
