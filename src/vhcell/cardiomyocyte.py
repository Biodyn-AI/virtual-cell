"""Numerical adapter to libCellML-generated, unmodified T-World equations.

The only source normalization merges disjoint duplicate connection elements.
This module does not define cardiac reactions, fit parameters, or share pools
with any other cell context.
"""

from __future__ import annotations

import ctypes
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
from scipy.integrate import solve_ivp

CELLML_NS = "http://www.cellml.org/cellml/1.0#"


def normalize_connections(source: str) -> tuple[str, dict]:
    """Merge only disjoint maps between the same ordered component pair.

    libCellML flags the supplied PKA/contraction split connection as invalid.
    Every variable mapping and all nonconnection XML remain semantically and
    structurally unchanged; conflicts are errors rather than inferred wiring.
    """
    root = ET.fromstring(source)
    tag = lambda name: f"{{{CELLML_NS}}}{name}"
    unchanged = [ET.tostring(item) for item in root if item.tag != tag("connection")]
    # Keep all original namespace declarations and MathML bytes. Re-serializing
    # this CellML 1.0 document makes libCellML's legacy parser mishandle prefixed
    # MathML, even when the re-serialized XML is namespace-valid.
    spans = list(re.finditer(r"<connection\b[^>]*>[\s\S]*?</connection\s*>", source))
    original_connections = list(root.findall(tag("connection")))
    if len(spans) != len(original_connections):
        raise ValueError("Only explicit unprefixed CellML 1.0 connections are supported.")
    connections, mappings, replacements, removed = {}, [], {}, 0
    for position, connection in enumerate(original_connections):
        component_map = connection.find(tag("map_components"))
        if component_map is None:
            raise ValueError("Connection lacks map_components.")
        pair = (component_map.attrib["component_1"], component_map.attrib["component_2"])
        if any(child.tag not in {tag("map_components"), tag("map_variables")} for child in connection):
            raise ValueError("Unexpected connection content cannot be normalized.")
        variable_maps = connection.findall(tag("map_variables"))
        first, seen_left, seen_right = connections.get(pair, (position, set(), set()))
        for mapping in variable_maps:
            left, right = mapping.attrib["variable_1"], mapping.attrib["variable_2"]
            if left in seen_left or right in seen_right:
                raise ValueError("Connection mappings must be disjoint; found repeated/conflicting variable.")
            seen_left.add(left)
            seen_right.add(right)
            mappings.append((pair, tuple(sorted(mapping.attrib.items()))))
        if pair in connections:
            raw_maps = re.findall(r"<map_variables\b[^>]*/>", spans[position].group())
            if len(raw_maps) != len(variable_maps):
                raise ValueError("Unexpected map serialization cannot be normalized.")
            first_text = replacements.get(first, spans[first].group())
            replacements[first] = first_text.replace("</connection>", "\n" + "\n".join(raw_maps) + "\n</connection>")
            replacements[position] = ""
            removed += 1
        connections[pair] = first, seen_left, seen_right
    normalized = source
    for position in sorted(replacements, reverse=True):
        span = spans[position]
        normalized = normalized[:span.start()] + replacements[position] + normalized[span.end():]
    after_root = ET.fromstring(normalized)
    preserved = [ET.tostring(item) for item in after_root if item.tag != tag("connection")]
    after_maps = []
    for connection in after_root.findall(tag("connection")):
        component_map = connection.find(tag("map_components"))
        pair = (component_map.attrib["component_1"], component_map.attrib["component_2"])
        after_maps.extend((pair, tuple(sorted(item.attrib.items())))
                          for item in connection.findall(tag("map_variables")))
    if unchanged != preserved or sorted(mappings) != sorted(after_maps):
        raise ValueError("Normalization changed nonconnection XML or variable mappings.")
    return normalized, {
        "merged_connection_elements": removed,
        "component_content_unchanged": unchanged == preserved,
        "mapping_content_unchanged": sorted(mappings) == sorted(after_maps),
        "variable_mappings": len(mappings),
    }


def pacing_segments(start, period, duration, beats) -> list[tuple[float, float]]:
    """Expose native stimulus discontinuities to an adaptive ODE integrator."""
    if (not np.all(np.isfinite([start, period, duration])) or start != 0 or
            period <= 0 or not 0 < duration < period or
            not isinstance(beats, int) or not 1 <= beats <= 5):
        raise ValueError("This bounded adapter supports 1–5 source beats starting at zero.")
    return [(left, right) for beat in range(beats)
            for left, right in [(beat * period, beat * period + duration),
                                (beat * period + duration, (beat + 1) * period)]]


def _validated_samples(times, *signals):
    times = np.asarray(times, dtype=float)
    arrays = [np.asarray(signal, dtype=float) for signal in signals]
    if (times.ndim != 1 or len(times) < 2 or not np.all(np.isfinite(times)) or
            np.any(np.diff(times) <= 0) or any(signal.shape != times.shape or
            not np.all(np.isfinite(signal)) for signal in arrays)):
        raise ValueError("Readouts need matching finite vectors and strictly increasing times.")
    return times, arrays


def native_apd(times, voltage, repolarization=0.9):
    """Translate only upstream DataReporter.getAPD's small diagnostic formula.

    Baseline is the last sample; begin at the first sample above threshold;
    interpolate only the end of its first connected above-threshold interval.
    No completed interval returns None instead of a misleading duration.
    """
    times, (voltage,) = _validated_samples(times, voltage)
    if not 0 < repolarization < 1:
        raise ValueError("Repolarization level must be between zero and one.")
    threshold = voltage[-1] + (1 - repolarization) * (np.max(voltage) - voltage[-1])
    above = np.flatnonzero(voltage > threshold)
    if not len(above):
        return None
    first = int(above[0])
    below = np.flatnonzero(voltage[first:] <= threshold)
    if not len(below):
        return None
    after = first + int(below[0])
    before = after - 1
    end = times[before] + (threshold - voltage[before]) / (voltage[after] - voltage[before]) * (times[after] - times[before])
    return float(end - times[first])


def readout_features(times, voltage, cai, tension) -> dict:
    """Report native mV/ms/kPa and the explicit mM→nM calcium conversion."""
    times, (voltage, cai, tension) = _validated_samples(times, voltage, cai, tension)
    return {
        "start_voltage_mV": float(voltage[0]), "end_voltage_mV": float(voltage[-1]),
        "peak_voltage_mV": float(np.max(voltage)),
        "apd90_ms_native_reporter": native_apd(times, voltage, 0.9),
        "start_cai_nM": float(cai[0] * 1e6), "end_cai_nM": float(cai[-1] * 1e6),
        "peak_cai_nM": float(np.max(cai) * 1e6),
        "peak_active_tension_kPa": float(np.max(tension)),
        "end_active_tension_kPa": float(tension[-1]),
    }


def state_convergence(primary, tighter, metadata) -> dict:
    """Audit every sampled native state with fixed native-unit tolerances.

    The comparison is pointwise abs(a-b) <= atol[unit] + rtol*max(abs(a),
    abs(b)); negative values are compared directly and never clipped. These
    are numerical reproduction tolerances, not physiological acceptance bands.
    """
    relative_tolerance = 1e-4
    absolute_tolerances = {"dimensionless": 1e-6, "millimolar": 1e-7,
                           "millivolt": 1e-3, "millimolar_per_millisecond": 1e-8}
    primary, tighter = np.asarray(primary, dtype=float), np.asarray(tighter, dtype=float)
    if (primary.ndim != 2 or len(primary) < 2 or primary.shape != tighter.shape or
            primary.shape[1] != len(metadata) or not np.all(np.isfinite(primary)) or
            not np.all(np.isfinite(tighter))):
        raise ValueError("Full-state convergence requires matching complete finite sampled arrays.")
    audit = []
    for i, coordinate in enumerate(metadata):
        if coordinate["units"] not in absolute_tolerances:
            raise ValueError(f"No declared native-unit convergence tolerance for {coordinate['units']}.")
        absolute = absolute_tolerances[coordinate["units"]]
        error = np.abs(primary[:, i] - tighter[:, i])
        scale = absolute + relative_tolerance * np.maximum(np.abs(primary[:, i]), np.abs(tighter[:, i]))
        ratios = error / scale
        worst = int(np.argmax(ratios))
        audit.append({**coordinate, "index": i, "absolute_tolerance_native_units": absolute,
                      "max_abs_difference_native_units": float(np.max(error)),
                      "max_error_to_tolerance_ratio": float(ratios[worst]), "worst_sample_index": worst,
                      "primary_min_native_units": float(np.min(primary[:, i])),
                      "primary_max_native_units": float(np.max(primary[:, i])),
                      "passed": bool(np.all(ratios <= 1))})
    return {"state_count": len(metadata), "samples_per_state": len(primary),
            "relative_tolerance": relative_tolerance, "absolute_tolerances_by_native_unit": absolute_tolerances,
            "criterion": "abs(primary-tighter) <= atol[unit] + rtol*max(abs(primary),abs(tighter)); no clipping",
            "states": audit, "passed": all(item["passed"] for item in audit)}


class NativeModel:
    """Own fixed-width NumPy buffers matching the official generated C ABI."""

    def __init__(self, library: Path, metadata: Path):
        self.metadata = json.loads(Path(metadata).read_text())
        self.library = ctypes.CDLL(str(Path(library).resolve()))
        pointer = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
        self.arrays = {}
        for key, symbol in [("states", "STATE_COUNT"), ("constants", "CONSTANT_COUNT"),
                            ("computed_constants", "COMPUTED_CONSTANT_COUNT"),
                            ("algebraic_variables", "ALGEBRAIC_VARIABLE_COUNT")]:
            count = ctypes.c_size_t.in_dll(self.library, symbol).value
            if not 0 < count <= 1000 or count != len(self.metadata[key]):
                raise ValueError(f"Generated array metadata mismatch for {key}.")
            self.arrays[key] = np.full(count, np.nan, dtype=np.float64)
        self.rates = np.full_like(self.arrays["states"], np.nan)
        self.library.initialiseArrays.argtypes = [pointer] * 5
        self.library.initialiseArrays.restype = None
        for name in ["computeComputedConstants", "computeRates", "computeVariables"]:
            function = getattr(self.library, name)
            function.argtypes, function.restype = [ctypes.c_double] + [pointer] * 5, None
        self.library.initialiseArrays(*self._arguments())
        self.library.computeComputedConstants(0.0, *self._arguments())
        if not all(np.all(np.isfinite(self.arrays[key])) for key in ["states", "constants", "computed_constants"]):
            raise ValueError("Native initialization produced nonfinite states or constants.")
        self.initial_states = self.arrays["states"].copy()
        # Named coordinates and unit assertions prevent generated-order guesses.
        self.v_index = self.index("states", "membrane", "v", "millivolt")
        self.ca_index = self.index("states", "intracellular_ions", "cai", "millimolar")
        self.ta_index = self.index("algebraic_variables", "contraction", "Ta", "kilopascal")
        self.stim_index = self.index("algebraic_variables", "membrane", "Istim", "microA_per_microF")

    def _arguments(self):
        return (self.arrays["states"], self.rates, self.arrays["constants"],
                self.arrays["computed_constants"], self.arrays["algebraic_variables"])

    def index(self, group, component, name, units):
        matching = [(i, entry) for i, entry in enumerate(self.metadata[group])
                    if entry["component"] == component and entry["name"] == name]
        if len(matching) != 1 or matching[0][1]["units"] != units:
            raise ValueError(f"Missing, ambiguous or incorrectly annotated coordinate {component}.{name}.")
        return matching[0][0]

    def constant(self, name, units):
        return float(self.arrays["constants"][self.index("constants", "membrane", name, units)])

    def evaluate(self, time, states):
        states = np.asarray(states, dtype=float)
        if (not np.isfinite(time) or states.shape != self.initial_states.shape or
                not np.all(np.isfinite(states))):
            raise ValueError("Native state vector has incorrect size or nonfinite entries.")
        self.arrays["states"][:] = states
        self.library.computeRates(time, *self._arguments())
        self.library.computeVariables(time, *self._arguments())
        observation = np.array([states[self.v_index], states[self.ca_index],
                                self.arrays["algebraic_variables"][self.ta_index],
                                self.arrays["algebraic_variables"][self.stim_index]])
        if not np.all(np.isfinite(observation)) or not np.all(np.isfinite(self.rates)):
            raise FloatingPointError("Native equations produced nonfinite rates or readouts.")
        return self.rates.copy(), observation

    def simulate(self, beats=3, *, rtol=1e-7, atol=1e-9, sample_ms=0.5):
        """Integrate exact source equations, splitting every native pulse edge.

        RHS endpoint evaluation uses the interior one-sided limit. This avoids
        an inclusive pulse endpoint or the next beat's pulse contaminating a
        segment's implicit solver, without changing any source equation.
        """
        if (not np.isfinite(rtol) or not 0 < rtol <= 1e-3 or not np.isfinite(atol) or
                not 0 < atol <= 1e-3 or not np.isfinite(sample_ms) or not 0.1 <= sample_ms <= 1):
            raise ValueError("Numerical tolerances and recording step are outside this bounded adapter.")
        start = self.constant("i_Stim_Start", "millisecond")
        period = self.constant("i_Stim_Period", "millisecond")
        duration = self.constant("i_Stim_PulseDuration", "millisecond")
        state = self.initial_states.copy()
        all_times, all_states, statistics = [0.0], [state.copy()], []
        for left, right in pacing_segments(start, period, duration, beats):
            inner_left, inner_right = np.nextafter(left, right), np.nextafter(right, left)
            def rhs(time, values):
                return self.evaluate(float(np.clip(time, inner_left, inner_right)), values)[0]
            # <=1 ms maximum step is numerical resolution, not a pacing change.
            solution = solve_ivp(rhs, (left, right), state, method="BDF", rtol=rtol,
                                 atol=atol, max_step=1.0, dense_output=True)
            if not solution.success:
                raise RuntimeError(f"Native integration failed on [{left}, {right}]: {solution.message}")
            samples = np.arange(left + sample_ms, right, sample_ms)
            samples = np.append(samples, right)
            sampled_states = solution.sol(samples).T
            all_times.extend(samples.tolist())
            all_states.extend(sampled_states)
            state = solution.y[:, -1].copy()
            statistics.append({"interval_ms": [left, right], "nfev": solution.nfev,
                               "njev": solution.njev, "nlu": solution.nlu})
        times, states = np.asarray(all_times), np.asarray(all_states)
        observations = np.array([self.evaluate(t, x)[1] for t, x in zip(times, states)])
        if not np.all(np.isfinite(states)):
            raise FloatingPointError("Nonfinite native trajectory.")
        features = []
        for beat in range(beats):
            chosen = (times >= beat * period) & (times <= (beat + 1) * period)
            features.append(readout_features(times[chosen], *observations[chosen, :3].T))
        return {"times_ms": times, "observations": observations, "states": states,
                "beat_features": features, "solver_segments": statistics,
                "solver": {"method": "BDF", "rtol": rtol, "atol": atol,
                           "max_step_ms": 1.0, "recording_step_ms": sample_ms}}
