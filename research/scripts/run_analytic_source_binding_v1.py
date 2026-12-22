"""Held first-source comparison; production execution requires a frozen plan."""

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import stat
import sys
import time
from types import SimpleNamespace

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = "data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml"
PARENT = "models/four_gene_expression_v1.json"
PARENT_SUMMARY = "runs/four_gene_expression_v1/summary.json"
REGISTRY = "results/source_invariant_registry_v1.json"
POLICY = "results/resource_budget_phase_v45.json"
FULL_JOURNAL = Path("/home/ubuntu/.cache/vhcell-analytic-source-binding-v1")
JOURNAL_CAP = 4 * 1024**2
RUN_DIRECTORY = "runs/analytic_source_binding_v1"
APPROVALS = ("results/analytic_source_binding_root_review_v1.json",
             "results/analytic_source_binding_prelaunch_review_v1.json")
FIXED_PINS = {
    SOURCE: "b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c",
    PARENT: "b492bcb6ee3c9942ab257f892339acee23a00f4418f76830438ef24de2faa97e",
    PARENT_SUMMARY: "69b27805ec4035808fce1be77f223d0942d3ddf5713a285b8f41c85316516860",
    "runs/four_gene_expression_v1_launch.json": "3ffcd13108aaa4a314d45b8d96dd23c2bc0a4614437514f8b635760c007da3a4",
    "runs/four_gene_expression_v1_exit.json": "76e987b68629c89eaf5ce0fb717f21fce97a371bf9ece50ac1d18e525777d321",
    REGISTRY: "8400f1c4f5a5bb6c2ff5d5156c0a5311f7d6c482e264269e26404398b2886327",
    POLICY: "4ec7c0ed3d80f3866c90d5e20490438e4c914642dc7ee7f2996f59f286c2cb1b",
    "results/four_gene_expression_saved_review_v1.json": "8cf449d44a2210b503ae59ba84af89bc45f61310a3c98a1d3b1b88334be246ce",
    "results/four_gene_expression_preservation_v1.json": "f8219971d816482c927b4697029874288cdf39406400985c8e2b56854320b868",
    "src/vhcell/analytic_promoters.py": "eb80096ea4872d29cbe3a2017647a65d72961ae622d851fcb40a6ac450f9fdcd",
    "src/vhcell/analytic_source_binding.py": "989dec937b7be246fe2bc491c2ba72b9389ac774055765274574f77c2c72675e",
}
INPUTS = (*FIXED_PINS, "scripts/run_analytic_source_binding_v1.py",
    "tests/test_analytic_source_binding_worker_v1.py", "tests/test_analytic_source_binding.py",
    "docs/ANALYTIC_SOURCE_BINDING_PLAN.md", "src/vhcell/__init__.py",
    "scripts/launch_analytic_source_binding_v1.py", "tests/test_analytic_source_binding_launcher_v1.py",
    "code_history/review_analytic_source_binding_root_v1.py")
LIMITS = {"CPU_seconds": 900, "child_wall_seconds": 1050, "whole_wall_seconds": 1080,
    "RSS_bytes": 2684354560, "prelaunch_MemAvailable_bytes": 7516192768,
    "live_MemAvailable_bytes": 6442450944, "CPU_affinity": [0], "core_limit": 0}
PHASE_MINIMUM = ("src/vhcell/analytic_source_binding.py", "tests/test_analytic_source_binding.py",
    "docs/ANALYTIC_SOURCE_BINDING_PLAN.md", "scripts/run_analytic_source_binding_v1.py",
    "tests/test_analytic_source_binding_worker_v1.py", "scripts/launch_analytic_source_binding_v1.py",
    "tests/test_analytic_source_binding_launcher_v1.py", "code_history/review_analytic_source_binding_root_v1.py",
    "models/analytic_source_binding_draft_v1.json", "models/analytic_source_binding_v1.json", *APPROVALS,
    RUN_DIRECTORY + "/manifest.json", RUN_DIRECTORY + "/summary.json",
    "runs/analytic_source_binding_v1_launch.json", "runs/analytic_source_binding_v1_exit.json",
    "runs/analytic_source_binding_v1.log", "docs/ANALYTIC_SOURCE_BINDING_RESULT.md",
    "results/analytic_source_binding_preservation_v1.json")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pinned_json(path):
    if digest(ROOT / path) != FIXED_PINS[path]:
        raise ValueError("Pinned metadata changed: " + path)
    return json.loads((ROOT / path).read_text())


def inherited_pins():
    parent, registry = pinned_json(PARENT), pinned_json(REGISTRY)
    merged = {}
    for mapping in (parent["input_sha256"], parent["approval_sha256"],
                    registry["input_sha256"], registry["software_sha256"]):
        for path, sha in mapping.items():
            if path in merged and merged[path] != sha:
                raise ValueError("Conflicting inherited pin")
            merged[path] = sha
    return merged


def authenticate(plan):
    # Authenticate direct metadata bytes BEFORE parsing their inherited maps.
    for path, sha in plan["input_sha256"].items():
        if digest(ROOT / path) != sha:
            raise ValueError("Direct input changed: " + path)
    for path, sha in FIXED_PINS.items():
        if digest(ROOT / path) != sha:
            raise ValueError("Fixed input changed: " + path)
    for path, sha in inherited_pins().items():
        if digest(ROOT / path) != sha:
            raise ValueError("Inherited input changed: " + path)


def profile_contract():
    parent = pinned_json(PARENT)
    selected = [c for c in parent["conditions"] if c["name"] in ("EGF_1nM", "EGF_1nM_tight")]
    if ([c["rtol"] for c in selected] != [1e-7, 1e-9]
            or any(c["transcription_off"] or c["EGF_initial_nM"] != 1 for c in selected)):
        raise ValueError("Exact accepted EGF standard/tight condition required")
    return {"schema": "analytic_source_binding_plan_v1", "source": SOURCE,
        "source_protocol": PARENT, "run_directory": RUN_DIRECTORY,
        "private_journal": {"path": str(FULL_JOURNAL), "maximum_bytes": JOURNAL_CAP},
        "maximum_code_bytes": 262144, "limits": LIMITS,
        "conditions": selected, "times": parent["times"], "events": parent["events"],
        "production_counts": {"native": 1196, "pairs": 141, "promoters": 282,
                              "retained_native": 914, "counters": 8, "solver": 922},
        "initialization": "raw C0; original Q0=D*C0; schedule anchor Centry=Q0/D; exact Q0[K]",
        "numerics": {"native_atol_nM": 1e-12, "SPRY2_native_atol_nM": 1e-18,
                     "Jacobian": "native reduced finite differences, then unchanged diagonal similarity"},
        "criteria": {"native": "1e-6nM+0.005maxabs", "all_eight_births": "1e-26mol+1e-5maxabs",
                     "native_floor_nM": -1e-9, "point_projection": "identical-input bitwise derivative identity",
                     "source_assessment": "unchanged accepted four-gene assessor and parent plans"}}


def require_plan(plan, frozen=True):
    if plan.get("status") != "FROZEN" and frozen:
        raise ValueError("Frozen source-binding plan required")
    if plan.get("status") not in ("DRAFT", "FROZEN"):
        raise ValueError("Explicit plan status required")
    for key, value in profile_contract().items():
        if plan.get(key) != value:
            raise ValueError("Plan contract changed: " + key)
    if set(plan.get("input_sha256", {})) != set(INPUTS):
        raise ValueError("Complete exact direct input pin set required")
    if frozen and set(plan.get("approval_sha256", {})) != set(APPROVALS):
        raise ValueError("Exact root and independent approval paths required")
    paths = plan.get("phase_files", [])
    if (not isinstance(paths, list) or len(set(paths)) != len(paths)
            or not set(PHASE_MINIMUM) <= set(paths)
            or any(not isinstance(p, str) or Path(p).is_absolute() or ".." in Path(p).parts for p in paths)):
        raise ValueError("Complete explicit project-relative phase inventory required")


def safe_json(value):
    if isinstance(value, dict): return {str(k): safe_json(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)): return [safe_json(v) for v in value]
    if isinstance(value, np.ndarray): return safe_json(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else str(float(value))
    if isinstance(value, np.generic): return value.item()
    return value


def journal_inventory(prefix):
    records = {}
    for path in sorted(Path(prefix).iterdir()):
        st = path.lstat()
        if (not stat.S_ISREG(st.st_mode) or path.is_symlink() or st.st_uid != os.getuid()
                or stat.S_IMODE(st.st_mode) != 0o600 or st.st_nlink != 1):
            raise ValueError("Private regular owned0600 journal files required")
        records[path.name] = {"bytes": st.st_size, "allocated_bytes": st.st_blocks * 512,
                              "sha256": digest(path)}
    return records


def phase_bytes(plan, pending=0):
    total = pending + sum((ROOT / p).stat().st_size for p in plan["phase_files"] if (ROOT / p).is_file())
    if total > plan["maximum_code_bytes"]: raise ValueError("Complete phase byte cap exceeded")
    return total


def resources(plan):
    """Coarse boundary checks only; the root supervisor owns the fast watchdog."""
    policy = pinned_json(POLICY)
    project = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
    fs = os.statvfs(ROOT)
    free = fs.f_bavail * fs.f_frsize
    memory = {line.split(":")[0]: int(line.split()[1]) * 1024
              for line in Path("/proc/meminfo").read_text().splitlines() if ":" in line}
    if (project > policy["maximum_project_path_visible_bytes"]
            or free < policy["minimum_filesystem_free_bytes"]
            or memory["MemAvailable"] < LIMITS["live_MemAvailable_bytes"]):
        raise ValueError("Project/free-memory/filesystem resource boundary failed")
    return {"phase_bytes": phase_bytes(plan), "project_bytes": project,
            "filesystem_free_bytes": free, "MemAvailable_bytes": memory["MemAvailable"]}


def save_array(prefix, name, array, maximum_bytes=JOURNAL_CAP):
    prefix = Path(prefix)
    if not name.replace("_", "").isalnum(): raise ValueError("Fixed flat journal name required")
    target = prefix / (name + ".npy")
    if target.exists(): raise FileExistsError("Returned evidence already exists")
    array = np.asarray(array)
    if array.dtype.kind not in "biufc": raise ValueError("Only non-object numeric returns can be preserved")
    stream = io.BytesIO()
    np.lib.format.write_array(stream, array, version=(1, 0), allow_pickle=False)
    body = stream.getvalue()
    inventory = journal_inventory(prefix)
    st, fs = prefix.stat(), os.statvfs(prefix)
    block = fs.f_frsize
    allocated_new = ((len(body) + block - 1) // block) * block
    if max(st.st_size + sum(r["bytes"] for r in inventory.values()) + len(body),
           st.st_blocks * 512 + block + sum(r["allocated_bytes"] for r in inventory.values()) + allocated_new) > maximum_bytes:
        raise ValueError("Returned array cannot fit the remaining private cap")
    with os.fdopen(os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as handle:
        handle.write(body); handle.flush(); os.fsync(handle.fileno())
    return {"shape": list(array.shape), "dtype": str(array.dtype), "sha256": digest(target)}


def save_metadata(prefix, value):
    """Keep input/order/entry evidence private even if no solve is reached."""
    body = (json.dumps(safe_json(value), separators=(",", ":"), allow_nan=False) + "\n").encode()
    if len(body) > 131072: raise ValueError("Private metadata cap exceeded")
    prefix = Path(prefix)
    inventory = journal_inventory(prefix)
    others = [r for n, r in inventory.items() if n != "metadata.json"]
    st, fs = prefix.stat(), os.statvfs(prefix)
    block = fs.f_frsize
    if max(st.st_size + sum(r["bytes"] for r in others) + len(body),
           st.st_blocks * 512 + block + sum(r["allocated_bytes"] for r in others)
           + ((len(body) + block - 1) // block) * block) > JOURNAL_CAP:
        raise ValueError("Private metadata cannot fit remaining journal cap")
    with os.fdopen(os.open(prefix / "metadata.json", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as handle:
        handle.write(body); handle.flush(); os.fsync(handle.fileno())


def preserve_return(solution, native, coordinates, expected_times, save):
    # Save even wrong-shaped/nonfinite/complex returns BEFORE inspecting them.
    times, raw = np.asarray(solution.t), np.asarray(solution.y)
    save("solver_times", times); save("solver_coordinates", raw)
    if (times.dtype != np.dtype("float64") or raw.dtype != np.dtype("float64")
            or times.ndim != 1 or raw.shape != (len(native.kept_indices), len(times))
            or not np.isfinite(times).all() or not np.isfinite(raw).all()):
        raise ValueError("Returned arrays preserved but cannot reconstruct a finite full trajectory")
    retained = coordinates.decode(raw.T)
    full = np.asarray([native.reconstruct(float(t), c) for t, c in zip(times, retained)])
    save("full_concentrations", full)
    if not solution.success:
        raise RuntimeError("Reduced integration failed: " + str(solution.message))
    if not np.array_equal(times, expected_times): raise ValueError("Returned source grid changed")
    return full


def make_trace(solution, full, rates, observer):
    count = len(observer.events)
    return {"times": np.asarray(solution.t), "species": list(observer.species), "events": observer.events,
        "native_concentrations": full, "cumulative_birth_mol": solution.y[-count:].T.copy(),
        "birth_rate_mol_s": rates, "volume_litre": observer.volume_litre,
        "nfev": solution.nfev, "njev": solution.njev, "nlu": solution.nlu}


def point_gate(native, full_observer, points, save, readback=None):
    inputs, direct, reduced, seen = [], [], [], []
    try:
        for t, retained in points:
            full = native.reconstruct(t, retained)
            inputs.append(full)
            direct.append(np.asarray(full_observer(t, full)).copy())
            if readback is not None: seen.append(np.asarray(readback()).copy())
            reduced.append(np.asarray(native(t, retained)).copy())
    finally:
        save("point_inputs", np.asarray(inputs))
        save("point_full_derivatives", np.asarray(direct))
        save("point_reduced_derivatives", np.asarray(reduced))
        if readback is not None: save("native_setter_readback", np.asarray(seen))
    expected = np.asarray(direct)[:, list(native.kept_indices)]
    actual = np.asarray(reduced)
    if (expected.dtype != np.dtype("float64") or actual.dtype != np.dtype("float64")
            or not np.isfinite(expected).all() or not np.isfinite(actual).all()
            or not np.array_equal(expected.view(np.uint64), actual.view(np.uint64))):
        raise ValueError("Identical-input reduced/full point projection mismatch")
    return {"points": len(points), "projection_bitwise_equal": True}


class ComparisonError(ValueError):
    def __init__(self, report):
        super().__init__("Registered full native/eight-counter comparison failed")
        self.assessment = report


def compare_full(values, reference, native_count=1196, counter_factor=1., promoter_indices=()):
    a, b = np.asarray(values), np.asarray(reference)
    if (a.ndim != 2 or a.shape != b.shape or a.shape[1] <= native_count
            or np.iscomplexobj(a) or np.iscomplexobj(b)
            or not np.isfinite(a).all() or not np.isfinite(b).all()
            or not math.isfinite(counter_factor) or counter_factor <= 0):
        raise ValueError("Finite matching full-state/counter arrays required")
    native_errors = abs(a[:, :native_count] - b[:, :native_count]) / (
        1e-6 + .005 * np.maximum(abs(a[:, :native_count]), abs(b[:, :native_count])))
    native = float(np.max(native_errors))
    x, y = a[:, native_count:] * counter_factor, b[:, native_count:] * counter_factor
    counter_errors = abs(x - y) / (1e-26 + 1e-5 * np.maximum(abs(x), abs(y)))
    counters = float(np.max(counter_errors))
    report = {"all_native": native, "all_counters": counters,
              "per_counter": np.max(counter_errors, axis=0).tolist()}
    if promoter_indices:
        keep = sorted(set(range(native_count)) - set(promoter_indices))
        report.update(promoter_native=float(np.max(native_errors[:, list(promoter_indices)])),
                      retained_native=float(np.max(native_errors[:, keep])))
    if max(native, counters) > 1: raise ComparisonError(report)
    return report


def verify_runtime_constants(source_model, getter):
    """Bind ALL source constants, not just the isolated promoter coefficients."""
    records = []
    for entries, value_name, kind in ((source_model.getListOfParameters(), "getValue", "parameter"),
                                      (source_model.getListOfCompartments(), "getSize", "compartment")):
        for item in entries:
            expected, actual = getattr(item, value_name)(), getter(item.getId())
            if (not item.getConstant() or np.iscomplexobj(actual)
                    or not math.isfinite(float(actual)) or float(actual) != float(expected)):
                raise ValueError("Runtime fixed source constant differs: " + item.getId())
            records.append([kind, item.getId(), float(actual)])
    body = json.dumps(records, separators=(",", ":"), allow_nan=False).encode()
    return {"parameter_count": sum(r[0] == "parameter" for r in records),
            "compartment_count": sum(r[0] == "compartment" for r in records),
            "ordered_runtime_constants_sha256": hashlib.sha256(body).hexdigest(), "passed": True}


def load_runtime():
    # No native/source imports occur during plan preparation or synthetic tests.
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_four_gene_expression_v1 as accepted
    import libsbml
    from scipy.integrate import solve_ivp
    from vhcell.analytic_promoters import PromoterSchedule
    from vhcell.analytic_source_binding import capture_entry, ReducedBirthRHS, ProjectedCoordinates, ProjectedAmountRHS
    from vhcell.expression_events import NativeBirthEvents
    from vhcell.expression_amounts import AmountCoordinates, coordinates_from_sbml
    from vhcell.signaling_sparse import BoundedSparseJacobian
    from vhcell.spry2_integration import native_tolerances
    return SimpleNamespace(**locals())


def _json(path, value, maximum=32768, plan=None):
    body = (json.dumps(safe_json(value), separators=(",", ":"), allow_nan=False) + "\n").encode()
    if len(body) > maximum: raise ValueError("Compact evidence output cap exceeded")
    if plan is not None: phase_bytes(plan, pending=len(body))
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as handle:
        handle.write(body)


def run(protocol, expected):
    protocol = Path(protocol)
    if digest(protocol) != expected: raise ValueError("Frozen protocol digest mismatch")
    plan = json.loads(protocol.read_text()); require_plan(plan); authenticate(plan)
    for path, sha in plan["approval_sha256"].items():
        if digest(ROOT / path) != sha or json.loads((ROOT / path).read_text()).get("passed") is not True:
            raise ValueError("Passed exact approval receipt required")
    output = ROOT / RUN_DIRECTORY
    if output.exists() or FULL_JOURNAL.exists(): raise FileExistsError("Fresh run and private journal required")
    output.mkdir(mode=0o700); FULL_JOURNAL.mkdir(mode=0o700)
    result = {"schema": "analytic_source_binding_result_v1", "passed": False, "failure": None,
        "protocol_sha256": expected, "completed_conditions": [], "conditions": {},
        "all_pins_unchanged_after": False, "private_journal": {"path": str(FULL_JOURNAL), "inventory": {}},
        "bitwise_native_trajectory_equivalence_claimed": False, "physical_clock_validated": False}
    started = time.monotonic(); old_journal = None; parent_summary = None
    try:
        result["resources_before"] = resources(plan)
        runtime = load_runtime(); accepted = runtime.accepted
        parent = pinned_json(PARENT); old_parent = accepted.read_parent()
        source = (ROOT / SOURCE).read_text(); registry = pinned_json(REGISTRY)
        if registry["counts"]["stationary_promoter_pairs"] != 141 or registry["source_sha256"] != FIXED_PINS[SOURCE]:
            raise ValueError("Accepted full source registry required")
        document = runtime.libsbml.readSBMLFromString(source); model = document.getModel()
        if (accepted.audit_pik3c2a(source) != parent["PIK3C2A_source"]
                or accepted.accepted_v5.audit_pool(source) != old_parent["SPRY2_pool"]):
            raise ValueError("Parent source ownership proofs changed")
        tail = model.getSpecies("m_SPRY2").getInitialConcentration() * math.exp(
            -model.getParameter("k2929").getValue() * plan["times"][-1])
        if tail != old_parent["numerics"]["SPRY2_positive_TCoff_tail_nM"]:
            raise ValueError("Original SPRY2 positive tail gate changed")
        parent_summary = pinned_json(PARENT_SUMMARY)
        old_journal = Path(parent_summary["full_state_journal"]["path"])
        if accepted.journal_inventory(old_journal) != parent_summary["full_state_journal"]["inventory"]:
            raise ValueError("Accepted source journal changed")
        metadata = json.loads((old_journal / "species.json").read_text())
        if metadata["times"] != plan["times"] or metadata["shape"] != [10, 1204]:
            raise ValueError("Exact accepted parent shape/time metadata required")
        private_metadata = {"protocol_sha256": expected, "input_sha256": plan["input_sha256"],
            "parent_source_protocol_sha256": FIXED_PINS[PARENT], "source_sha256": FIXED_PINS[SOURCE],
            "registry_sha256": FIXED_PINS[REGISTRY], "species": metadata["species"],
            "times": plan["times"], "events": plan["events"], "cases": {}}
        save_metadata(FULL_JOURNAL, private_metadata)
        traces = {}
        _json(output / "manifest.json", {"protocol_sha256": expected, "input_sha256": plan["input_sha256"],
            "source_registry_sha256": FIXED_PINS[REGISTRY], "scope": "First EGF pair; analytic promoters, unchanged eight births."},
            maximum=8192, plan=plan)
        for case in plan["conditions"]:
            authenticate(plan); resources(plan)
            name = case["name"]; print("Running registered analytic case:", name, flush=True)
            observer = runtime.NativeBirthEvents(source,
                {s: 1. if s == "E" else 0. for s in accepted.LIGANDS}, accepted.EVENTS)
            if (len(observer.base.species) != 1196 or len(observer.species) != 1204
                    or list(observer.species) != metadata["species"] or len(observer.events) != 8):
                raise ValueError("Exact1196+8 accepted state/event identity required")
            mrnas = [s for s in observer.base.species if s.startswith("m_")]
            original_map = runtime.coordinates_from_sbml(source, observer.base.species, observer.base.initial_state, mrnas)
            full_map = runtime.AmountCoordinates(observer.species,
                [*original_map.compartments, *(["Cytoplasm"] * 8)], original_map.volumes,
                observer.initial_state, mrnas, promoter_conservation_verified=True)
            entry = runtime.capture_entry(full_map, observer.initial_state)
            save = lambda label, array: save_array(FULL_JOURNAL, name + "_" + label, array)
            for field in ("constructor_C0", "scales", "solver_Q0", "entry_C0"): save(field, entry[field])
            rr = observer.base.roadrunner
            constant_binding = verify_runtime_constants(model, rr.__getitem__)
            parameters = {p: float(rr[p]) for row in registry["promoter_rows"] for p in row[4:6]}
            volumes = {row[2]: float(rr[row[2]]) for row in registry["promoter_rows"]}
            schedule = runtime.PromoterSchedule(registry, observer.base.species, entry["entry_C0"][:1196],
                parameters, volumes, expected_source_sha256=FIXED_PINS[SOURCE])
            native = runtime.ReducedBirthRHS(observer, schedule, entry, tuple(e.name for e in observer.events))
            coordinates = runtime.ProjectedCoordinates(full_map, native.kept_indices)
            amounts = runtime.ProjectedAmountRHS(native, coordinates, entry["solver_Q0"][list(native.kept_indices)])
            if len(native.species) != 922 or len(schedule.promoter_indices) != 282:
                raise ValueError("Exact914+8 retained production coordinates required")
            private_metadata["cases"][name] = {"condition": case, "kept_indices": list(native.kept_indices),
                "promoter_indices": list(schedule.promoter_indices), "parameters": parameters, "volumes": volumes,
                "reference_time": 0., "entry_level": "original full Q0/D", "runtime_constants": constant_binding}
            save_metadata(FULL_JOURNAL, private_metadata)
            reference = np.load(old_journal / (name + ".npy"), allow_pickle=False)
            if reference.dtype != np.dtype("float64") or reference.shape != (10, 1204) or not np.isfinite(reference).all():
                raise ValueError("Complete finite accepted parent array required before point gate")
            points = [(0., native.initial_state.copy())] + [(float(t), row[list(native.kept_indices)])
                for t, row in zip(plan["times"], reference)]
            point = point_gate(native, observer, points, save,
                readback=lambda: rr.model.getFloatingSpeciesConcentrations())
            result["conditions"][name] = {"point_gate": point}
            absolute = coordinates.scaled_atol(runtime.native_tolerances(full_map, tail)[list(native.kept_indices)])
            jacobian = runtime.BoundedSparseJacobian(native)
            def jac(t, q): return coordinates.push_jacobian(jacobian(t, coordinates.decode(q)))
            solution = runtime.solve_ivp(amounts, (0., plan["times"][-1]), amounts.initial_state,
                t_eval=np.asarray(plan["times"]), method="BDF", rtol=case["rtol"], atol=absolute, jac=jac)
            full = preserve_return(solution, native, coordinates, plan["times"], save)
            rates = np.asarray([observer(t, c)[-8:] * observer.volume_litre * 1e-9 for t, c in zip(solution.t, full)])
            save("birth_rates", rates)
            trace = make_trace(solution, full, rates, observer)
            assessment = accepted.assess(trace, observer, model, old_parent, parent, case)
            result["conditions"][name]["source_assessment"] = assessment
            comparison = compare_full(full, reference, counter_factor=observer.volume_litre * 1e-9,
                                      promoter_indices=schedule.promoter_indices)
            result["conditions"][name].update(parent_comparison=comparison,
                solver={"nfev": solution.nfev, "njev": solution.njev, "nlu": solution.nlu})
            result["completed_conditions"].append(name); traces[name] = trace
            del observer, rr, native, amounts, jacobian
            import gc
            gc.collect()
        pair = accepted.accepted_v5.convergence(traces[plan["conditions"][0]["name"]], traces[plan["conditions"][1]["name"]])
        result["paired_convergence"] = pair
        if max(pair["all_state_maximum_normalized_error"], pair["cumulative_maximum_normalized_error"]) > 1:
            raise ValueError("Reduced standard/tight convergence failed")
        result["passed"] = True
    except Exception as error:
        result["failure"] = {"type": type(error).__name__, "message": str(error)}
        if hasattr(error, "assessment"): result["failure"]["assessment"] = safe_json(error.assessment)
    try:
        result["private_journal"]["inventory"] = journal_inventory(FULL_JOURNAL)
        authenticate(plan)
        for path, sha in plan["approval_sha256"].items():
            if digest(ROOT / path) != sha: raise ValueError("Final approval receipt changed")
        if old_journal is not None and accepted.journal_inventory(old_journal) != parent_summary["full_state_journal"]["inventory"]:
            raise ValueError("Accepted parent journal changed after comparison")
        if digest(protocol) != expected: raise ValueError("Final frozen protocol changed")
        result["all_pins_unchanged_after"] = True
    except Exception as error:
        result.update(passed=False, integrity_failure=str(error))
    result["elapsed_seconds"] = time.monotonic() - started
    try: result["resources_after"] = resources(plan)
    except Exception as error: result.update(passed=False, resource_failure_after=str(error))
    result["return_preservation"] = "Returned solver arrays precede assessment; internal unreturned states are unavailable."
    _json(output / "summary.json", result, plan=plan)
    print(json.dumps({"passed": result["passed"], "failure": result["failure"], "summary_sha256": digest(output / "summary.json")}), flush=True)
    return int(not result["passed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--run", required=True); parser.add_argument("--sha256", required=True)
    args = parser.parse_args(); raise SystemExit(run(args.run, args.sha256))
