"""Freeze and run the native DUSP6 RNA prediction without reading study outcomes."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import resource
import shutil
import signal
import sys
import time
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
SOURCE = "data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml"
REFERENCE = "results/signal_dependent_expression_candidates_v2.json"
PINS = {
    SOURCE: "b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c",
    REFERENCE: "dcee2f626306216193f484ae99648632c358cc84b7386d84ae5f46d041695f94",
    "src/vhcell/signaling.py": "7f0345adc19c93223b70a754b1ad32b6a11ae94d2dd5f8c2f0a7459d71fb7710",
    "src/vhcell/signaling_sparse.py": "260ad71a71a8a694dbffaa8b360ccac2cdc8de40fb1c0f1c8f3bac9b777c4162",
    "scripts/run_python.py": "a312ad7d1c7007674ed77b3566881ad4ece5d87fc52a43ceec45ea78bc037372",
}
DOSES = (0., 1., 1.56)
TOLERANCES = {"standard": 1e-7, "tight": 1e-9}
TIMES = (0., 86400.)
PROTOCOL = {
    "study": "GSE282654", "source_and_helpers_sha256": PINS,
    "outcome": "log2 native cytoplasmic m_DUSP6 at 1.56 nM EGF / same-time 0 nM",
    "initial_E_nM": DOSES, "time_source_seconds": TIMES, "report_precision": "tight",
    "input": "One initial EGF bolus. Other six native ligands start at zero; PBS is inert.",
    "input_verification": "Verify exact fl(fl(requested concentration * source volume) / "
                          "source volume) for each initial ligand. Record actual E concentration.",
    "initial_state": "Native XML; no preincubation, medium reconstruction or parameter fitting.",
    "measurement_hypothesis": "Baseline-relative RNA library scale is comparable between "
                              "groups and whole-cell gene RNA tracks lumped cytoplasmic RNA.",
    "prediction_scope": "24h state abundance; no target read, RNA synthesis rate substitution "
                        "or additional signaling/metabolic feedback.",
    "solver": "native 1196 concentrations, SciPy BDF, existing fixed sparse Jacobian",
    "rtol": TOLERANCES, "atol_nM": 1e-12,
    "agreement": "RNA: abs(delta) <= 1e-9 nM + 1e-5 * max(abs(values)) for each "
                 "standard/tight pair and previously saved 0/1 nM endpoint.",
    "limits": {"CPU_seconds": 420, "wall_seconds": 480, "RSS_bytes": 2684354560,
               "pre_MemAvailable_bytes": 7 * 1024**3, "live_MemAvailable_bytes": 6 * 1024**3,
               "free_disk_bytes": 1024**3, "CPU_affinity": [0]},
}


def require(test, reason):
    if not test:
        raise ValueError(reason)


def sha(body):
    return hashlib.sha256(body).hexdigest()


def frozen_digest():
    # The protocol seal binds the executable source too. Preparation does not
    # open the remote XML or any expression data.
    record = {"protocol": PROTOCOL, "runner_sha256": sha(Path(__file__).read_bytes())}
    return sha(json.dumps(record, sort_keys=True, separators=(",", ":")).encode())


def scaled_error(a, b):
    return abs(a - b) / (1e-9 + 1e-5 * max(abs(a), abs(b)))


def verify_ligands(requested, represented, volumes):
    require(set(requested) == set(represented) == set(volumes), "ligand identities")
    for name, concentration in requested.items():
        volume = volumes[name]
        require(math.isfinite(volume) and volume > 0., "invalid ligand compartment volume")
        require(represented[name] == concentration * volume / volume, "ligand amount round trip")


def summarize(traces, anchors):
    expected = {(dose, grade) for dose in DOSES for grade in TOLERANCES}
    require(set(traces) == expected, "incomplete or extra dose/precision")
    initial = traces[(0., "standard")][0]
    for observations in traces.values():
        require(len(observations) == 2 and all(math.isfinite(x) and x > 0 for x in observations),
                "RNA abundance and its denominator must be finite and positive at both times")
        require(observations[0] == initial, "unmatched RNA starting state")
    convergence = max(scaled_error(x, y) for dose in DOSES for x, y in
                      zip(traces[(dose, "standard")], traces[(dose, "tight")]))
    references = {(0., "standard"): "no_EGF", (0., "tight"): "no_EGF",
                  (1., "standard"): "EGF_1nM", (1., "tight"): "EGF_1nM_tight"}
    replay = max(scaled_error(traces[case][-1], anchors[name]) for case, name in references.items())
    require(convergence <= 1 and replay <= 1, "precision or control reproduction failed")
    ratios = [x / y for x, y in zip(traces[(1.56, "tight")], traces[(0., "tight")])]
    return {"EGF_over_PBS": ratios, "log2_EGF_over_PBS": [math.log2(ratio) for ratio in ratios],
            "standard_tight_maximum_scaled_error": convergence, "reference_maximum_scaled_error": replay}


def resource_check(start, pre=False):
    limits = PROTOCOL["limits"]
    usage = resource.getrusage(resource.RUSAGE_SELF)
    mem = Path("/proc/meminfo").read_text().splitlines()
    available = int(next(line for line in mem if line.startswith("MemAvailable:")).split()[1]) * 1024
    metrics = {"wall_seconds": time.monotonic() - start,
               "CPU_seconds": usage.ru_utime + usage.ru_stime, "maximum_RSS_bytes": usage.ru_maxrss * 1024}
    require(metrics["wall_seconds"] < limits["wall_seconds"] and metrics["CPU_seconds"] < limits["CPU_seconds"],
            "elapsed time budget exceeded")
    require(metrics["maximum_RSS_bytes"] < limits["RSS_bytes"] and
            available >= limits["pre_MemAvailable_bytes" if pre else "live_MemAvailable_bytes"],
            "memory budget exceeded")
    require(shutil.disk_usage(ROOT).free >= limits["free_disk_bytes"], "free disk floor")
    return metrics


def run(seal):
    require(seal == frozen_digest(), "protocol or source changed")
    require(sys.platform == "linux" and os.sched_getaffinity(0) == {0}, "one Linux CPU 0 required")
    require(os.environ.get("TMPDIR") == "/dev/shm", "temporary solver files must use RAM")
    started = time.monotonic()
    resource_check(started, pre=True)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (420, 421))
    # Linux limits CPU independently of Python signal delivery. The launcher's
    # timeout independently limits wall time during a native-library call.
    def check_budget(signum, frame):
        resource_check(started)

    signal.signal(signal.SIGALRM, check_budget)
    signal.setitimer(signal.ITIMER_REAL, 5, 5)
    try:
        for path, checksum in PINS.items():
            require(sha((ROOT / path).read_bytes()) == checksum, "changed input " + path)
        sys.path.insert(0, str(ROOT / "src"))
        import numpy as np
        from vhcell.signaling import LIGANDS
        from vhcell.signaling_sparse import ConcentrationRHS, integrate_sparse

        source = (ROOT / SOURCE).read_text()
        xml = ET.fromstring(source)
        compartments = {c.get("id"): float(c.get("size")) for c in xml.iterfind(".//{*}compartment")}
        ligand_volumes = {s.get("id"): compartments[s.get("compartment")]
                          for s in xml.iterfind(".//{*}species") if s.get("id") in LIGANDS}
        reference = json.loads((ROOT / REFERENCE).read_bytes())
        require(reference["existing_trace_protocol"]["duration_seconds"] == TIMES[-1]
                and reference["native_model_sha256"] == PINS[SOURCE], "reference scope")
        anchors = {k: v["RNA_final_nM"] for k, v in
                   reference["selected_existing_RNA_state_summaries"]["DUSP6"].items()}
        traces = {}
        cases = []
        for dose in DOSES:
            requested = {ligand: dose if ligand == "E" else 0. for ligand in LIGANDS}
            rhs = ConcentrationRHS(source, requested)
            require(len(rhs.species) == 1196 and len(set(rhs.species)) == 1196, "native coordinates")
            represented = {k: float(rhs.initial_state[rhs.species.index(k)]) for k in requested}
            verify_ligands(requested, represented, ligand_volumes)
            for grade, rtol in TOLERANCES.items():
                simulation = integrate_sparse(rhs, np.array(TIMES), relative_tolerance=rtol,
                                              absolute_tolerance=1e-12, jacobian_mode="fixed")
                require(simulation["success"] and simulation["all_finite"], "failed native BDF")
                trace = simulation["trajectory"]
                require(trace.shape == (2, 1197) and np.array_equal(trace[:, 0], TIMES), "endpoint times")
                rna = trace[:, simulation["columns"].index("m_DUSP6")].tolist()
                traces[dose, grade] = rna
                cases.append({"dose_nM": dose, "precision": grade, "m_DUSP6_nM": rna,
                              "represented_initial_E_nM": represented["E"],
                              "nfev": simulation["nfev"], "njev": simulation["njev"], "nlu": simulation["nlu"]})
                resource_check(started)
                print(f"Finished {dose:g} nM {grade}", file=sys.stderr, flush=True)
        summary = summarize(traces, anchors)
        for path, checksum in PINS.items():
            require(sha((ROOT / path).read_bytes()) == checksum, "changed input after execution " + path)
        require(seal == frozen_digest(), "runner changed during execution")
        return {"study": PROTOCOL["study"], "frozen_protocol_sha256": seal, "passed": True,
                "completed_utc": datetime.now(timezone.utc).isoformat(), "time_source_seconds": TIMES,
                "cases": cases, "reference_endpoints_nM": anchors, **summary,
                "experimental_expression_values_read": 0, "parameter_fit": False,
                "versions": {n: importlib.metadata.version(n) for n in
                             ("numpy", "scipy", "libroadrunner", "python-libsbml")},
                "resources": resource_check(started)}
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", metavar="FROZEN_PROTOCOL_SHA256")
    args = parser.parse_args()
    output = run(args.run) if args.run else {"protocol_sha256": frozen_digest(), "protocol": PROTOCOL}
    print(json.dumps(output, sort_keys=True, allow_nan=False))
