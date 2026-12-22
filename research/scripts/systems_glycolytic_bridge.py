"""Issue study 727 short-time glycolytic simulations and check every saved clock."""
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from vhcell import glycolysis_minute_reference_v1 as core
from vhcell import systems_metabolite_context as bath
from vhcell import systems_glycolytic_bridge as b

PLAN = "6a8d5b97ec5c9cfca48bd64f452279263262162579ecf5e7957d93f5c2f82268"
SOURCE = "e8b87fafc966f55eb61cfb4e904277b6dcae2e561f899085e7b9f7c7cdb6b48b"
ATLAS = "28777b64dd5454773ccc3651b1fc44b2f63d4731ed3c008c032c06678e598264"
ROOT = Path(__file__).resolve().parents[1]
BASE = "2026-12-18-systems-"
STOCKS = [bath.STATES.index(k) for k in bath.STOCKS]


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def checked(path, expected):
    if not expected or digest(path) != expected:
        raise ValueError(f"Unverified {path}")
    return path


def normal_pressure():
    if sys.platform == "darwin":
        while subprocess.check_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"]).strip() != b"1":
            time.sleep(8)


def read(folder, pin):
    issued = folder.parent / (BASE + "translation-cell") / "issued"
    receipt = json.loads(checked(issued / "primary.json", pin).read_text())
    if (receipt["study"] != 726 or receipt["plan"] != SOURCE or receipt["name"] != "coupled"
            or set(receipt["files"]) != {"coupled.npz"} or set(receipt["modes"]) != {"coupled"}
            or tuple(receipt["minutes"]) != b.CLOCKS or not receipt["code"]):
        raise ValueError("Invalid 726 primary receipt")
    checked(ROOT / "docs/repeat_systems_translation_cell_plan.md", SOURCE)
    for name, sha in receipt["code"].items():
        checked(ROOT / name, sha)
    atlas = folder.parent / (BASE + "atlas") / "issued" / "metadata.npz"
    with np.load(checked(atlas, ATLAS)) as f:
        genes = f["genes"]
    if genes.shape != (19301,):
        raise ValueError("Unexpected gene count")
    source = receipt["files"]["coupled.npz"]
    with np.load(checked(issued / "coupled.npz", source)) as f:
        drive = b.inputs(f["genes"], f["minutes"], f["protein"], genes)
    return drive, source


def audit(x, rates, drive, finite):
    """Cross-check by multiplying signed rates instead of abundance parameters."""
    if (not np.isfinite(x).all() or x[:, :27].min() < 0 or np.any(x[:, 29] != 0)
            or rates.shape != (len(x), 17) or not np.isfinite(rates).all()):
        raise ArithmeticError("Invalid stock, meter or rate")
    nominal = core.nominal_parameters()
    expected = np.array([list(core.rates(dict(zip(bath.STATES, row[:27].tolist(), strict=True)),
                                         nominal).values()) for row in x])
    if drive is not None:
        for i, symbol in enumerate(b.SYMBOLS):
            for start, stop, a, z in zip(b.KNOTS[:-1], b.KNOTS[1:], drive[:-1, i], drive[1:, i], strict=True):
                # Include the last clock only once.
                end = stop + int(stop == b.KNOTS[-1])
                fraction = np.arange(end - start) / (stop - start)
                expected[start:end, core.RATE_NAMES.index(symbol)] *= 2.**((1.-fraction)*a + fraction*z)
    maximum = float(abs(expected - rates).max())
    if not np.allclose(expected, rates, rtol=2e-13, atol=1e-14):
        raise ArithmeticError("Rate response mismatch")
    net = x - x[0]
    pools = net[:, :27] @ bath.POOLS.T
    errors = dict(adenylates=pools[:, 0], nad=pools[:, 1], nucleotides=pools[:, 2],
                  creatine=pools[:, 3], phosphoryl=pools[:, 4],
                  glucose=net[:, bath.G] + finite * net[:, 27],
                  lactate=net[:, bath.L] - finite * net[:, 28],
                  carbon=bath.PHI * (net[:, :27] @ bath.CARBON) - net[:, 27] + .5*net[:, 28])
    deviations = {k:float(abs(v).max()) for k, v in errors.items()}
    if max(deviations.values()) >= 1e-10:
        raise ArithmeticError(f"Conservation failed {deviations}")
    return dict(deviations, rate=maximum)


def discrepancy(x, y, absolute, relative):
    ratio = abs(x-y) / (absolute + relative*np.maximum(abs(x), abs(y)))
    if not np.isfinite(ratio).all() or ratio.max() > 1:
        raise ArithmeticError(f"Accuracy gate exceeded by factor {ratio.max()}")
    return float(ratio.max())


def ratios(x, base):
    if min(x[:, STOCKS].min(), base[:, STOCKS].min()) <= 0:
        raise ValueError("Cannot report log of nonpositive free concentration")
    return np.log2(x[:, STOCKS] / base[:, STOCKS])


def describe(fine, coarse):
    records = {}
    for symbol, values, replay in zip(bath.STOCKS, fine.T, coarse.T, strict=True):
        t = int(abs(values).argmax())
        error = float(abs(values - replay).max())
        records[symbol] = dict(t_peak=t, peak=float(values[t]), terminal=float(values[-1]),
                               error=error, resolved=bool(abs(values[t]) > max(1e-9, 10*error)))
    return records


def simulations(arms, grade):
    normal_pressure()
    prep = b.integrate(grade)
    yield "preparation", prep
    for boundary, finite in (("finite", True), ("clamped", False)):
        for name, path in arms.items():
            normal_pressure()
            yield boundary + "_" + name, b.integrate(
                grade, prepared=prep[0][-1, :27], drive=path, finite=finite)


def issue(folder, pin):
    checked(folder / "plan.md", PLAN)
    normal_pressure()
    drive, source = read(folder, pin)
    arms = b.arms(drive)
    output = folder / "issued"
    output.mkdir()
    receipt = dict(study=727, plan=PLAN, primary=pin, coupled=source, metadata=ATLAS,
                   phi=bath.PHI, symbols=b.SYMBOLS, absolute_log2_max=abs(drive).max(0).tolist(),
                   code=digest(folder / "frozen.sha256"), checks={}, contrasts={}, files={})
    trajectories = {}
    for grade in b.TOLERANCES:
        trajectories[grade] = {}
        for label, (states, rates) in simulations(arms, grade):
            trajectories[grade][label] = states, rates
            boundary, _, mode = label.partition("_")
            path = arms[mode] if mode else None
            name = grade + "_" + label
            destination = output / (name + ".npz")
            with destination.open("xb") as f:
                np.savez_compressed(f, minutes=np.arange(len(states)), states=states[:, :27],
                                    meters=states[:, 27:], rates=rates, symbols=b.SYMBOLS,
                                    drive=np.zeros((1, 4)) if path is None else path,
                                    knots=[0] if path is None else b.KNOTS,
                                    stocks=bath.STATES, meter_names=bath.METERS, reactions=core.RATE_NAMES)
            receipt["files"][destination.name] = digest(destination)
            checks = audit(states, rates, path, boundary == "finite")
            if grade == "fine":
                x, v = trajectories["coarse"][label]
                checks["scaled_states"] = discrepancy(states, x, 1e-10, 1e-5)
                checks["scaled_rates"] = discrepancy(rates, v, 1e-9, 1e-4)
            receipt["checks"][name] = checks
            print(name, checks, flush=True)

    for boundary in ("finite", "clamped"):
        for arm, base in [(name, "flat") for name in arms] + [("coupled", "permuted")]:
            pair = [ratios(group[boundary + "_" + arm][0], group[boundary + "_" + base][0])
                    for group in trajectories.values()]
            receipt["contrasts"][f"{boundary}_{arm}_vs_{base}"] = describe(pair[1], pair[0])
    path = output / "issued.json"
    with path.open("x") as f:
        json.dump(receipt, f, indent=2, allow_nan=False)
        f.write("\n")
    print("issued", digest(path))


if __name__ == "__main__":
    issue(Path(sys.argv[1]).resolve(), sys.argv[2])
