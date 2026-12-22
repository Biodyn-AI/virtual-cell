# SPDX-License-Identifier: GPL-3.0-only
"""Faithful numerical port of Pavel et al. (2021)'s three-state Maple model.

Equations derive from GPL-3.0 upstream Script.mw, commit 891d07e61d1869ef47eb7f085a6b5cf66418d180.
State order follows its exported files: autophagy A, alpha-catenin C, YAP/TAZ Y.
States and time retain native unspecified units; this is not a lysosome model.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import urllib.request
import zipfile

import numpy as np
from scipy.integrate import solve_ivp


AUTOPHAGY_COMMIT = "891d07e61d1869ef47eb7f085a6b5cf66418d180"
UPSTREAM_BASE = ("https://raw.githubusercontent.com/rtuaic/"
                 f"Pavel-Nature-Communications-2021/{AUTOPHAGY_COMMIT}/")
SOURCE_HASHES = {
    "Script.mw": "7e3f0fe4dbc248f79473d4f854e017de6f0dfd55a7bfbda5e840e820b51bcd99",
    "Data_Output.zip": "f30bc1ce77d400904d2efd9cf68c0ba5d50f5752a59b4ff8ff8f4d61a1bac35b",
    "LICENSE": "3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986",
    "README.md": "37d4fd2ebd67ef5fcf29647a8f46fb506cd5b90e38ab47815e50f8a886f088be",
    "Maple_Installation_guide.txt": "17e92f248b9abc6568b2ec9396b5cdc1c4a49bc8ed29ad2037d081ec75cbc99d",
}


def verify_cached_sources(cache: Path) -> list[dict]:
    """Refuse altered or missing upstream assets instead of silently replacing them."""
    assets = []
    for name, expected in SOURCE_HASHES.items():
        path = cache / name
        if not path.is_file():
            raise ValueError(f"Missing upstream asset: {name}")
        content = path.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        if digest != expected:
            raise ValueError(f"Upstream asset checksum differs: {name}")
        assets.append({"path": name, "url": UPSTREAM_BASE + name,
                       "sha256": digest, "bytes": len(content)})
    return assets


def acquire_sources(cache: Path) -> dict:
    """Acquire only the pinned small source/license/reference files (remote use)."""
    cache.mkdir(parents=True, exist_ok=True)
    manifest_path = cache / "source_manifest.json"
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if previous and previous.get("commit") != AUTOPHAGY_COMMIT:
        raise ValueError("Cached source manifest belongs to another version")
    for name, expected in SOURCE_HASHES.items():
        path = cache / name
        if not path.exists():
            with urllib.request.urlopen(UPSTREAM_BASE + name, timeout=60) as response:
                content = response.read(5_000_001)
            if len(content) > 5_000_000 or hashlib.sha256(content).hexdigest() != expected:
                raise ValueError(f"Unexpected upstream asset: {name}")
            path.write_bytes(content)
    manifest = {
        "repository": "rtuaic/Pavel-Nature-Communications-2021",
        "commit": AUTOPHAGY_COMMIT, "license": "GPL-3.0",
        "retrieved_at_utc": previous.get("retrieved_at_utc", datetime.now(timezone.utc).isoformat()),
        "assets": verify_cached_sources(cache),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def native_initial_state(catenin_scale: float) -> np.ndarray:
    """Preserve source sweep A(0)=Y(0)=1, C(0)=v_C, rather than README wording."""
    return np.array([1.0, catenin_scale, 1.0])


def native_rhs(time, state, yap_feedback: float, catenin_scale: float):
    """Map upstream eq1/eq3/eq2 to exported A/C/Y order with unchanged constants.

    v_Y is a feedback/kinetic parameter, not initial Y. In the native sweep v_C
    sets both initial C and a kinetic prefactor; C_max=3*v_C and Y_max=4.
    """
    autophagy, catenin, yap = state
    # -expm1(-x) evaluates the source's 1-exp(-x) accurately near zero.
    autophagy_derivative = -(0.1 + yap_feedback * -np.expm1(-yap)) * autophagy
    catenin_derivative = (3.0 * catenin_scale * yap_feedback
                          * -np.expm1(-autophagy)
                          * (1.0 - catenin / (3.0 * catenin_scale)) * catenin)
    yap_derivative = (-yap * catenin + 1.2 * -np.expm1(-autophagy)
                      * (1.0 - yap / 4.0) * yap)
    return np.array([autophagy_derivative, catenin_derivative, yap_derivative])


def simulate_native(yap_feedback: float, catenin_scale: float, times,
                    rtol: float = 1e-9, atol: float = 1e-12) -> np.ndarray:
    """Run the unmodified native parameterization using SciPy DOP853."""
    if not np.isfinite(yap_feedback) or yap_feedback < 0:
        raise ValueError("YAP feedback must be finite and nonnegative")
    if not np.isfinite(catenin_scale) or catenin_scale <= 0:
        raise ValueError("Native catenin scale must be finite and positive")
    times = np.asarray(times, dtype=float)
    if (times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all()
            or times[0] != 0 or not np.all(np.diff(times) > 0)):
        raise ValueError("Require a finite, increasing time grid beginning at zero")
    if not (np.isfinite(rtol) and np.isfinite(atol) and 0 < rtol < 1 and atol > 0):
        raise ValueError("Require positive finite integration tolerances")
    solution = solve_ivp(
        native_rhs, (0.0, times[-1]), native_initial_state(catenin_scale),
        args=(yap_feedback, catenin_scale), t_eval=times, method="DOP853",
        # Native exports are sampled every 0.1 time unit. Limiting the internal
        # step prevents dense-output undershoot as YAP decays towards zero;
        # physical states are never clipped and the audit tolerance is unchanged.
        rtol=rtol, atol=atol, max_step=0.1,
    )
    if not solution.success:
        raise RuntimeError(f"Autophagy integration failed: {solution.message}")
    return np.column_stack((solution.t, solution.y.T))


def reference_cases(cache: Path):
    """Read verified official trajectories directly from ZIP, without extraction."""
    verify_cached_sources(cache)
    pattern = re.compile(r"File-v_Y eq ([.\d]+) and v_C eq ([.\d]+) \.dat")
    with zipfile.ZipFile(cache / "Data_Output.zip") as archive:
        entries = archive.infolist()
        if sum(entry.file_size for entry in entries) > 25_000_000:
            raise ValueError("Reference archive exceeds 25MB uncompressed limit")
        for entry in entries:
            match = pattern.fullmatch(entry.filename)
            if match is None:
                raise ValueError(f"Unexpected reference member: {entry.filename}")
            reference = np.loadtxt(io.BytesIO(archive.read(entry)), delimiter=",")
            yield entry.filename, float(match[1]), float(match[2]), reference


def compare_reference(trajectory, reference, rtol: float = 1e-4,
                      atol: float = 2e-5) -> dict:
    """Compare all printed states; defaults are declared before native comparison.

    The reference was exported with Maple's %g (six significant digits) and
    unspecified default solver tolerances. This is a numerical reproduction
    tolerance in native units, not a tolerance on biological prediction error.
    """
    trajectory, reference = np.asarray(trajectory), np.asarray(reference)
    if trajectory.shape != reference.shape or trajectory.ndim != 2 or trajectory.shape[1] != 4:
        raise ValueError("Expected equal four-column trajectories")
    if not np.isfinite(trajectory).all() or not np.isfinite(reference).all():
        raise ValueError("Cannot compare nonfinite trajectories")
    if not np.allclose(trajectory[:, 0], reference[:, 0], rtol=0, atol=1e-12):
        raise ValueError("Reference and simulation time grid differ")
    difference = np.abs(trajectory[:, 1:] - reference[:, 1:])
    maximum = float(np.max(difference / (atol + rtol * np.abs(reference[:, 1:]))))
    return {"passed": maximum <= 1.0, "max_scaled_error": maximum,
            "max_absolute_error_native_units": float(np.max(difference)),
            "relative_tolerance": rtol, "absolute_tolerance_native_units": atol}
