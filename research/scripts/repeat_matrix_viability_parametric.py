"""Fit three published two-drug surfaces to observed neighbors and monotherapies."""

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np

NAMES = [
    "published_surface/" + label for label in ("musyc", "braid", "zimmer", "median")
]


def grid(x):
    """The central undelivered pair is position (2,2) after adding the two zero axes."""
    if x.shape != (20,) or not np.isfinite(x).all():
        raise ValueError("Invalid masked viability input")
    a, b = x[14:17], x[17:20]
    if min(a.min(), b.min()) <= 0 or np.any(np.diff(a) <= 0) or np.any(np.diff(b) <= 0):
        raise ValueError("Expected three ordered positive concentrations on each axis")
    aa, bb = np.meshgrid(np.r_[0, a / a[1]], np.r_[0, b / b[1]], indexing="ij")
    y = np.empty((4, 4))
    y[0, 0] = 1
    y[1:, 0] = x[8:11] / 100
    y[0, 1:] = x[11:14] / 100
    known = (aa != 1) | (bb != 1)
    y[1:, 1:][known[1:, 1:]] = x[:8] / 100
    return aa[known], bb[known], y[known]


def predict(x):
    from synergy.combination import BRAID, MuSyC, Zimmer

    a, b, y = grid(x)
    limits = {
        "h_bounds": (0.05, 20),
        "C1_bounds": (a[a > 0].min() / 100, 100 * a.max()),
        "C2_bounds": (b[b > 0].min() / 100, 100 * b.max()),
    }
    configs = [
        (MuSyC, {"fit_gamma": False, "E_bounds": (-1, 2), "alpha_bounds": (0.01, 100)}),
        (BRAID, {"mode": "kappa", "E_bounds": (-1, 2), "kappa_bounds": (-1.99, 100)}),
        (Zimmer, {"a12_bounds": (-10, 10), "a21_bounds": (-10, 10)}),
    ]
    corners = np.clip([1, x[10] / 100, x[13] / 100, x[7] / 100], -0.999, 1.999)
    starts = [
        [*corners, 1, 1, 1, 1, 1, 1],
        [*corners, 1, 1, 1, 1, 0],
        [1, 1, 1, 1, 0, 0],
    ]
    forecast = np.full(4, np.nan)
    converged = []
    for i, ((cls, parameters), neutral) in enumerate(zip(configs, starts)):
        fits = []
        attempts = []
        for initial in (None, neutral):
            model = cls(**parameters, **limits)
            try:
                # The upstream package emits numerical warnings when a candidate lies
                # outside a differentiable branch. Verify the actual accepted fit.
                with warnings.catch_warnings(), np.errstate(all="ignore"):
                    warnings.simplefilter("ignore")
                    model.fit(a, b, y, p0=initial, max_nfev=600)
                    if not model.is_converged:
                        raise ValueError("fit did not converge")
                    rss = float(np.sum((y - model.E(a, b)) ** 2))
                    center = float(model.E(np.array([1.0]), np.array([1.0]))[0])
                if not np.isfinite([rss, center]).all():
                    raise ValueError("nonfinite solution")
                attempts.append("ok")
                fits.append((rss, center))
            except (
                ArithmeticError,
                ValueError,
                TypeError,
                RuntimeError,
                np.linalg.LinAlgError,
            ) as err:
                attempts.append(str(err)[:160])
        if fits:
            forecast[i] = 100 * min(fits, key=lambda entry: entry[0])[1]
        converged.append(attempts)
    if np.isfinite(forecast[:3]).any():
        forecast[3] = np.nanmedian(forecast[:3])
    return forecast, converged


def run(root, site, limit, stream=False):
    with np.load(root / f"{site}_inputs.npz") as inputs:
        if np.any(np.isfinite(inputs["y"][~inputs["anchor"]])):
            raise ValueError("Disclosed target in blinded input")
        ids = inputs["ids"][~inputs["anchor"]]
        anchors = inputs["ids"][inputs["anchor"]]
        x = inputs["x"][~inputs["anchor"]]
    tasks = root / "parametric" / site
    if not stream:
        tasks.mkdir(parents=True, exist_ok=True)
        for part in sorted((root / "parametric").glob(f"{site}_*.jsonl")):
            for text in part.read_text().splitlines():
                row = json.loads(text)
                j = row.pop("number")
                if ids[j] != row["id"]:
                    raise ValueError(f"Different physical query in {part.name}")
                path = tasks / f"{j:04d}.json"
                if path.exists() and json.loads(path.read_text()) != row:
                    raise ValueError("Conflicting distributed predictions")
                if not path.exists():
                    path.write_text(json.dumps(row, allow_nan=False) + "\n")
    lo, hi = (0, len(ids)) if not limit else limit
    if not 0 <= lo < hi <= len(ids):
        raise ValueError("Invalid work range")
    for j in range(lo, hi):
        path = tasks / f"{j:04d}.json"
        if not stream and path.exists():
            continue
        forecast, attempts = predict(x[j])
        payload = {
            "id": str(ids[j]),
            "forecasts": [float(v) if np.isfinite(v) else None for v in forecast],
            "starts": attempts,
        }
        if stream:
            print(json.dumps({"number": j, **payload}, allow_nan=False), flush=True)
            continue
        interim = path.with_suffix(".partial")
        interim.write_text(json.dumps(payload, allow_nan=False) + "\n")
        interim.rename(path)
    if limit or stream:
        return
    rows = [json.loads((tasks / f"{j:04d}.json").read_text()) for j in range(len(ids))]
    if [r["id"] for r in rows] != ids.tolist():
        raise ValueError("Physical order differs")
    v = np.array([r["forecasts"] for r in rows], dtype=float)
    out = root / "banks" / f"{site}_parametric.npz"
    out.parent.mkdir(exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    np.savez_compressed(out, ids=ids, anchors=anchors, names=np.array(NAMES), values=v)
    receipt = {
        "site": site,
        "forecast_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "issued": len(ids),
        "paired_complete": int(np.isfinite(v).all(1).sum()),
        "finite": {n: int(np.isfinite(v[:, i]).sum()) for i, n in enumerate(NAMES)},
        "models_used_in_median": dict(
            zip(
                *[
                    q.tolist()
                    for q in np.unique(np.isfinite(v[:, :3]).sum(1), return_counts=True)
                ]
            )
        ),
    }
    (root / "parametric" / f"{site}_coverage.json").write_text(
        json.dumps(receipt, indent=2) + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("site", choices=("Sanger", "Helsinki"))
    cli.add_argument(
        "--range", nargs=2, type=int, dest="limits", metavar=("FIRST", "STOP")
    )
    cli.add_argument(
        "--stream",
        action="store_true",
        help="Write indexed forecasts to standard output on a remote worker",
    )
    args = cli.parse_args()
    run(args.root, args.site, args.limits, args.stream)
