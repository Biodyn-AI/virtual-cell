"""Rescue numerical failures of three sealed pharmacology surfaces on identical observed wells."""

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
from repeat_matrix_viability_parametric import NAMES, grid
from scipy.optimize import least_squares


def braid_response(model, a, b, theta):
    """The paper constrains each single-agent shift between zero and the joint shift."""
    e0, e3, f1, f2 = theta[:4]
    delta = e3 - e0
    if abs(delta) < 1e-12:
        return np.full_like(a, e0)
    h1, h2, c1, c2 = np.exp(theta[4:8])
    return model._model(
        a, b, e0, e0 + f1 * delta, e0 + f2 * delta, e3, h1, h2, c1, c2, theta[-1], 1.0
    )


def fit_missing(index, x):
    from synergy.combination import BRAID, MuSyC, Zimmer

    a, b, y = grid(x)
    limits = {
        "h_bounds": (0.05, 20),
        "C1_bounds": (a[a > 0].min() / 100, 100 * a.max()),
        "C2_bounds": (b[b > 0].min() / 100, 100 * b.max()),
    }
    fits = []
    attempts = []
    for start in range(2):
        try:
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if index == 1:
                    model = BRAID()
                    e3 = np.clip(
                        min(0.8, y.min()) if start == 0 else max(1.2, y.max()),
                        -0.999,
                        1.999,
                    )
                    f = np.clip((x[[10, 13]] / 100 - 1) / (e3 - 1), 0.01, 0.99)
                    init = [1, e3, *f, 0, 0, 0, 0, 0]
                    lc = [
                        np.log(limits[k])
                        for k in ("h_bounds", "h_bounds", "C1_bounds", "C2_bounds")
                    ]
                    lower = [-1, -1, 1e-6, 1e-6, *[l[0] for l in lc], -1.99]
                    upper = [2, 2, 1, 1, *[l[1] for l in lc], 100]
                    opt = least_squares(
                        lambda theta, model=model: braid_response(model, a, b, theta) - y,
                        init,
                        bounds=(lower, upper),
                        max_nfev=4000,
                    )
                    if not opt.success:
                        raise ValueError(opt.message)
                    rss = float(2 * opt.cost)
                    center = float(
                        braid_response(model, np.ones(1), np.ones(1), opt.x)[0]
                    )
                else:
                    slope = (0.5, 1.5)[start]
                    if index == 0:
                        model = MuSyC(
                            fit_gamma=False,
                            E_bounds=(-1, 2),
                            alpha_bounds=(0.01, 100),
                            **limits,
                        )
                        corners = np.clip(
                            [1, x[10] / 100, x[13] / 100, x[7] / 100], -0.999, 1.999
                        )
                        initial = [*corners, slope, slope, 1, 1, 1, 1]
                    else:
                        model = Zimmer(
                            a12_bounds=(-0.99, 10), a21_bounds=(-0.99, 10), **limits
                        )
                        initial = [slope, slope, 1, 1, 0, 0]
                    model.fit(a, b, y, p0=initial, max_nfev=4000, use_jacobian=False)
                    if not model.is_converged:
                        raise ValueError("not converged")
                    rss = float(np.sum((y - model.E(a, b)) ** 2))
                    center = float(model.E(np.ones(1), np.ones(1))[0])
                if not np.isfinite([rss, center]).all():
                    raise ValueError("nonfinite solution")
                fits.append((rss, center))
                attempts.append("ok")
        except (
            ArithmeticError,
            ValueError,
            TypeError,
            RuntimeError,
            np.linalg.LinAlgError,
        ) as err:
            attempts.append(str(err)[:160])
    return (
        100 * min(fits, key=lambda entry: entry[0])[1] if fits else np.nan
    ), attempts


def rescue(x, original):
    forecast = original.copy()
    status = []
    for i in range(3):
        if np.isfinite(forecast[i]):
            status.append("retained")
        else:
            forecast[i], record = fit_missing(i, x)
            status.append(record)
    if np.isfinite(forecast[:3]).any():
        forecast[3] = np.nanmedian(forecast[:3])
    return forecast, status


def run(root, site, limits):
    initial = root / "banks" / f"{site}_parametric.npz"
    with np.load(initial) as f, np.load(root / f"{site}_inputs.npz") as z:
        ids, anchors = f["ids"], f["anchors"]
        old = f["values"]
        if (
            f["names"].tolist() != NAMES
            or not np.array_equal(ids, z["ids"][~z["anchor"]])
            or not np.array_equal(anchors, z["ids"][z["anchor"]])
            or np.isfinite(z["y"][~z["anchor"]]).any()
        ):
            raise ValueError("Different receiving cohort or disclosed response")
        x = z["x"][~z["anchor"]]
    if limits:
        lo, hi = limits
        if not 0 <= lo < hi <= len(ids):
            raise ValueError("Invalid range")
        for j in range(lo, hi):
            pred, status = rescue(x[j], old[j])
            print(
                json.dumps(
                    {
                        "number": j,
                        "id": str(ids[j]),
                        "forecasts": [
                            float(v) if np.isfinite(v) else None for v in pred
                        ],
                        "starts": status,
                    },
                    allow_nan=False,
                ),
                flush=True,
            )
        return
    folder = root / "parametric/rescue"
    rows = [
        json.loads(line)
        for part in sorted(folder.glob(site + "_*.jsonl"))
        for line in part.read_text().splitlines()
    ]
    rows.sort(key=lambda r: r["number"])
    if [r["number"] for r in rows] != list(range(len(ids))) or [
        r["id"] for r in rows
    ] != ids.tolist():
        raise ValueError("Invalid streamed forecast roster")
    v = np.array([row["forecasts"] for row in rows], dtype=float)
    had = np.isfinite(old[:, :3])
    if not np.array_equal(v[:, :3][had], old[:, :3][had]):
        raise ValueError("Changed original converged forecast")
    names = [n.replace("published_surface", "published_rescue") for n in NAMES]
    out = root / "banks" / f"{site}_parametric_rescue.npz"
    if out.exists():
        raise FileExistsError(out)
    np.savez_compressed(out, ids=ids, anchors=anchors, names=np.array(names), values=v)
    receipt = {
        "site": site,
        "issued": len(ids),
        "base_sha256": hashlib.sha256(initial.read_bytes()).hexdigest(),
        "forecast_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "base_finite_retained_exactly": int(had.sum()),
        "base_complete": int(had.all(1).sum()),
        "rescue_complete": int(np.isfinite(v).all(1).sum()),
        "finite": {n: int(np.isfinite(v[:, i]).sum()) for i, n in enumerate(names)},
    }
    (folder / f"{site}_coverage.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("site", choices=("Sanger", "Helsinki"))
    cli.add_argument(
        "--range", nargs=2, type=int, dest="limits", metavar=("FIRST", "STOP")
    )
    args = cli.parse_args()
    run(args.root, args.site, args.limits)
