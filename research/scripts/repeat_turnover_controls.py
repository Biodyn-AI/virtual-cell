"""Issue independently specified kinetic and statistical protein-turnover forecasts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

WEIGHTS = "0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def number(label):
    return int.from_bytes(
        hashlib.sha256(("turnover-reference-1/" + str(label)).encode()).digest()[:8],
        "big",
    )


def holdout_groups(groups):
    return np.array([number("fold/" + v) % 5 for v in groups])


def ranks(x):
    out = np.full(len(x), 0.5)
    valid = np.isfinite(x)
    out[valid] = (rankdata(x[valid]) - 0.5) / max(valid.sum(), 1)
    return out


def phase_design(early, rsd, early_ref, late_ref):
    if not np.isfinite(early).all():
        raise ValueError("A forecast has no observed early fraction")
    has = np.isfinite(early_ref) & np.isfinite(late_ref)
    return np.c_[
        np.clip(early, 0, 1),
        ranks(rsd),
        np.where(has, early_ref, 0),
        np.where(has, late_ref, 0),
        early**4,
        has.astype(float),
    ]


def donor_training(donor):
    early, late = donor["early"], donor["late"]
    selected, which = [], []
    for i, g in enumerate(donor["gene"]):
        ok = np.flatnonzero(np.isfinite(early[i]) & np.isfinite(late[i]))
        if len(ok):
            selected.append(i)
            which.append(ok[number("culture/" + g) % len(ok)])
    i, j = np.array(selected), np.array(which)
    ey, ly = early[i].copy(), late[i].copy()
    ey[np.arange(len(i)), j] = np.nan
    ly[np.arange(len(i)), j] = np.nan
    er = np.nanmedian(ey, 1)
    lr = np.nanmedian(ly, 1)
    reliability = np.nanstd(ey, 1) / np.maximum(er, 0.01)
    masked = np.array([number("mask/" + g) % 5 == 0 for g in donor["gene"][i]])
    er[masked] = np.nan
    return phase_design(early[i, j], reliability, er, lr), late[i, j], j


def early_design(panel, donor):
    if len(set(donor["gene"])) != len(donor["gene"]):
        raise ValueError("Historical symbols must be unambiguous")
    if not np.isfinite(panel["early"]).any(1).all():
        raise ValueError("A forecast has no observed early fraction")
    lookup = {g: i for i, g in enumerate(donor["gene"]) if g}
    ix = np.array([lookup.get(str(g), -1) for g in panel["gene"]])
    re = np.where(ix >= 0, np.nanmedian(donor["early"], 1)[np.maximum(0, ix)], np.nan)
    rl = np.where(ix >= 0, np.nanmedian(donor["late"], 1)[np.maximum(0, ix)], np.nan)
    return phase_design(np.nanmedian(panel["early"], 1), panel["early_rsd"], re, rl)


def beta_mixture(early, precision):
    return np.prod([(precision * early + j) / (precision + j) for j in range(4)], 0)


def offset(early, background):
    relative = np.maximum((early - background) / (1 - background), 0)
    return np.minimum(early, background + (1 - background) * relative**4)


def local_curves(early, late, query):
    def choose(grid, curve):
        return min(grid, key=lambda v: np.mean(abs(curve(early, v) - late)))

    exponent = choose(np.geomspace(0.5, 10, 101), np.power)
    bg = choose(np.linspace(0, 0.35, 71), offset)
    prec = choose(np.geomspace(0.1, 1e4, 81), beta_mixture)
    return {
        "fitted_power": query**exponent,
        "fitted_asymptote": offset(query, bg),
        "fitted_mixture": beta_mixture(query, prec),
        "isotonic": IsotonicRegression(out_of_bounds="clip")
        .fit(early, late)
        .predict(query),
        "median": np.full(len(query), np.median(late)),
    }


def estimators(x, y, query):
    methods = {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=15)),
        "forest": ExtraTreesRegressor(
            n_estimators=144,
            min_samples_leaf=8,
            max_features=1.0,
            random_state=20261207,
            n_jobs=2,
        ),
        "boost": HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=150,
            max_leaf_nodes=15,
            min_samples_leaf=18,
            l2_regularization=1.0,
            random_state=20261207,
        ),
    }
    return {
        name: np.clip(model.fit(x, y).predict(query), 0, 1)
        for name, model in methods.items()
    }


def primary(x, y, q, raw):
    p = q[:, 0]
    pe = x[:, 0]
    observed = np.isfinite(raw)
    se = np.nanvar(raw, 1) / np.maximum(observed.sum(1), 1)
    with_rep = observed.sum(1) > 1
    default = np.median(se[with_rep]) if with_rep.any() else (0.035) ** 2
    se = np.where(with_rep, se, default)
    prior_var = max(np.var(p) - np.mean(se), 0.001)
    shrunk = (p * prior_var + np.median(p) * se) / (prior_var + se)
    he = np.where(q[:, -1].astype(bool), q[:, 2], np.median(pe))
    hl = np.where(q[:, -1].astype(bool), q[:, 3], np.median(y))
    ordered = np.quantile(pe, ranks(p))
    ans = {
        "exponential": p**4,
        "early_hazard_shrink": shrunk**4,
        "mixture_8": beta_mixture(p, 8),
        "recycling_05": offset(p, 0.05),
        "donor_absolute": np.sqrt(hl),
        "donor_absolute_diluted": 0.5 * np.sqrt(hl),
        "donor_increment_diluted": p
        * np.sqrt(hl / np.maximum(he, 0.02))
        * 2 ** (-18 / 24),
        "historical_rank_map": local_curves(pe, y, ordered)["isotonic"],
    }
    ans.update({"neuron_" + k: v for k, v in local_curves(pe, y, p).items()})
    ans.update({"neuron_" + k: v for k, v in estimators(x, y, q).items()})
    return {k: np.clip(v, 0, 1) for k, v in ans.items()}


def tabicl(x, y, q, groups, weights, device):
    from repeat_tabicl_regression import tabicl_predict

    if digest(weights) != WEIGHTS:
        raise ValueError("Unexpected published TabICL checkpoint")
    context = sorted(
        range(len(x)), key=lambda i: (number("context/" + str(groups[i])), i)
    )[:1536]
    z = tabicl_predict(
        x[context], y[context], q, weights, device, n_estimators=8, query_batch_size=256
    )
    return z


def shrink_blend(oof, observed):
    m = oof.shape[1]
    uniform = np.full(m, 1 / m)

    def loss(w):
        return (
            np.mean(np.sqrt((oof @ w - observed) ** 2 + 1e-8))
            + 0.001 * np.square(w - uniform).sum()
        )

    fit = minimize(
        loss,
        uniform,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * m,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
        options={"maxiter": 500, "ftol": 1e-10},
    )
    if not fit.success:
        raise ValueError("Failed to fit the frozen convex ensemble")
    return 0.9 * fit.x + 0.1 * uniform


def numeric_bank(hist_x, hist_y, local_x, p, local_y=None):
    pre = primary(hist_x, hist_y, local_x, p["early"])
    anchor = p["anchor"].astype(bool)
    if local_y is None:
        return {k: v[~anchor] for k, v in pre.items()}
    ok = anchor & np.isfinite(local_y).any(1)
    y = np.nanmedian(local_y[ok], 1)
    folds = holdout_groups(p["group"][ok])

    def local(a, b):
        options = {k: v[b] for k, v in pre.items()}
        xx = local_x[a]
        yy = np.nanmedian(local_y[a], 1)
        options.update(
            {
                "local_" + k: v
                for k, v in local_curves(xx[:, 0], yy, local_x[b, 0]).items()
            }
        )
        options.update(
            {"local_" + k: v for k, v in estimators(xx, yy, local_x[b]).items()}
        )
        return options

    bank = local(ok, ~anchor)
    comb_names = list(bank)
    cv = np.full((ok.sum(), len(comb_names)), np.nan)
    for fold in np.unique(folds):
        held = np.flatnonzero(ok)[folds == fold]
        train = np.flatnonzero(ok)[folds != fold]
        fits = local(train, held)
        cv[folds == fold] = np.column_stack([fits[k] for k in comb_names])
    w = shrink_blend(cv, y)
    bank["local_oof_blend"] = np.column_stack([bank[n] for n in comb_names]) @ w
    return bank


def run(root, site, budget, weights, device, numeric_only=False, numeric=None):
    folder = root / "controls"
    folder.mkdir(exist_ok=True)
    source = root / "neurons.npz"
    if budget == "secondary":
        for key in ("dalian", "munich"):
            receipt = json.loads((folder / f"{key}_primary.sha256.json").read_text())
            if digest(folder / f"{key}_primary.npz") != receipt["forecast"]:
                raise ValueError(
                    "Both primary forecasts must be sealed before local calibration"
                )
        data_file = root / f"{site}_local.npz"
    else:
        data_file = root / f"{site}_blind.npz"
    with np.load(source) as donor, np.load(data_file) as panel:
        h = {k: donor[k] for k in ("gene", "early", "late")}
        keys = ["ids", "gene", "group", "anchor", "early", "early_rsd"]
        p = {k: panel[k] for k in keys}
        if budget == "primary" and any(k.startswith("late") for k in panel):
            raise ValueError(
                "A primary archive contains a local late measurement field"
            )
        grouped = p["group"]
        anchor = p["anchor"].astype(bool)
        if set(grouped[anchor]) & set(grouped[~anchor]):
            raise ValueError("A local group straddles the forecast split")
        hist_x, hist_y, _ = donor_training(h)
        hgroups = h["gene"][np.isfinite(h["early"] * h["late"]).any(1)]
        local_x = early_design(p, h)
        local_y = panel["late_cal"] if budget == "secondary" else None
        if local_y is not None and np.isfinite(local_y[~anchor]).any():
            raise ValueError("Held 24-hour fractions in local training archive")
        ok = (
            anchor & np.isfinite(local_y).any(1)
            if local_y is not None
            else np.zeros(len(anchor), dtype=bool)
        )
        train_ids = p["ids"][ok]
        if numeric is None:
            bank = numeric_bank(hist_x, hist_y, local_x, p, local_y)
        else:
            with np.load(numeric) as computed:
                if not np.array_equal(
                    computed["ids"], p["ids"][~anchor]
                ) or not np.array_equal(computed["anchors"], train_ids):
                    raise ValueError("Remote numerical inputs differ")
                if str(computed["input_sha"]) != digest(data_file) or str(
                    computed["donor_sha"]
                ) != digest(source):
                    raise ValueError("Remote numeric data changed")
                bank = {
                    name: computed["values"][:, j]
                    for j, name in enumerate(computed["names"])
                }
        if not numeric_only and budget == "primary":
            pub = tabicl(hist_x, hist_y, local_x[~anchor], hgroups, weights, device)
            bank.update({"neuron_tabicl_" + k: v for k, v in pub.items()})
        elif not numeric_only:
            y = np.nanmedian(local_y[ok], 1)
            x = local_x[ok]
            query = local_x[~anchor]
            for typ in ("direct", "residual"):
                baseline = x[:, 0] ** 4 if typ == "residual" else 0
                qb = query[:, 0] ** 4 if typ == "residual" else 0
                pub = tabicl(x, y - baseline, query, grouped[ok], weights, device)
                bank.update(
                    {
                        f"local_{typ}_tabicl_{k}": np.clip(v + qb, 0, 1)
                        for k, v in pub.items()
                    }
                )
            bank["calibrated_foundation_blend"] = (
                bank["local_oof_blend"]
                + bank["local_direct_tabicl_median"]
                + bank["local_residual_tabicl_median"]
            ) / 3
            # Retain exactly the previously issued historical foundation rules in the locally calibrated bank.
            with np.load(folder / f"{site}_primary.npz") as original:
                if not np.array_equal(original["ids"], p["ids"][~anchor]):
                    raise ValueError("Local and primary query axes differ")
                for j, n in enumerate(original["names"]):
                    if n not in bank:
                        bank[n] = original["values"][:, j]
    result = np.clip(np.column_stack(list(bank.values())), 0, 1)
    if not np.isfinite(result).all():
        raise ValueError("Invalid old-label fraction")
    suffix = "_numeric" if numeric_only else ""
    target = folder / f"{site}_{budget}{suffix}.npz"
    with target.with_suffix(".partial").open("wb") as stream:
        np.savez_compressed(
            stream,
            ids=p["ids"][~anchor],
            anchors=train_ids,
            names=np.array(list(bank)),
            values=result,
            input_sha=digest(data_file),
            donor_sha=digest(source),
        )
    target.with_suffix(".partial").replace(target)
    receipt = {
        "forecast": digest(target),
        "input": digest(data_file),
        "donor": digest(source),
        "code": digest(Path(__file__)),
        "checkpoint": WEIGHTS,
    }
    (folder / f"{site}_{budget}{suffix}.sha256.json").write_text(
        json.dumps(receipt, indent=2) + "\n"
    )
    print(site, budget, result.shape, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("site", choices=("dalian", "munich"))
    p.add_argument("budget", choices=("primary", "secondary"))
    p.add_argument("--weights", type=Path)
    p.add_argument("--numeric", type=Path)
    p.add_argument("--numeric-only", action="store_true")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    run(a.root, a.site, a.budget, a.weights, a.device, a.numeric_only, a.numeric)
