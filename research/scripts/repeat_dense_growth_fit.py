"""Form exact five-clock model packets from historical and future-free receiving cohorts."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from repeat_dense_growth import (
    CLOCKS,
    GROUP,
    feature_packet,
    grouped_counts,
    historical_institution,
    identifiers,
    short_features,
    trajectories,
)

FOLDS = {
    "harvard": "Harvard",
    "boston_dose": "Boston dose objects",
    "boston_repeat": "Boston repeat objects",
    "dusseldorf": "Düsseldorf",
    "penn": "Penn",
    "nyman": "Nyman",
    "burnette": "Vanderbilt-Burnette",
    "london": "London-PARP",
    "cote": "CoteAzur-DDR",
}
RECEIVERS = ("burnette", "london", "cote")


def read_csv(path):
    return pd.read_csv(
        path,
        dtype={k: str for k in ("plate", "well", "acquisition", "line", "state")},
        float_precision="round_trip",
    )


def assemble(root, source):
    historical = read_csv(root / "development/historical_physical.csv.gz")
    permitted = {
        "Harvard",
        "Boston dose objects",
        "Boston repeat objects",
        "Düsseldorf",
        "Penn",
        "Nyman",
    }
    if set(historical.site) != permitted:
        raise ValueError("Unexpected historical laboratory")
    historical["state"] = ""
    early = read_csv(source / "early_physical.csv")
    if any("72" in name for name in early):
        raise ValueError("Late receiving label was projected")
    early = early[early.eligible.eq(1)].copy()
    early["state"] = early.state.fillna("")
    roster = read_csv(source / "target_groups.csv")
    roster["state"] = roster.state.fillna("")
    all_groups = []
    all_native = []
    for site, physical in pd.concat([historical, early], ignore_index=True).groupby(
        "site"
    ):
        g = grouped_counts(physical[GROUP + ["well", "acquisition", *CLOCKS]])
        if site in permitted:
            truth = physical.groupby(GROUP, as_index=False)["count72"].mean()
            g = g.merge(truth, on=GROUP, validate="one_to_one")
            g["group_id"] = identifiers(g)
            g["role"] = np.where(g.dose.gt(0), "primary", "control")
        else:
            reg = roster[roster.site.eq(site)]
            g = g.merge(
                reg[GROUP + ["group_id", "role", "physical_members"]],
                on=GROUP,
                validate="one_to_one",
            )
            if len(g) != len(reg) or not np.array_equal(
                g.physical_wells, g.physical_members
            ):
                raise ValueError("Receiving member and group counts differ from source")
            check = reg.set_index("group_id").loc[g.group_id, CLOCKS]
            if not np.allclose(g[CLOCKS], check, rtol=1e-14, atol=1e-10):
                raise ValueError("Source aggregate differs")
            g["count72"] = np.nan
        g["institution"] = historical_institution(site)
        g["is_history"] = site in permitted
        rules, detail = trajectories(g)
        g["kinetic"] = rules["kinetic/shared_capacity_transient_peer"]
        native = pd.DataFrame(rules)
        native["group_id"] = g.group_id.to_numpy(str)
        xt = feature_packet(g, rules)
        for i, col in enumerate(xt.T):
            g[f"f{i}"] = col
        all_groups.append(g)
        all_native.append(native)
        (
            root
            / "development"
            / (
                next(key for key, val in FOLDS.items() if val == site)
                + "_capacity.json"
            )
        ).write_text(json.dumps(detail, indent=2, ensure_ascii=False) + "\n")
    groups = pd.concat(all_groups, ignore_index=True)
    if groups.group_id.duplicated().any():
        raise ValueError("Duplicated historical or receiving group")
    groups.to_csv(
        root / "development/groups.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    pd.concat(all_native).to_csv(
        root / "development/numerical.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    return groups


def save_parts(path, ids, models):
    names = sorted(models)
    values = np.column_stack([models[n] for n in names])
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite complete forecast")
    np.savez_compressed(
        path, ids=np.asarray(ids, dtype=str), names=np.asarray(names), values=values
    )


def packet(root, fold, receiving_site=None):
    g = read_csv(root / "development/groups.csv.gz").fillna({"state": ""})
    subject = FOLDS[fold] if receiving_site is None else receiving_site
    test = g[g.site.eq(subject)].copy()
    train = g[g.is_history & g.institution.ne(historical_institution(subject))].copy()
    if test.empty or train.empty:
        raise ValueError("Missing complete-institution split")
    if (receiving_site is not None or fold in RECEIVERS) and test.count72.notna().any():
        raise ValueError("Receiving outcome present")
    pred = pd.read_csv(
        root / "development/numerical.csv.gz", float_precision="round_trip"
    ).set_index("group_id")
    rules = {name: pred.loc[test.group_id, name].to_numpy() for name in pred}
    ids = test.group_id.to_numpy(str)
    feature_names = sorted(
        (c for c in g if c.startswith("f") and c[1:].isdigit()),
        key=lambda c: int(c[1:]),
    )
    a = train[feature_names].to_numpy()
    q = test[feature_names].to_numpy()
    y = np.log2((train.count72.to_numpy() + 1) / (train.count48.to_numpy() + 1))
    prior = train.kinetic.to_numpy()
    qprior = test.kinetic.to_numpy()
    # Augment only the local landmark family using transitions whose endpoint is already visible.
    local = test[CLOCKS].to_numpy()
    localx = short_features(local[:, :3], test)
    localy = np.log2((local[:, 4] + 1) / (local[:, 2] + 1))
    hist_short = []
    measured_short = []
    for _, s in train.groupby("site", sort=False):
        c = s[CLOCKS].to_numpy()
        hist_short.append(short_features(c[:, -3:], s))
        measured_short.append(
            np.log2((s.count72.to_numpy() + 1) / (s.count48.to_numpy() + 1))
        )
    hx = np.concatenate(hist_short)
    hy = np.concatenate(measured_short)
    query = short_features(local[:, -3:], test)
    for variant, xa, ya, xq, base, targetbase in [
        ("full", a, y, q, prior, qprior),
        (
            "landmark",
            np.vstack([hx, localx]),
            np.r_[hy, localy],
            query,
            np.r_[hx[:, 0] + hx[:, 1], localx[:, 0] + localx[:, 1]],
            query[:, 0] + query[:, 1],
        ),
    ]:
        name = f"{fold}_{variant}"
        np.savez_compressed(
            root / "features" / (name + ".npz"),
            train_X=xa,
            train_y=ya,
            test_X=xq,
            source_row=ids,
            train_prior=base,
            test_prior=targetbase,
        )
    # A local transition ridge and nearest-history regressors are genuine comparators before capacity correction.
    from sklearn.linear_model import Ridge
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.preprocessing import StandardScaler

    for where, xx, yy in (
        ("local", localx, localy),
        ("history", hx, hy),
        ("both", np.vstack([hx, localx]), np.r_[hy, localy]),
    ):
        sc = StandardScaler().fit(xx)
        xp = sc.transform(xx)
        xq = sc.transform(query)
        for alpha in (1.0, 10.0, 100.0):
            for target, b1, b2 in (
                ("direct", 0, 0),
                ("residual", xx[:, 0] + xx[:, 1], query[:, 0] + query[:, 1]),
            ):
                name = f"landmark/{where}/ridge_{alpha}/{target}"
                rules[name] = b2 + Ridge(alpha=alpha).fit(xp, yy - b1).predict(xq)
        for n in (3, 15, 51):
            rules[f"landmark/{where}/neighbors_{n}"] = (
                KNeighborsRegressor(n_neighbors=min(n, len(xx)), weights="distance")
                .fit(xp, yy)
                .predict(xq)
            )
    rules["kinetic/adapted_landmark"] = (
        qprior + rules["landmark/both/ridge_10.0/residual"]
    ) / 2
    rules["kinetic/without_local_transition"] = (
        qprior + rules["landmark/history/ridge_10.0/residual"]
    ) / 2
    rules["kinetic/without_earlier_labs"] = (
        qprior + rules["landmark/local/ridge_10.0/residual"]
    ) / 2
    save_parts(root / "parts" / (fold + "_native.npz"), ids, rules)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    cli.add_argument("action", choices=("assemble", "packet"))
    cli.add_argument("--source", type=Path)
    cli.add_argument("--fold", choices=FOLDS)
    args = cli.parse_args()
    if args.action == "assemble":
        assemble(args.stage, args.source)
    else:
        packet(args.stage, args.fold)
