"""Score visible loss and independent fluorescent death adjustments on held acquisitions."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

from decline_balance_model import interpolate_dose, matched_treated, prefix_rate
from decline_balance_source import GATE_SHA, OPERATORS, operator_data, paclitaxel_dye, read_march
from hms48_source_transfer import match_dose
from lineage_clock import load, save
from rb_growth_gate_score import LIVE, balanced, prefix_gain, bracket
from rb_independent_division import digest

HORIZONS = (39.5, 41, 43.25, 45.5, 48)
LN2 = np.log(2.0)


def interval(plates, end):
    def values(h):
        return np.mean([[bracket(t, x[:, j], h) for j in range(5)] for _, t, x in plates], axis=0)

    x, y = values(24.0), values(end)
    if np.any(x[:3] <= 0) or np.any(y[:3] <= 0):
        raise ValueError("Primary interval requires positive treated, control and normalized counts")
    r = np.log2(y[:3] / x[:3])
    sens = [float(np.log2(b / a)) if min(a, b) > 0 else None for a, b in zip(x[3:], y[3:])]
    return dict(
        treated=float(r[0]),
        control=float(r[1]),
        relative=float(r[2]),
        ratio_weighting_difference=float(r[2] - r[0] + r[1]),
        low=sens[0],
        high=sens[1],
        t0=float(x[0]),
        t1=float(y[0]),
        c0=float(x[1]),
        c1=float(y[1]),
        prefix=mean(prefix_gain(t, v[:, 2], end) for _, t, v in plates),
        prefix_absolute=mean(prefix_rate(t, v[:, 0]) for _, t, v in plates),
    )


def at_dose(profile, drug, dose):
    donors = sorted((c, r) for (d, c), r in profile.items() if d == drug)
    if not donors:
        return None
    v = [interpolate_dose([(c, r[j]) for c, r in donors], dose) for j in range(len(donors[0][1]))]
    return None if any(x is None for x in v) else np.array(v)


def mean_donors(profiles, drug, dose):
    v = [at_dose(p, drug, dose) for p in profiles]
    return None if any(x is None for x in v) else np.mean(v, axis=0)


def score_prospect(raw, frozen):
    live = {str(a + 18901): read_march(raw, a) for a in LIVE}
    source = {k: operator_data(raw, k) for k in OPERATORS}
    dye = paclitaxel_dye(raw)
    f0 = frozen["vehicle"]["fractions"]["pRB"][1]
    rate = frozen["hourly_rate"]
    subsets = {}
    for end in HORIZONS:
        h = end - 24
        rows = []
        for fixed in frozen["records"]:
            drug, dose = fixed["drug"], fixed["dose"]
            cond = {k: match_dose((drug, dose), v) for k, v in live.items()}
            if not all(cond.values()):
                continue
            measured = {k: interval(live[k][c], end) for k, c in cond.items()}
            f = fixed["fractions"]["pRB"][1]
            growth = 1 + f * np.expm1(rate * h)
            typical = 1 + f0 * np.expm1(rate * h)
            molecular = np.log2(growth / typical)
            other = mean_donors([v[0] for v in source.values()], drug, dose)
            for k, v in measured.items():
                peer = [o for j, o in measured.items() if j != k]
                peer_control = mean(o["control"] for o in peer)
                cfold = 2**peer_control
                raw_control = np.log2(growth) - peer_control
                adjusted = np.log2(matched_treated(f, f0, cfold)) - peer_control
                prefix_growth = np.log1p(f * np.expm1(rate * 12)) / 12
                residual = max(0.0, prefix_growth - v["prefix_absolute"])
                peers = mean(o["relative"] for o in peer)
                p = dict(
                    unchanged=0.0,
                    pRB=molecular,
                    prefix=v["prefix"],
                    peers=peers,
                    corrected_control=raw_control,
                    matched_expansion=adjusted,
                    prefix_loss=raw_control - residual * h / LN2,
                    negative_prefix=raw_control + min(0.0, v["prefix_absolute"]) * h / LN2,
                    prefix_control=v["prefix_absolute"] * h / LN2 - peer_control,
                )
                if other is not None:
                    kd, surv, net = other[:3]
                    p.update(
                        pRB_minus_dye=molecular - kd * h / LN2,
                        corrected_control_minus_dye=raw_control - kd * h / LN2,
                        matched_expansion_minus_dye=adjusted - kd * h / LN2,
                        endpoint_viability=raw_control + surv * h / LN2,
                        donor_net=net * h / LN2,
                    )
                if drug == "Paclitaxel":
                    for imaging, g in dye.items():
                        effects = [interpolate_dose([(c, r[j]) for c, r in g.items()], dose) for j in (2, 3)]
                        if all(e is not None for e in effects):
                            p[imaging + "_24h_survival"] = raw_control + effects[0] * h / LN2
                            p[imaging + "_24h_net"] = effects[1] * h / LN2
                rows.append(
                    dict(
                        drug=drug,
                        dose=dose,
                        screen=k,
                        predictions={m: float(x) for m, x in p.items()},
                        **v,
                        observed=v["relative"],
                        floor=float(-np.log2(typical)),
                        f=f,
                        donor_death_rate=None if other is None else float(other[0]),
                        donor_dead_fraction=None if other is None else float(other[4]),
                    )
                )
        subsets[str(end)] = summarize(rows)
    profiles = {
        name: [dict(drug=d, dose=c, death_rate=v[0], net_rate=v[2]) for (d, c), v in sorted(profile.items())]
        for name, (profile, _) in source.items()
    }
    return dict(
        grids=subsets,
        reference_profiles=profiles,
        operators={k: v[1] for k, v in source.items()},
        paclitaxel_24h=dye,
        independent_72h=operator_scores(source, frozen),
    )


def summarize(rows):
    def selected(rs):
        return dict(n=len(rs), methods=balanced(rs)) if rs else {"n": 0}

    below = [r for r in rows if r["observed"] < r["floor"]]
    losses = [r for r in rows if r["treated"] < 0]
    coverage = [r for r in rows if "donor_net" in r["predictions"]]
    return dict(
        all=selected(rows),
        matched=selected(coverage),
        below=selected(below),
        losses=selected(losses),
        paclitaxel=selected([r for r in rows if r["drug"] == "Paclitaxel"]),
        by_drug={d: selected([r for r in rows if r["drug"] == d]) for d in sorted({r["drug"] for r in rows})},
        by_screen={
            s: selected([r for r in rows if r["screen"] == s]) for s in sorted({r["screen"] for r in rows})
        },
        below_and_loss=sum(r["treated"] < 0 for r in below),
        rows=rows,
    )


def operator_scores(source, frozen):
    rows = []
    f0 = frozen["vehicle"]["fractions"]["pRB"][1]
    rate = frozen["hourly_rate"]
    for operator, (rec, _) in source.items():
        others = [p for k, (p, _) in source.items() if k != operator]
        for q in frozen["records"]:
            drug, dose = q["drug"], q["dose"]
            target = at_dose(rec, drug, dose)
            donor = mean_donors(others, drug, dose)
            if target is None or donor is None:
                continue
            f = q["fractions"]["pRB"][1]
            molecular = np.log2((1 + f * np.expm1(72 * rate)) / (1 + f0 * np.expm1(72 * rate)))
            rows.append(
                dict(
                    drug=drug,
                    dose=dose,
                    screen=operator,
                    observed=float(target[2] * 72 / LN2),
                    dead_fraction=float(target[4]),
                    net_absolute=float(target[5] * 72 / LN2),
                    predictions=dict(
                        pRB=float(molecular),
                        pRB_minus_dye=float(molecular - donor[0] * 72 / LN2),
                        endpoint_viability=float(molecular + donor[1] * 72 / LN2),
                        peers=float(donor[2] * 72 / LN2),
                        unchanged=0.0,
                    ),
                )
            )
    return dict(
        all=balanced(rows),
        by_operator={k: balanced([r for r in rows if r["screen"] == k]) for k in source},
        rows=rows,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "frozen", "output"):
        cli.add_argument(name, type=Path)
    a = cli.parse_args()
    if digest(a.frozen) != GATE_SHA:
        cli.error("Expected published phospho-RB growth fit")
    save(a.output, score_prospect(a.raw, load(a.frozen)))
