"""Competing exit and mitosis times in post-R MCF10A from published blocked clocks."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import gammainc

from lineage_clock import load, save
from rb_independent_division import ARMS, CLOCKS, digest, exposure

WORKBOOKS = {
    11: "d646ec92fb4a8745dfe77639640e32cdc57d238988421f21272b6017f8ff97ee",
    17: "1e891999beb23d8291e867195860d17b84a0951d3470c9625f4a16379fc391e6",
}


def published_clocks(raw):
    from openpyxl import load_workbook

    clocks = {}
    panels = (
        (11, "Fig. 2e", 6, 4, ("mitosis", "CDK46i")),
        (17, "ED Fig. 4c", 7, 6, ("mitosis_ED4", "withdrawal", "MEKi")),
    )
    for n, sheet, header, start, keys in panels:
        path = raw / f"41586_2023_6274_MOESM{n}_ESM.xlsx"
        if digest(path) != WORKBOOKS[n]:
            raise ValueError(f"Changed source of clocks for {sheet}")
        book = load_workbook(path, read_only=True, data_only=True)
        try:
            rows = list(book[sheet].values)
            hours = [j for j in rows[header][start:] if isinstance(j, int)]
            if not np.array_equal(hours, np.arange(len(hours))):
                raise ValueError("Expected consecutive hours starting at zero")
            for offset, key in enumerate(keys, 1):
                count = np.array(
                    rows[header + offset][start : start + len(hours)], dtype=float
                )
                if np.any(count < 0) or not 99 < sum(count) < 101:
                    raise ValueError("Invalid published frequency distribution")
                clocks[key] = (
                    np.r_[0, np.asarray(hours) + 0.5],
                    np.r_[0, np.cumsum(count) / sum(count)],
                )
        finally:
            book.close()
    return clocks


def cdf(clock, t):
    return np.interp(t, *clock, left=0.0, right=1.0)


def mitosis_mass(clock, birth_age, edges):
    # Marginalize physical G1 duration, conditional on eligibility at treatment.
    # A cell that would already have divided also cannot reach this selected cohort.
    step = edges[1] - edges[0]
    if birth_age > 0:
        g1_edges = np.linspace(0, birth_age, max(2, round(birth_age / step) + 1))
        g1_mass = np.diff(gammainc((4.04 / 1.78) ** 2, g1_edges / (1.78**2 / 4.04)))
        s_age = birth_age - (g1_edges[1:] + g1_edges[:-1]) / 2
    else:
        g1_mass, s_age = np.array([1.0]), np.array([0.0])
    elapsed = s_age[:, None] + edges[None, :]
    surviving = g1_mass @ (1 - cdf(clock, s_age))
    return (g1_mass @ np.diff(cdf(clock, elapsed), axis=1)) / surviving


def compete(event_times, mitosis_probability, exit_survival, hour, horizon):
    winners = mitosis_probability * exit_survival
    risk = 1.0 - winners[event_times <= hour].sum()
    # The curves outside biologically realizable age/landmark pairs serve only
    # as padding for the common rectangular forecast ledger.
    return float(
        np.clip(
            winners[(event_times > hour) & (event_times <= hour + horizon)].sum()
            / max(risk, 1.0e-12),
            0,
            1,
        )
    )


def forecasts(raw, native, step=0.1):
    clocks = published_clocks(raw)
    edges = np.linspace(0, 24, round(24 / step) + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    survival = {a: 1 - cdf(clocks[a], edges) for a in ARMS[1:]}
    pooled = np.mean(list(survival.values()), axis=0)
    hazard = -np.diff(np.log(pooled))
    mitosis = {j: mitosis_mass(clocks["mitosis"], j / 5, edges) for j in range(0, 151)}
    curves = {}
    for arm in ARMS:
        one = np.ones(len(centers))
        available = {
            k: one
            for k in (
                "no_exit",
                "shared_exit",
                "published_exit",
                "RB_exit",
                "RB_delayed_exit",
            )
        }
        if arm != "DMSO":
            available["published_exit"] = 1 - cdf(clocks[arm], centers)
            available["shared_exit"] = np.mean(
                [1 - cdf(clocks[a], centers) for a in ARMS[1:]], axis=0
            )
            for name, delayed in (("RB_exit", False), ("RB_delayed_exit", True)):
                # RB modulation changes the competing exit clock. Cells can
                # still divide under strong RB suppression until an exit wins.
                loss = np.clip(
                    1 - np.exp2(exposure(native, arm, centers, delayed)), 0, 1
                )
                weighted = hazard * loss
                available[name] = np.exp(-np.cumsum(weighted) + weighted / 2)
        curves[arm] = {
            name: [
                [
                    compete(centers, mitosis[max(0, j - 5 * h)], survive, h, 6)
                    for j in range(30, 151)
                ]
                for h in CLOCKS
            ]
            for name, survive in available.items()
        }
    return {"probabilities": curves, "step_hours": step, "source_files": WORKBOOKS}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("native", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--step", type=float, default=0.1)
    args = parser.parse_args()
    if not 0 < args.step <= 1:
        parser.error("Integration steps must lie between zero and one hour")
    frozen = forecasts(args.raw, load(args.native), args.step)
    frozen["native_sha256"] = digest(args.native)
    save(args.output, frozen)
