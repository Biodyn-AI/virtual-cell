"""Issue-time projections of the deposited Harvard and Minnesota p53 measurements."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from repeat_turnover_sparse_source import save_json, save_npz


FILES = {
    "harvard": ("M20171211_binucleated_dataMatrix_final.mat", "55825c9272d9be52b07121bd591a500f2f9f854966021bf0c88b40c8ef6c667f"),
    "minnesota": ("Figure1_p53.mat", "768d6bcc944d53b0c281f76088bbfd711fe226729f6eccbc57210d3b41f3134c"),
}


def history(native, minutes):
    clocks = np.arange(0, 721, 40)
    if np.any(clocks % minutes):
        raise ValueError("Selected clocks must correspond to exact measured frames")
    early = native[:, clocks // minutes]
    eligible = np.isfinite(early).all(axis=1)
    return early[eligible], eligible


def score_groups(errors, fields, cells):
    names = np.unique(fields)
    rows = []
    for group in names:
        active = fields == group
        grouped = [errors[active & (cells == c)].mean(axis=0) for c in np.unique(cells[active])]
        rows.append(np.mean(grouped, axis=0))
    return names, np.stack(rows)


def native_groups(archive, site):
    name, expected = FILES[site]
    found = list(archive.rglob(name))
    if len(found) != 1 or hashlib.sha256(found[0].read_bytes()).hexdigest() != expected:
        raise ValueError(f"{site} native measurements could not be authenticated")
    # These are original MATLAB level-5 structures. Project by the clock immediately after loading.
    if site == "harvard":
        raw = loadmat(found[0], variable_names=["annotation", "traces_CFP"], simplify_cells=True)
        annotation = raw["annotation"]
        fields = annotation[:, 0].astype(str)
        cells = np.array([f"{field}_{int(cell)}" for field, cell, _ in annotation])
        ids = np.array([f"{field}_{int(cell)}_{int(nucleus)}" for field, cell, nucleus in annotation])
        if len(set(ids)) != len(ids):
            raise ValueError("Harvard nucleus identifiers are ambiguous")
        yield ids, fields, cells, raw["traces_CFP"], 5
    else:
        raw = loadmat(found[0], variable_names=["Names", "p53_Figure1", "time"], simplify_cells=True)
        np.testing.assert_allclose(raw["time"] * 60, np.arange(0, 1441, 8), atol=1e-8)
        for group, matrix in zip(raw["Names"][0], raw["p53_Figure1"][0], strict=True):
            if group not in ("NCS 50ng/ml", "NCS 200ng/ml", "NCS 400ng/ml"):
                raise ValueError("Unexpected NCS condition")
            ids = np.array([f"{group}_{idx}" for idx in range(len(matrix))])
            yield ids, np.repeat(group, len(ids)), ids, matrix, 8


def early_projection(archive, site):
    banks = []
    counts = {}
    for ids, fields, cells, native, minutes in native_groups(archive, site):
        early, take = history(native, minutes)
        for name in np.unique(fields):
            rows = fields == name
            counts[name] = dict(deposited=int(rows.sum()), eligible=int((take & rows).sum()))
        banks.append(dict(ids=ids[take], field=fields[take], cell=cells[take], early=early))
    combined = {k:np.concatenate([b[k] for b in banks]) for k in banks[0]}
    out = archive / (site + "_early.npz")
    save_npz(out, combined)
    save_json(archive / (site + "_early.json"), dict(groups=counts, source=FILES[site][1],
              clocks=list(range(0, 721, 40)), sha256=hashlib.sha256(out.read_bytes()).hexdigest()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    args = cli.parse_args()
    for name in FILES:
        early_projection(args.archive, name)
