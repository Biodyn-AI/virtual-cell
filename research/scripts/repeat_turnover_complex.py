"""Build leakage-controlled protein-complex features from historical and permitted calibration measurements."""

import argparse
import csv
import gzip
import hashlib
import json
import re
import warnings
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


def weighted_graph(complexes):
    graph = defaultdict(lambda: defaultdict(float))
    for members in complexes.values():
        members = set(members)
        if len(members) < 2:
            continue
        for g in members:
            for other in members - {g}:
                graph[g][other] += 1 / (len(members) - 1)
    return {k: dict(v) for k, v in graph.items()}


def load_complexes(historical):
    names = defaultdict(set)
    with gzip.open(historical / "source/human_idmapping.tab.gz", "rt") as source:
        for line in source:
            acc, kind, value = line.rstrip("\n").split("\t", 2)
            if kind == "Gene_Name":
                names[acc].add(value.strip().upper())
    annotation = {}
    with (historical / "complex/9606.tsv").open() as source:
        for row in csv.DictReader(source, delimiter="\t"):
            members = set()
            for item in row["Expanded participant list"].split("|"):
                raw = item.split("(")[0].strip()
                accession = re.sub(r"-\d+$", "", raw)
                options = names.get(accession, set())
                if len(options) == 1:
                    members.update(options)
            if len(members) >= 2:
                annotation[row["#Complex ac"]] = sorted(members)
    return annotation


def by_gene(genes, values):
    groups = defaultdict(list)
    for k, value in zip(genes, values):
        if k:
            groups[str(k)].append(value)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return {k: np.nanmedian(v, axis=0) for k, v in groups.items()}


def partner_summary(genes, graph, observed, width):
    """Average each channel over distinct measured partners using their edge weights."""
    out = np.full((len(genes), width + 2), np.nan)
    out[:, -2:] = 0
    for i, g in enumerate(genes):
        edges = graph.get(g, {})
        available = [
            (observed[t], w) for t, w in edges.items() if t != g and t in observed
        ]
        if not available:
            continue
        vals = np.asarray([v for v, _ in available])
        weights = np.asarray([w for _, w in available])
        seen = np.isfinite(vals)
        denominator = (seen * weights[:, None]).sum(0)
        out[i, :width] = np.divide(
            np.nansum(vals * weights[:, None], axis=0),
            denominator,
            out=np.full(width, np.nan),
            where=denominator > 0,
        )
        out[i, -2:] = len(weights), weights.sum() ** 2 / np.square(weights).sum()
    return out


def role(group):
    return (
        int.from_bytes(
            hashlib.sha256(("turnover-complex-fold/" + group).encode()).digest()[:8],
            "big",
        )
        % 5
    )


def partner_residuals(x, y, genes, groups, active):
    # Every residual comes from a model that excludes that partner's complete gene group.
    folds = np.array([role(s) for s in groups])
    residual = np.full(len(y), np.nan)
    for fold in np.unique(folds[active]):
        fit = active & (folds != fold)
        pred = active & (folds == fold)
        if fit.sum() < 3:
            continue
        model = make_pipeline(StandardScaler(), Ridge(alpha=15.0))
        residual[pred] = y[pred] - model.fit(x[fit], y[fit]).predict(x[pred])
    observed = active & np.isfinite(y)
    return by_gene(
        genes[observed], np.c_[y[observed], residual[observed], x[observed, 0]]
    )


def crossfit_graph(x, y, genes, groups, anchor, graph):
    observed = anchor & np.isfinite(y)
    folds = np.array([role(s) for s in groups])
    out = np.full((len(y), 5), np.nan)
    for f in [-1, *np.unique(folds[observed])]:
        if f == -1:
            recipients = ~observed
            allowed = observed
        else:
            recipients = observed & (folds == f)
            allowed = observed & (folds != f)
        if recipients.any():
            known = partner_residuals(x, y, genes, groups, allowed)
            out[recipients] = partner_summary(genes[recipients], graph, known, 3)
    return out


def reference(historical, site):
    with np.load(historical / "neurons.npz") as f:
        neuron = by_gene(
            f["gene"], np.c_[np.nanmean(f["early"], 1), np.nanmean(f["late"], 1)]
        )
    cohorts = defaultdict(list)
    for training in ("dalian", "munich"):
        if training == site:
            continue
        with (
            np.load(historical / f"{training}_local.npz") as a,
            np.load(historical / f"{training}_truth.npz") as t,
        ):
            assert np.array_equal(a["ids"], t["ids"])
            late = np.where(a["anchor"][:, None], a["late_cal"], t["late"])
            good = np.isfinite(late).any(1)
            bank = by_gene(
                a["gene"][good],
                np.c_[np.nanmean(a["early"][good], 1), np.nanmean(late[good], 1)],
            )
        for k, v in bank.items():
            cohorts[k].append(v)
    return neuron, {k: np.median(v, axis=0) for k, v in cohorts.items()}


def generate(historical, root, site):
    source = historical if site in ("dalian", "munich") else root
    with np.load(source / f"{site}_local.npz") as f:
        frame = dict(f)
    genes, groups = frame["gene"], frame["group"]
    early = frame["early"]
    m = np.nanmean(early, 1)
    med = np.nanmedian(early, 1)
    sd = np.nanstd(early, 1)
    n = np.isfinite(early).sum(1)
    signals = [
        m,
        med,
        sd,
        n,
        m**4,
        np.log(np.clip(m, 0.001, 1)),
        np.nan_to_num(frame["early_rsd"], nan=-1),
    ]
    for bank in reference(historical, site):
        past = np.stack([bank.get(g, [np.nan, np.nan]) for g in genes])
        signals.extend(
            [past[:, 0], past[:, 1], past[:, 1] - past[:, 0] ** 4, m - past[:, 0]]
        )
    annotation_path = root / "features/complexes.json"
    annotation = json.loads(annotation_path.read_text())
    graph = weighted_graph(annotation)
    partners = partner_summary(genes, graph, by_gene(genes, np.c_[m, sd]), 2)
    raw = np.column_stack([*signals, partners])
    # Measurement-scale features are in [0,1]. A fixed missing sentinel plus indicators
    # retains genuine zeros and is reproducible one protein at a time.
    x = np.c_[np.nan_to_num(raw, nan=-2.0), (~np.isfinite(raw)).astype(float)]
    anchors = frame["anchor"].astype(bool)
    late = frame["late_cal"]
    assert not np.isfinite(late[~anchors]).any()
    y = np.full(len(genes), np.nan)
    observed = anchors & np.isfinite(late).any(1)
    y[observed] = np.nanmean(late[observed], 1)
    local = crossfit_graph(x, y, genes, groups, anchors, graph)
    rich = np.c_[x, np.nan_to_num(local, nan=-2.0), (~np.isfinite(local)).astype(float)]
    memberships = defaultdict(list)
    for c, values in annotation.items():
        for g in values:
            memberships[g].append((len(values), c))
    block = [
        min(memberships[g])[1] if g in memberships else "single/" + k
        for g, k in zip(genes, groups)
    ]
    np.savez_compressed(
        root / "features" / f"{site}.npz",
        ids=frame["ids"],
        gene=genes,
        group=groups,
        anchor=anchors,
        eligible=(local[:, -2] > 0),
        X=x,
        rich=rich,
        y=y,
        local=local,
        block=np.array(block),
    )
    print(
        site,
        "anchors",
        int(observed.sum()),
        "held",
        int((~anchors).sum()),
        "primary",
        int((~anchors & (local[:, -2] > 0)).sum()),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("historical", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument(
        "sites",
        nargs="+",
        choices=["annotations", "dalian", "munich", "swiss", "dundee"],
    )
    a = p.parse_args()
    (a.root / "features").mkdir(parents=True, exist_ok=True)
    for s in a.sites:
        if s == "annotations":
            (a.root / "features/complexes.json").write_text(
                json.dumps(load_complexes(a.historical), sort_keys=True) + "\n"
            )
        else:
            generate(a.historical, a.root, s)
