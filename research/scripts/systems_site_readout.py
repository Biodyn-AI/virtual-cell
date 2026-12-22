"""Study 665. Project the frozen Gross simulation, then evaluate its readouts."""
import json
from pathlib import Path
import sys

import numpy as np

from scripts import systems_site_kinetics_score as prior
from scripts.systems_site_kinetics_score import (
    digest, metrics, project, read_output, require, resources, save, table, verified,
)
from vhcell.systems_field import build_field

ROOT = Path(__file__).resolve().parents[1]
PLAN = "b6969cc026fab02a864c1ed4a6cf314bf4c6850743413c83c07e13f56c5ea9a3"
CELL = "593bd070a44a0cc7573cb3906ce7d70ed7fe667ac09e980b76a15e966f46aa38"
KINETICS = "51f18f3a97e281118a980380f91bd6c3745cd1da076c54ed774ad6007bf2fee8"
REFERENCE = "cf8d2433f2f75b6d76bbf246e1f3728bd680ecd7c7ddf8dc62a1c3d6163ddc23"
DEPENDENCIES = {
    "scripts/systems_site_kinetics_score.py": "e44e230adaf70ccbcb2ed88568df5247a026d6ada11419cfb843277158688e83",
    "src/vhcell/systems_field.py": "9a33689483332b7b94744f1b433841f644997940f4d68acbfd99a942679fcb56",
    "src/vhcell/systems_comparison.py": "06cba8b284173b791f48ad02dcbfd36fec39bae7213556e19888fc1559bcd0b2",
}
CHANNELS = ("site_abundance", "site", "protein", "balance_plus_protein")
STEPS = ("original", "finer")
MAIN = ("main.direct", "main.matched", "main.corrected")


def components(graph, f, clocks, times, balance):
    """Align the coupled solution to Gross without touching experimental values."""
    minutes = f["minutes"]
    site, amount, protein = f["site"], f["site_abundance"], f["protein"]
    targets = graph["substrate_gene"]
    require(np.array_equal(minutes, clocks) and minutes[0] == 0 and np.all(np.diff(minutes) > 0)
            and all(np.array_equal(graph[k], f[k]) for k in ("genes", "nodes"))
            and site.shape == amount.shape == (len(minutes), len(targets))
            and protein.shape == (len(minutes), len(graph["genes"]))
            and targets.min() >= 0 and targets.max() < protein.shape[1]
            and all(v.dtype == np.float64 and np.isfinite(v).all() and not v[0].any()
                    for v in (site, amount, protein)), "Invalid cell output")
    ix = np.flatnonzero(np.isin(minutes, times))
    total = protein[:, targets]
    require(np.array_equal(minutes[ix], times) and balance.shape == (len(times), len(targets))
            and np.array_equal(amount, site + total), "Clock or protein addition mismatch")
    residual = float(np.max(np.abs(amount - site - total)))
    require(residual < 2e-15, "Subtraction mismatch")
    return np.stack((amount[ix], site[ix], total[ix], balance + total[ix])), residual


def refine(labels, bank, finer):
    refined = bank.copy()
    refined[[labels.index("coupled." + k) for k in CHANNELS]] = finer
    return refined


def contest(labels, bank, nominee, n_old):
    """Classify reconstructions on the *whole* site grid before assay projection."""
    lead = labels.index(nominee)
    require(lead >= n_old and len(labels) == len(bank), "Invalid nominee or bank")
    order = [lead] + [i for i in range(len(bank)) if i != lead]
    p = bank[order]
    names, spec = build_field([labels[i] for i in order])
    parts = prior.groups(spec, {0})
    parts["earlier"] = [k for k, (i, j, _) in enumerate(spec) if 0 < i <= j <= n_old]
    aliases = [i for i in parts["single"] if np.array_equal(p[i], p[0])]
    parts["distinct"] = []
    reconstructions = []
    # A mismatch at even one coordinate rules out equality. Check all coordinates
    # for any surviving mixture, never just the measured antibody subset.
    probe = np.argmax(abs(p[0]))
    values = p.reshape(len(p), -1)[:, probe]
    for k in parts["field"]:
        i, j, weight = spec[k]
        if i in aliases or j in aliases:
            continue
        if (i != j and weight * values[i] + (1 - weight) * values[j] == values[0]
                and np.array_equal(weight * p[i] + (1 - weight) * p[j], p[0])):
            reconstructions.append(names[k])
        else:
            parts["distinct"].append(k)
    require(all(parts.values()), "Missing rival group")
    return names, spec, parts, dict(aliases=[names[i] for i in aliases], reconstructions=reconstructions)


def point_fields(y, p, genes, spec, parts, equal):
    sums, sizes, _ = metrics(y, p, genes, spec, equal)
    loss = (np.ones(len(sizes)) / sizes.sum()) @ sums
    fields = {}
    for key, ids in parts.items():
        winner = min(ids, key=lambda j: loss[j])
        fields[key] = dict(winner=winner, gain=float(loss[winner] - loss[0]), rivals=len(ids))
    return fields


def packet(path, pin, keys=None):
    with np.load(verified(path, pin), allow_pickle=False) as archive:
        return {key: archive[key] for key in (keys or archive.files)}


def lock(path, pin):
    return json.loads(verified(path, pin).read_bytes())


def checks():
    verified(ROOT / "docs/repeat_systems_site_readout_plan.md", PLAN)
    for name, pin in DEPENDENCIES.items():
        verified(ROOT / name, pin)
    return dict(DEPENDENCIES, **{name: digest(ROOT / name) for name in
                ("scripts/systems_site_readout.py", "tests/test_systems_site_readout.py")})


def prior_inputs(base):
    graph_path = base / "2026-12-18-systems-phosphosites/issued"
    design_path = base / "2026-12-18-systems-site-reference/issued"
    graph = packet(graph_path / "graph.npz", lock(graph_path / "issued.json", prior.GRAPH)["files"]["graph.npz"])
    meta = lock(design_path / "issued.json", prior.DESIGN)
    verified(ROOT / "docs/systems_site_reference_plan.md", meta["plan"])
    roster = packet(design_path / "Gross.npz", meta["files"]["Gross.npz"])
    c = packet(design_path / "classes.npz", meta["files"]["classes.npz"])
    require(all(np.array_equal(graph[k], c[k]) for k in
                ("site", "operation", "enzyme_gene", "enzyme_accession"))
            and np.isin(c["compatibility"], [-1, 0, 1]).all(), "Changed EC annotation")
    for field in ("site1", "site2"):
        mask = roster[field] >= 0
        target = graph["substrate_gene"][roster[field][mask]]
        require(np.array_equal(graph["genes"][target], roster["gene"][mask]), "Wrong substrate")
    return graph, roster, prior.catalytic(roster, graph, c["compatibility"])


def prepare(base, dest):
    """No assay archive is opened in this process."""
    code = checks()
    graph, roster, _ = prior_inputs(base)
    older = base / "2026-12-18-systems-site-kinetics/issued"
    newer = base / "2026-12-18-systems-site-cell/issued"
    first, second = lock(older / "issued.json", KINETICS), lock(newer / "issued.json", CELL)
    verified(ROOT / "docs/repeat_systems_site_kinetics_plan.md", first["plan"])
    verified(ROOT / "docs/repeat_systems_site_cell_plan.md", second["plan"])
    require(first["study"] == 659 and second["study"] == 661
            and first["nominee"] == first["methods"][0] == "balance" and second["nominee"] == "coupled"
            and first["graph"] == second["inputs"]["graph"] == prior.GRAPH
            and first["classes"] == second["inputs"]["classes"] == prior.DESIGN
            and first["panels"]["Gross"]["precision"] <= .001
            and max(second["modes"]["half_step"]["difference"].values()) <= .002, "Changed protocol")
    issued = packet(older / "Gross.npz", first["files"]["Gross.npz"])
    pred = issued["predictions"]
    times = issued["minutes"]
    labels = issued["names"].tolist()
    require(labels == first["methods"] and pred.shape == (36, 6, 4937) and not pred[:, 0].any()
            and np.array_equal(times, [0, 60, 240, 480, 1440, 2880])
            and not pred[labels.index("zero")].any() and np.isfinite(pred).all()
            and all(np.array_equal(issued[k], graph[k]) for k in ("accession", "residue", "position")),
            "Invalid 659 Gross output")
    blocks, residuals, gaps = [pred], {}, {}
    keys = ("genes", "nodes", "minutes", "protein", "site", "site_abundance")
    for mode in second["modes"]:
        resources()
        name = mode + ".npz"
        f = packet(newer / name, second["files"][name], keys)
        block, residuals[mode] = components(graph, f, second["minutes"], times, pred[0])
        if mode == "coupled":
            original = f
        if mode == "zero":
            require(np.max(np.abs(block[:3])) <= 1e-11, "Unforced drift")
        if mode == "half_step":
            finer = block
            for key in ("site", "protein", "site_abundance"):
                gaps[key] = float(np.max(np.abs(original[key] - f[key])))
                require(gaps[key] == second["modes"][mode]["difference"][key] <= .002, "Precision failed")
        else:
            blocks.append(block)
            labels.extend(mode + "." + k for k in CHANNELS)
    bank = np.concatenate(blocks)
    require(len(labels) == 88, "Incomplete field")
    dest.mkdir()
    audit = {}
    for step, forecasts in zip(STEPS, (bank, refine(labels, bank, finer))):
        for channel in CHANNELS[:2]:
            names, spec, parts, log = contest(labels, forecasts, "coupled." + channel, len(pred))
            require(len(spec) == 11572 and len(parts["earlier"]) == 1926, "Incomplete pairs")
            audit[step + "." + channel] = log
            order = [labels.index(k) for k in names[:len(labels)]]
            p = project(roster, times, forecasts[order])
            np.testing.assert_allclose(p[0], p[names.index("coupled.site_abundance")]
                - (p[names.index("coupled.protein")] if channel == "site" else 0), rtol=0, atol=2e-15)
            with (dest / f"{step}.{channel}.npz").open("xb") as file:
                np.savez_compressed(file, p=p, labels=names[:len(labels)])
            save(dest / f"{step}.{channel}.json.gz", dict(names=names, parts=parts))
    require(code == checks(), "Implementation changed")
    files = {path.name: digest(path) for path in sorted(dest.iterdir())}
    save(dest / "issued.json", dict(study=665, plan=PLAN, cell=CELL, kinetic=KINETICS, design=prior.DESIGN,
         graph=prior.GRAPH, code=code, files=files, aliases=audit, residuals=residuals, gaps=gaps))
    print(digest(dest / "issued.json"))


def assess(base, src, dest, pin):
    code = checks()
    bank = lock(src / "issued.json", pin)
    require(bank["study"] == 665 and bank["plan"] == PLAN and bank["cell"] == CELL
            and bank["kinetic"] == KINETICS and bank["design"] == prior.DESIGN and bank["code"] == code,
            "Forecast mismatch")
    fields = {}
    for step in STEPS:
        for channel in CHANNELS[:2]:
            stem = step + "." + channel
            f = packet(src / (stem + ".npz"), bank["files"][stem + ".npz"])
            field = read_output(verified(src / (stem + ".json.gz"), bank["files"][stem + ".json.gz"]))
            names, spec = build_field(f["labels"].tolist())
            require(names == field["names"] and names[0] == "coupled." + channel, "Changed field")
            fields[step, channel] = f["p"], names, spec, field["parts"]
    _, roster, strata = prior_inputs(base)
    reference = base / "2026-12-18-systems-site-reference/score_only"
    receipt = lock(reference / "reference.json", REFERENCE)
    require(receipt["study"] == 656 and receipt["forecast"] == KINETICS
            and receipt["design"] == prior.DESIGN, "Unbound reference")
    a = packet(reference / "Gross.npz", receipt["files"]["Gross.npz"])
    prior.validate(a, roster, 1)
    panels = prior.panels("Gross", a, strata)
    # Decide whether both numerical precisions require the larger draw count.
    y, take, equal = panels["main.direct"]
    repeat = False
    for step in STEPS:
        p, _, spec, parts = fields[step, "site_abundance"]
        points = point_fields(y[take], p[:, take], a["gene"][take], spec, parts, equal)
        repeat |= any(points[k]["gain"] > 0 for k in ("field", "distinct"))

    dest.mkdir()
    index, cache, rows = {}, {}, []
    for step in STEPS:
        for tag, (y, take, equal) in panels.items():
            if step == "finer" and tag not in MAIN:
                continue
            label = step + "." + tag
            index[label] = {}
            if not take.any():
                index[label]["empty"] = True
                continue
            channel = "site" if tag.endswith(".corrected") else "site_abundance"
            p, names, spec, parts = fields[step, channel]
            index[label]["field"] = step + "." + channel
            if tag in MAIN:
                profile = prior.profiles(dict(a, log2fc=y), p, take, names[:len(p)])
                table(dest / (label + ".csv"), profile)
            for draws in ([16384, 65536] if repeat and tag == "main.direct" else [16384]):
                resources()
                key = (step, channel, tuple(np.flatnonzero(take)), y[take].tobytes(), equal, draws)
                if key not in cache:
                    filename = f"{label}.{draws}.json.gz"
                    print(filename, flush=True)
                    prior.evaluate(dest / filename, a, y, p, take, equal, names, spec, parts, draws)
                    cache[key] = filename
                filename = cache[key]
                index[label][str(draws)] = filename
                record = read_output(dest / filename)
                for k in (*parts, *names[1:len(p)]):
                    entry = record["comparisons"][k].copy()
                    drops = entry.pop("omissions")
                    rows.append(dict(panel=label, **{k:v for k,v in record["summary"].items() if k != "draws"},
                                     **entry, min_drop=min(drops) if drops else None,
                                     max_drop=max(drops) if drops else None, positive=sum(d > 0 for d in drops),
                                     direction=record["direction"][0]))
    save(dest / "index.json", index)
    table(dest / "fixed.csv", rows)
    table(dest / "summary.csv", [row for row in rows if row["comparison"] in parts])
    require(code == checks(), "Implementation changed")
    files = {f.name: digest(f) for f in sorted(dest.iterdir())}
    save(dest / "assessment.json", dict(study=665, plan=PLAN, reference=REFERENCE, projected=pin,
         draws_repeat=bool(repeat), code=code, files=files))
    print(digest(dest / "assessment.json"))


if __name__ == "__main__":
    resources()
    home = Path(sys.argv[2]).resolve()
    verified(home / "plan.md", PLAN)
    if sys.argv[1] == "prepare":
        prepare(home.parent, home / "projected")
    elif sys.argv[1] == "assess":
        assess(home.parent, home / "projected", home / "assessed", sys.argv[3])
    else:
        raise ValueError("Expected prepare or assess")
