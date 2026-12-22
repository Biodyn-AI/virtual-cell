"""Study 736. Infer external RNA timing and conditional 24-hour protein changes."""
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from scripts.systems_promoters_issue import guard, resources, REPO, digest
from vhcell.systems_reliability import posterior

PLAN = "22a8214a027e52d4bb7850d698cd4d4f86645a42d7c9e89b0b64e068eed6aa52"
SITE = ("Boston", "EMBL", "Turku")
CLOCK = (180, 360, 720, 1440)
PRIMARY = "external_context"
METHODS = ("context", "shared", "global", "no_context", "shuffle", "low", "hartmann", "freiburg",
           "reuse", "ridge", "trees", "regression_mean", "consensus", "linear", "delayed", "sustained",
           "direct", "constant", "unshrunk", "raw")
NAMES = ["external_" + key for key in METHODS]
CODE = ("docs/repeat_systems_external_timing_plan.md", "scripts/systems_external_timing.py",
        "tests/test_systems_external_timing.py", "src/vhcell/systems_reliability.py",
        "scripts/systems_promoters_issue.py", "scripts/systems_cell_issue.py",
        "scripts/systems_proteostasis_issue.py")
PINS = {
    "inputs": "29214b8c4b0194f793ceceda96f6761de2a2db872a8a0430acf50bbddfc95a45",
    "hartmann": "1f85d3f223d691f372fbc5dd60d1cbac81ba5a10723f4421122ab88317339d0b",
    "freiburg": "0816bdf04655e50033932c42d56c76e82b6f5d4232db996479b03a6fb40e6ec2",
    "map": "36204d47ebb01122f2323b6d0f3dbaaa0eb72522fe9ee0c8fbf9963d58f7315b",
    "metadata": "28777b64dd5454773ccc3651b1fc44b2f63d4731ed3c008c032c06678e598264",
    "hgnc": "40c6b8be5076a51627fad2ce94a7d3b454d02eeae29a235548b1d73834bca4ea",
    "rna_lifetime": "3edee537cf813072a1866321e28885ce17ac09179378f1b8a31c96e22985a618",
    "architecture": "83bba13c4c9f09812927dec8c16caecec55d364e305c6e89c1d1b65a71a48a0f",
    "reference": "1988f5577574630ded40ea26101aa02bb532113af3a4f7961bee648d58872a7b",
    "clocks": "6ec1440e370d3f7606440ee86db9ae63faf960425faa0c04e14827c18af16adc",
}


def identities(genes, ensembl, records):
    owners = defaultdict(set)
    for row in records:
        if row["status"] == "Approved" and row["ensembl_gene_id"]:
            owners[row["ensembl_gene_id"]].add(row["symbol"])
    return {e: i for i, (g, e) in enumerate(zip(genes, ensembl, strict=True)) if owners[e] == {g}}


def unique(ids):
    names = [name.split(".")[0] for name in ids]
    counts = Counter(names)
    return {g: j for j, g in enumerate(names) if g and counts[g] == 1}


def hartmann(stream, mapping, n):
    rows = csv.reader(stream)
    header = next(rows)
    expected = ["", "gene_name", "chr"]
    columns = []
    for arm in ("low", "high"):
        for t in (45, 90, *CLOCK):
            for r in range(1, 4):
                if t in CLOCK:
                    columns.extend((len(expected), len(expected) + 1))
                expected.extend([f"rpkm_ctrl_0000_R{r}", f"rpkm_{arm}_{t:04d}_R{r}"])
    if header != [*expected, "ensemblID"]:
        raise ValueError("Incorrect adjacent-control assignment")
    ids, values = [], []
    for row in rows:
        if len(row) != len(header):
            raise ValueError("Unexpected Hartmann row width")
        if row[-1] in mapping:
            if row[0].split(".")[0] != row[-1]:
                raise ValueError("Ambiguous Ensembl assignment")
            ids.append(row[-1])
            values.append([float(row[i]) for i in columns])
    raw = np.asarray(values).reshape(-1, 2, 4, 3, 2)
    if not np.isfinite(raw).all() or raw.min() < 0:
        raise ValueError("Invalid source RPKMs")
    high_low = np.full((2, n, 3, 4), np.nan)
    ok = np.min(raw[..., 0], axis=(1, 2, 3)) >= 1.
    for name, j in unique(ids).items():
        if ok[j]:
            changes = np.log2((raw[j, ..., 1] + .1) / (raw[j, ..., 0] + .1))
            high_low[:, mapping[name]] = changes[::-1].transpose(0, 2, 1)
    return tuple(high_low)


def freiburg(stream, design, mapping, n):
    rows = csv.reader(stream, delimiter="\t")
    names = next(rows)
    if set(names) != set(design) or len(names) != 16:
        raise ValueError("Unassigned count library")
    slots = {(design[k]["block"], design[k]["minute"]): i + 1 for i, k in enumerate(names)}
    if len(slots) != 16:
        raise ValueError("Nonunique sample assignment")
    use = [slots[r, t] for r in (1, 2) for t in (0, *CLOCK)]
    names, counts = [], []
    for row in rows:
        if len(row) != 17:
            raise ValueError("Unexpected Freiburg row width")
        names.append(row[0])
        counts.append([int(row[j]) for j in use])
    raw = np.asarray(counts, dtype=float).reshape(-1, 2, 5)
    if raw.min() < 0:
        raise ValueError("Negative count")
    curves = np.full((n, 2, 4), np.nan)
    measured = (raw[:, :, 0] >= 10).all(1)
    source = unique(names)
    matched = [(i, source[s]) for s, i in mapping.items() if s in source and measured[source[s]]]
    if not matched:
        raise ValueError("No matching source observations")
    target, origin = np.asarray(matched).T
    for r in range(2):
        # Normalize within a single contrast. Held-rotation inputs use no library
        # of the other rotation, even when estimating the normalization factors.
        for j in range(4):
            pair = raw[:, r, :][:, [0, j + 1]]
            logs = np.log(pair[(pair > 0).all(1)])
            factors = np.exp(np.median(logs - logs.mean(1, keepdims=True), axis=0))
            normal = np.log2(pair[origin] / factors + .5)
            curves[target, r, j] = normal[:, 1] - normal[:, 0]
    return curves


def center(raw):
    return raw - np.nanmedian(raw, axis=0)


def standard(raw):
    x = center(raw)
    scale = np.maximum(.05, np.nanmedian(np.abs(x), axis=0) / .67449)
    if x.ndim == 3:
        scale = scale[:, -1:]
    return np.clip(x / scale, -6., 6.)


def split(series, held):
    """The donor's input and labels use disjoint replicate indices."""
    return np.delete(series[:, :, 3], held, axis=1).mean(1), series[:, held, :3].copy()


def endpoint_and_truth(raw, held):
    x, y = split(raw, held)
    return center(x), center(y)


def products(donors, reuse=False):
    """Estimate early/endpoint cross-moments. All supplied donors must cover a gene."""
    average = [x.mean(1) for x in donors]
    endpoint = np.mean(average, axis=0)[:, 3]
    if reuse:
        xy = np.mean([(x * x[:, :, 3:]).mean(1) for x in donors], axis=0)
    elif len(donors) == 1:
        x, = donors
        xy = np.mean([x[:, i] * x[:, j, 3:] for i in range(x.shape[1])
                      for j in range(x.shape[1]) if i != j], axis=0)
    else:
        a, b = average
        xy = .5 * (a * b[:, 3:] + b * a[:, 3:])
    return xy[:, :3], xy[:, 3], endpoint


def context(donors, z, group, chromosome, reuse=False):
    numerator, denominator, source = products(donors, reuse)
    keep = np.isfinite(denominator)
    den = denominator[keep].sum()
    ratio = (numerator[keep].sum(0) / den if den > 0 else np.asarray(CLOCK[:3]) / 1440.)
    global_timing = np.broadcast_to(np.clip(ratio, -.5, 1.5), numerator.shape)
    shared = global_timing.copy()
    for tag in np.unique(group):
        ids = keep & (group == tag)
        size = denominator[ids].sum()
        if size > 0:
            estimate = (numerator[ids].sum(0) + 256. * global_timing[0]) / (size + 256.)
            shared[group == tag] = np.clip(estimate, -.5, 1.5)
    ok = keep & np.isfinite(z)
    norm = np.linalg.norm(z[ok]) * np.linalg.norm(source[ok])
    cosine = float(np.clip(z[ok] @ source[ok] / norm, 0., 1.)) if norm else 0.
    agreement = np.isfinite(z)
    for x in donors:
        agreement &= z * x[:, :, 3].mean(1) > 0.
    reliable = denominator > 0
    d = denominator[reliable, None]
    excess = np.zeros_like(shared)
    excess[reliable] = d / (d + 2.) * (np.clip(numerator[reliable] / d, -.5, 1.5) - shared[reliable])
    local = np.sqrt(cosine) * agreement[:, None] * excess
    perm = np.arange(len(keep))
    rng = np.random.default_rng(736)
    for key in sorted(set(zip(chromosome, group, keep))):
        c, g, present = key
        subset = np.flatnonzero((chromosome == c) & (group == g) & (keep == present))
        perm[subset] = rng.permutation(subset)
    output = dict(context=shared + local, shared=shared, no_context=shared + excess, shuffle=shared + local[perm])
    output["global"] = global_timing
    notes = dict(supported=int(keep.sum()), overlap=int(ok.sum()), cosine=cosine,
                 positive_direction=int((reliable & agreement & ok).sum()), sum_d=float(den),
                 pooled=global_timing[0].tolist(), permuted=int((perm != np.arange(len(keep))).sum()))
    return output, notes


def design(z, annotation):
    z = np.nan_to_num(z)
    return np.column_stack((z, np.abs(z), z**2, np.sign(z)*np.log1p(np.abs(z)),
                            annotation, z[:, None]*annotation))


def learners(donors, annotation):
    frames, labels, weights = [], [], []
    for lab in donors:
        parts = [split(lab, i) for i in range(lab.shape[1])]
        x = np.vstack([design(z, annotation) for z, _ in parts])
        y = np.vstack([t for _, t in parts])
        has = np.isfinite(y).all(1)
        frames.append(x[has])
        labels.append(y[has])
        weights.append(np.full(has.sum(), 1./has.sum()))
    x, y, w = np.vstack(frames), np.vstack(labels), np.hstack(weights)
    w /= w.mean()
    resources()
    scaler = StandardScaler().fit(x, sample_weight=w)
    ridge = Ridge(alpha=256.).fit(scaler.transform(x), y, sample_weight=w)
    resources()
    trees = ExtraTreesRegressor(n_estimators=64, min_samples_leaf=32, max_features=.75,
                                random_state=736, n_jobs=1).fit(x, y, sample_weight=w)
    return scaler, ridge, trees


def fractions(donors, rna, covariates, fitted, low=None):
    chrom, group, annotation = covariates
    z = standard(rna)
    timing, notes = context(donors, z, group, chrom)
    if low is not None:
        timing["low"] = context([low, donors[1]], z, group, chrom)[0]["context"]
        for name, lab in zip(("hartmann", "freiburg"), donors, strict=True):
            timing[name] = context([lab], z, group, chrom)[0]["context"]
    timing["reuse"] = context(donors, z, group, chrom, True)[0]["context"]
    x = design(z, annotation)
    scaler, ridge, trees = fitted
    value = np.nan_to_num(z)[:, None]
    for key, p in (("ridge", ridge.predict(scaler.transform(x))), ("trees", trees.predict(x))):
        timing[key] = np.clip((value * p + timing["shared"]) / (value**2 + 1.), -.5, 1.5)
    timing["regression_mean"] = .5 * (timing["ridge"] + timing["trees"])
    timing["consensus"] = .5 * (timing["regression_mean"] + timing["context"])
    timing["linear"] = np.broadcast_to(np.array(CLOCK[:3]) / 1440., (len(z), 3))
    timing["delayed"] = np.zeros_like(timing["linear"])
    timing["sustained"] = np.ones_like(timing["linear"])
    names = [name for name in METHODS if name in timing]
    if set(names) != set(timing) or any(np.min(v) < -.50000001 or np.max(v) > 1.50000001
                                       or not np.isfinite(v).all() for v in timing.values()):
        raise ValueError("Invalid history")
    return {name: timing[name] for name in names}, notes


def accumulate(fold, minutes):
    """Exact integral at the right boundary of each interval with linear forcing."""
    if not np.isfinite(minutes).all() or np.min(minutes) <= 0. or fold.shape != (len(minutes), 5):
        raise ValueError("Invalid synthesis history")
    stock = np.ones(len(minutes))
    for j, elapsed in enumerate(np.diff([0, *CLOCK])):
        kdt = np.log(2.) * elapsed / minutes
        gain = -np.expm1(-kdt)
        stock += gain * (fold[:, j] - stock) + (1.-gain/kdt) * (fold[:, j+1] - fold[:, j])
    return stock


def translate(timing, rna, reference, location, sd):
    valid = np.isfinite(rna)
    post = posterior(rna, np.zeros(len(valid)), np.ones(len(valid), bool), reference, scale=0.)
    mean = np.clip(post["mean"], -5., 5.)
    factor = .5 * (1. + np.sqrt(post["quality"]))
    offsets = np.array([0., np.sqrt(3.), -np.sqrt(3.)])
    nodes = np.exp2(location + offsets[:, None] * sd)
    weights = np.array([2./3., 1./6., 1./6.])

    def prediction(x, fraction, clock=True):
        fold = np.exp2(np.column_stack((np.zeros(len(x)), np.clip(x[:, None] * fraction, -6., 6.), x)))
        if clock:
            value = sum(w*accumulate(fold, t) for w, t in zip(weights, nodes, strict=True))
        else:
            value = accumulate(fold, np.full(len(valid), 1440.))
        y = np.log2(value)
        return np.where(valid, factor * (y - np.median(y[valid])), 0.)

    output = {key: prediction(mean, frac) for key, frac in timing.items()}
    output.update(direct=mean, constant=prediction(mean, timing["context"], False),
                  unshrunk=prediction(np.nan_to_num(np.clip(center(rna), -5., 5.)), timing["context"]),
                  raw=np.nan_to_num(rna))
    return output, dict(endpoint=mean, quality=post["quality"], errors=post["errors"])


def paths(root, site):
    def upstream(tag):
        return root.parent / ("2026-12-18-systems-" + tag) / "issued"
    donors = root.parent / "2026-11-30-smad-transfer-v2/donors"
    inputs = root.parent / "2026-12-18-systems-protein-transfer-inputs/inputs"
    files = dict(hartmann=donors / "donor-rpkm.csv",
                 freiburg=donors / "GSE210499_count_MCF10A_RNA_seq_MCF10A_RNA_seq.txt.gz",
                 map=root / "crosswalk.json", metadata=upstream("atlas") / "metadata.npz",
                 hgnc=root.parent / "2026-12-18-systems-cell/sources/hgnc_complete_set.txt",
                 rna_lifetime=upstream("stability") / "stability.npz",
                 architecture=upstream("architecture") / "architecture.npz")
    if site in SITE:
        files.update(inputs=inputs / "issued.json", rna=inputs / (site+".npz"),
                     reference=upstream("reference-genes") / "issued.json",
                     hrt=upstream("reference-genes") / "reference.npz",
                     clocks=upstream("response-clock") / "clocks.npz")
    return files


def authenticate(files, site):
    inputs = {k: digest(v) for k, v in files.items()}
    for key in PINS.keys() & inputs.keys():
        if PINS[key] != inputs[key]:
            raise ValueError("Unexpected source " + key)
    if site in SITE:
        for key, parent, index in (("rna", "inputs", "inputs"), ("hrt", "reference", "files")):
            hashes = json.loads(files[parent].read_bytes())[index]
            if inputs[key] != hashes[site if key == "rna" else files[key].name]:
                raise ValueError("Unregistered per-program packet")
    code = {k: digest(REPO / k) for k in CODE}
    if code[CODE[0]] != PLAN:
        raise ValueError("Changed timing registration")
    return inputs, code


def sources(files):
    with np.load(files["metadata"]) as f, files["hgnc"].open() as stream:
        genes, chrom = f["genes"], f["chromosome"]
        if len(genes) != 19301 or not np.array_equal(np.unique(genes), genes):
            raise ValueError("Invalid 622 order")
        ids = identities(genes, f["ensembl"], csv.DictReader(stream, delimiter="\t"))
    with files["hartmann"].open() as f:
        high, low = hartmann(f, ids, len(genes))
    with gzip.open(files["freiburg"], "rt") as f:
        second = freiburg(f, json.loads(files["map"].read_bytes()), ids, len(genes))
    with np.load(files["rna_lifetime"]) as f, np.load(files["architecture"]) as g:
        np.testing.assert_equal(genes, f["genes"])
        np.testing.assert_equal(genes, g["genes"])
        lifetime, span = f["rna_half_min"], g["genomic_span_nt"]
    def band(x, limit):
        return np.where(np.isnan(x), 2, (x >= limit).astype(int))
    group = 3*band(lifetime, 240.) + band(span, 50_000.)
    annotation = np.column_stack((np.nan_to_num(np.log2(lifetime/240.)), np.nan_to_num(np.log2(span/50_000.)),
                                  np.isnan(lifetime), np.isnan(span)))
    counts = dict(coding=len(genes), stable=len(ids), hartmann=int(np.isfinite(high[:,0,0]).sum()),
                  freiburg=int(np.isfinite(second[:,0,0]).sum()))
    return genes, (chrom, group, annotation), [high, second], low, counts


def save(path, **arrays):
    with path.open("xb") as sink:
        np.savez_compressed(sink, **arrays)
    with np.load(path) as check:
        for k, v in arrays.items():
            np.testing.assert_array_equal(v, check[k])
    return digest(path)


def record(path, document):
    with path.open("x") as f:
        print(json.dumps(document, indent=2, allow_nan=False), file=f)
    print(path.name, digest(path), flush=True)


def issue(root, site):
    output = root / "issued"
    files = paths(root, site)
    target = output / (site+".npz")
    details = output / (site+"_history.npz")
    receipt = output / (site+".json")
    sys.addaudithook(guard([*files.values(), target, details, receipt]))
    resources()
    inputs, code = authenticate(files, site)
    genes, covariates, raw, low, count = sources(files)
    donors = [standard(x) for x in raw]
    with np.load(files["rna"]) as f, np.load(files["hrt"]) as g, np.load(files["clocks"]) as c:
        for packet in (f, g, c):
            np.testing.assert_array_equal(packet["genes"], genes)
        np.testing.assert_equal(f["chromosome"], covariates[0])
        np.testing.assert_equal(f["minutes"], [1440])
        rna, valid = f["rna"], f["valid"]
        np.testing.assert_equal(np.isfinite(rna), valid)
        np.testing.assert_equal(g["names"][0], "gene")
        reference = g["flags"][:, 0]
        location, sd = c["location"], c["sd"]
    fitted = learners(donors, covariates[2])
    timing, info = fractions(donors, rna, covariates, fitted, standard(low))
    forecasts, meta = translate(timing, rna, reference, location, sd)
    if tuple(forecasts) != METHODS:
        raise ValueError("Incorrect roster")
    protein = np.stack(list(forecasts.values()))
    if (protein.shape != (20, 19301) or not np.isfinite(protein).all() or protein[:, ~valid].any()
            or authenticate(files, site) != (inputs, code)):
        raise ValueError("Incomplete or inconsistent forecasts")
    roster = save(target, genes=genes, minutes=np.array([1440]), valid=valid, names=np.array(NAMES),
                  protein=protein)
    history = save(details, genes=genes, minutes=np.array(CLOCK), names=np.array(list(timing)),
                   fractions=np.stack(list(timing.values())), endpoint=meta.pop("endpoint"))
    record(receipt, dict(study=736, site=site, plan=PLAN, code=code, inputs=inputs, counts=count,
                         timing=info, readout=meta, valid=int(valid.sum()),
                         files={target.name: roster, details.name: history}))


def lock(root):
    output = root / "issued"
    files, sites = {}, {}
    for site in SITE:
        receipt = output / (site+".json")
        note = json.loads(receipt.read_bytes())
        if note["site"] != site or note["plan"] != PLAN or note["code"] != {k: digest(REPO / k) for k in CODE}:
            raise ValueError("Mixed protocol")
        sites[site] = digest(receipt)
        for key, pin in note["files"].items():
            if digest(output / key) != pin:
                raise ValueError("Changed forecast")
            files[key] = pin
    record(output / "issued.json", dict(study=736, nominee=PRIMARY, plan=PLAN, methods=NAMES,
                                       sites=sites, code=note["code"], files=files))


if __name__ == "__main__":
    base, key = Path(sys.argv[1]).resolve(), sys.argv[2]
    if key in SITE:
        issue(base, key)
    elif key == "lock":
        lock(base)
    else:
        raise ValueError("Unknown program")
