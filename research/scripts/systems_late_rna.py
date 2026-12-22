"""Study 720. Cross-fit missing-history RNA forecasts on historical sources only."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import sys
import warnings

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts import systems_polymerase_controls as nuclear
from scripts.systems_promoters_issue import REPO, digest, guard, resources
from vhcell.systems_cell import CLOCKS

PLAN = "f9a471854c3b94e46e389e5de4440287b0b22987e2f2452974cc3b3e693d0425"
CODE = (*nuclear.CODE, "scripts/systems_late_rna.py", "tests/test_systems_late_rna.py",
        "docs/repeat_systems_late_rna_plan.md")
PINS = {
    "axis": nuclear.AXIS,
    "nuclear": nuclear.SOURCE,
    "wide": "c8aef4ded3992fa7aadbc75e151fa9bc030205db67333cf9684020f6a2f75d0e",
    "architecture": "1e921e3f69e4e3dd9ffb27e7ba87add21f6e9d7a7341002b75b78caba486350b",
    "matrix": "00b6b80dcf68f6b8140275b7759175012d6c9c2f5bd2a6d0fb57f282fad26032",
    "platform": "89c1294a9b4cd6c5e6a606858d8275f3e1a25bdd0f65f19d29dfda630ea52300",
    "hgnc": "1198dc233e5c29c7579b393e87b40865147b8557847745268ab18e774949acc2",
}
ANCHORS = (20, 40, 60, 120, 240, 480, 1440)
HOURS = (0, 1, 4, 8, 13, 18, 24)
FITTED = ("late_masked", "late_natural", "late_no_nuclear", "late_no_waters",
          "late_no_exons", "late_permuted", "late_ridge", "late_trees")
NAMES = (*FITTED, "late_exon_hold", "late_waters_hold", "late_zero")
PRIVATE = ("late_waters_full",)


def mapping(paths):
    """Match the historical versionless RefSeq rule before coding-gene restriction."""
    symbols = defaultdict(set)
    with gzip.open(paths["hgnc"], "rt") as source:
        for record in csv.DictReader(source, delimiter="\t"):
            if record["status"] == "Approved":
                for acc in record["refseq_accession"].split("|"):
                    if acc.strip():
                        symbols[acc.strip().split(".")[0]].add(record["symbol"])
    probes = {}
    with gzip.open(paths["platform"], "rt", errors="replace") as platform:
        for line in platform:
            if "table_begin" in line:
                break
        for row in csv.DictReader(platform, delimiter="\t"):
            if row["ID"].startswith("!"):
                break
            matches = symbols.get(row["GB_ACC"].split(".")[0], set())
            if len(matches) == 1 and "PTGS2" not in matches:
                probes[row["ID"]] = next(iter(matches))
    return probes


def probe_values(source, probes, genes, clocks):
    """Select genes before converting any measurement, and read only allowed columns."""
    rows = csv.reader(source, delimiter="\t")
    ids = [f"GSM{x}" for x in range(392159, 392180)]
    labels = [f"{t}hr treatment" if t else "untreated control" for t in HOURS]
    expected = {"!Series_geo_accession": ["GSE15668"], "!Sample_geo_accession": ids,
                "!Sample_title": [f"{txt}, rep{i}" for txt in labels for i in (1, 2, 3)]}
    for row in rows:
        if row and row[0] in expected and row[1:] != expected.pop(row[0]):
            raise ValueError("Invalid clock or sample identity")
        if row == ["!series_matrix_table_begin"]:
            break
    if expected or next(rows, []) != ["ID_REF", *ids]:
        raise ValueError("Invalid matrix header")
    index = {name: i for i, name in enumerate(genes)}
    cols = [3 * h + 1 + r for h in clocks for r in range(3)]
    owner, values = [], []
    for row in rows:
        if row == ["!series_matrix_table_end"]:
            break
        i = index.get(probes.get(row[0]))
        if i is not None:
            owner.append(i)
            values.append([float(row[c]) if row[c].strip().lower() not in ("", "null", "na", "nan")
                           else np.nan for c in cols])
    else:
        raise ValueError("Truncated source")
    return np.array(owner, dtype=int), np.asarray(values).reshape(-1, len(clocks), 3)


def collapse(owner, n, changes):
    """Median across available probes. All required arrays must exist within a probe."""
    sizes = np.bincount(owner, minlength=n)
    order = np.argsort(owner, kind="stable")
    starts = sizes.cumsum() - sizes
    out = np.full((n, *changes.shape[1:]), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all missing probes stay missing
        for width in np.unique(sizes[sizes > 0]):
            use = np.flatnonzero(sizes == width)
            ids = order[starts[use, None] + np.arange(width)]
            out[use] = np.nanmedian(changes[ids], axis=1)
    return out


def early(source, probes, genes):
    owner, arrays = probe_values(source, probes, genes, range(4))
    # First contrast uses all three measurements and is reserved for direct carry.
    means = [arrays.mean(2)] + [arrays[:, :, np.arange(3) != r].mean(2) for r in range(3)]
    stacked = np.stack(means, axis=1)
    curves = collapse(owner, len(genes), stacked[:, :, 1:] - stacked[:, :, :1])
    return curves[:, 0], curves[:, 1:].transpose(1, 0, 2)


def future(source, probes, training_genes):
    owner, arrays = probe_values(source, probes, training_genes, (0, 4, 5, 6))
    changes = collapse(owner, len(training_genes), arrays[:, 1:] - arrays[:, :1])
    return changes.transpose(2, 0, 1)


def shuffle(chromosome, support):
    rng = np.random.default_rng(720)
    order = np.arange(len(chromosome))
    for chrom, known in sorted(set(zip(chromosome, support))):
        group = np.flatnonzero((chromosome == chrom) & (support == known))
        order[group] = rng.permutation(group)
    return order


def hold(curves, clocks):
    """Carry earlier finite measurements, with zero before the first measurement."""
    out = np.zeros((len(CLOCKS), len(curves)))
    for minute, value in zip(clocks, curves.T, strict=True):
        known = np.isfinite(value)
        out[np.ix_(np.asarray(CLOCKS) >= minute, known)] = value[known]
    return out


def features(pair, pol, hist, waters, arch, at):
    """Build the design by assay. Current exons are always hidden from predictors."""
    e, i, proximal, distal = pair["log2fc"]
    exon = np.flatnonzero(np.asarray(ANCHORS[:-1]) < at) + 1
    intron = np.flatnonzero(np.asarray(ANCHORS[:-1]) <= at) + 1

    def harvest(ch, columns, changes):
        cols = [pair["baseline"][ch], np.log1p(pair["retained"][ch]), changes]
        if len(columns):
            cols.extend([np.sqrt(pair["variance"][ch, :, columns[-1]]), pair["mad"][ch, :, columns[-1]]])
        block = np.column_stack(cols)
        block[~np.isfinite(pair["baseline"][ch])] = np.nan
        return block

    windows = []
    for bank, indices in ((pol, (0, 1, 3)), (hist, (0,))):
        times = np.unique(bank["minutes"])[1:]
        for j in indices:
            base = (bank["counts"][j, :, :2] * (15.e6 / bank["depth"][:2])).mean(1)
            windows.extend((np.log1p(bank["length"][j]), np.log1p(base),
                            bank["log2fc"][j][:, times <= at]))
    return dict(E=harvest(0, exon, e[:, exon]),
                I=harvest(1, intron, np.column_stack((i[:, intron], proximal[:, intron] - distal[:, intron]))),
                N=np.column_stack(windows), W=waters[:, np.array([60, 240, 480]) <= at], A=arch)


def design(blocks, y, train, test, hours, augment):
    """Expand training genes by clock and mask pattern while preserving split identity."""
    count = len(hours) if hours is not None else 1
    if y.shape != (len(train), count) or np.intersect1d(train, test).size:
        raise ValueError("Labels must exactly match training rows and exclude held genes")
    finite = np.isfinite(y)
    if not finite.any(0).all():
        raise ValueError("A training clock has no eligible labels")
    response = (y - np.nanmedian(y, axis=0)).T.ravel()
    valid = finite.T.ravel()
    covariates = np.column_stack(tuple(blocks.values()))
    query = covariates[test]
    fit = np.tile(covariates[train], (count, 1))
    if hours is not None:
        fit = np.column_stack((fit, np.repeat(np.log2(hours), len(train))))
        query = np.column_stack((query, np.full(len(test), np.log2(24.))))
    fit, response = fit[valid], response[valid]
    if augment:
        eligible = np.flatnonzero(finite.any(axis=1))
        pattern = np.full(len(train), -1)
        pattern[np.random.default_rng(720).permutation(eligible)] = np.arange(len(eligible)) % 4
        assignment = np.tile(pattern, count)[valid]
        copied = fit.copy()
        start = 0
        for key, block in blocks.items():
            stop = start + block.shape[1]
            mask = [i for i, group in enumerate(("E", "EI", "W", "EIW")) if key in group]
            copied[np.isin(assignment, mask), start:stop] = np.nan
            start = stop
        fit, response = np.vstack((fit, copied)), np.tile(response, 2)

    def flags(x):
        if np.isinf(x).any():
            raise ValueError("Infinite source feature")
        return np.column_stack((np.nan_to_num(x), np.isnan(x)))
    return flags(fit), response, flags(query)


def predictor(mode):
    if mode == "late_ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=256.))
    if mode == "late_trees":
        return ExtraTreesRegressor(n_estimators=40, max_features=.5, min_samples_leaf=24,
                                   random_state=720, n_jobs=1)
    return HistGradientBoostingRegressor(loss="absolute_error", max_iter=48, learning_rate=.075,
                                         max_leaf_nodes=12, max_bins=64, min_samples_leaf=96,
                                         l2_regularization=3., early_stopping=False, random_state=720)


def rotation(pair, pol, hist, waters, arch, train, test, singles, later, permutation):
    """Return one completely independent column rotation for the outer test chromosomes."""
    perm_train = np.searchsorted(train, permutation[train])
    np.testing.assert_array_equal(train[perm_train], permutation[train])
    estimates = np.full((len(FITTED), len(test), len(ANCHORS)), np.nan)
    removed = {"late_no_nuclear": "N", "late_no_waters": "W", "late_no_exons": "E"}
    for j, at in enumerate(ANCHORS):
        blocks = features(pair, pol, hist, waters, arch, at)
        late = at == 1440
        hours = HOURS[4:] if late else None
        targets = later if late else singles[:, [j + 1]]
        for k, mode in enumerate(FITTED):
            if late and mode == "late_no_waters":
                estimates[k, :, j] = estimates[k, :, j - 1]
                continue
            resources()
            design_blocks = {key: block for key, block in blocks.items() if key != removed.get(mode)}
            y = targets
            if mode == "late_permuted":
                design_blocks["W"] = blocks["W"][permutation]
                if late:
                    y = targets[perm_train]
            augment = mode not in ("late_natural", "late_ridge", "late_trees")
            x, response, query = design(design_blocks, y, train, test, hours, augment)
            estimates[k, :, j] = predictor(mode).fit(x, response).predict(query)
            del x, response, query
        print("anchor", at, "training", np.isfinite(targets).sum(0).tolist(), flush=True)
    if not np.isfinite(estimates).all():
        raise ValueError("Incomplete fitted output")
    return estimates


def paths(base, privileged):
    def parent(name):
        return base / ("2026-12-18-systems-" + name) / "issued"
    historical = base.parent / "source-archives/2026-11-27-reentry-expression"
    files = dict(axis=parent("atlas") / "metadata.npz", matrix=historical / "waters-matrix.gz",
                 platform=historical / "waters-platform.gz", hgnc=historical / "hgnc.tsv")
    if not privileged:
        pol = parent("polymerase")
        files.update(nuclear=pol / "issued.json", polymerase=pol / "polymerase.npz",
                     histone=pol / "histone.npz", wide=parent("harvests-wide") / "issued.json",
                     harvests=parent("harvests-wide") / "harvests.npz",
                     architecture=parent("architecture") / "issued.json",
                     mane=parent("architecture") / "architecture.npz")
    return files


def authenticate(files):
    inputs = {k: digest(path) for k, path in files.items()}
    for key in inputs.keys() & PINS.keys():
        if inputs[key] != PINS[key]:
            raise ValueError("Input changed at " + key)
    for key, parent in (("harvests", "wide"), ("mane", "architecture"),
                        ("polymerase", "nuclear"), ("histone", "nuclear")):
        if key in inputs:
            receipt = json.loads(files[parent].read_bytes())
            if inputs[key] != receipt["files"][files[key].name]:
                raise ValueError("Prior packet mismatch")
    code = {k: digest(REPO / k) for k in CODE}
    if code[CODE[-1]] != PLAN:
        raise ValueError("Changed registration")
    return inputs, code


def harvests(file, genes, chrom):
    # No full-cohort estimate is loaded. Each model sees only its own pair and label column.
    with np.load(file) as bank:
        for key, expected in dict(genes=genes, chromosome=chrom, minutes=[0, *ANCHORS[:-1]],
                                  channels=["exon", "intron", "proximal", "distal"],
                                  samples=np.array([f"GSM{i}" for i in range(601318, 601339)]).reshape(7, 3)).items():
            np.testing.assert_array_equal(bank[key], expected)
        retained = bank["retained"]
        pairs = {key: bank["pair_" + key] for key in ("log2fc", "variance", "mad", "baseline")}
        singles = bank["single_log2fc"][:, 0].copy()
    ok = retained[:2] >= 4
    np.testing.assert_array_equal(np.isfinite(singles), np.broadcast_to(ok[0, :, None], singles.shape))
    for block in pairs.values():
        legal = ok if block.ndim == 3 else ok[:, :, None]
        np.testing.assert_array_equal(np.isfinite(block[:, :2]), np.broadcast_to(legal, block[:, :2].shape))
    return retained, pairs, singles


def ordinary(files, genes, chrom, probes):
    with np.load(files["mane"]) as architecture:
        np.testing.assert_array_equal(genes, architecture["genes"])
        values = architecture["features"]
        arch = np.column_stack((architecture["valid"], np.log1p(values[:, :8]), values[:, 8:10]))
    banks, errors = [], {}
    for label in nuclear.SOURCE_LAYOUT:
        with np.load(files[label]) as packet:
            bank = dict(packet)
        errors[label] = nuclear.verify(bank, genes, label)
        banks.append(bank)
    pol, hist = banks
    retained, pairs, singles = harvests(files["harvests"], genes, chrom)
    with gzip.open(files["matrix"], "rt") as source:
        direct, prefix = early(source, probes, genes)
    water = np.isfinite(direct).all(1) & np.isfinite(prefix).all(axis=(0, 2))
    order = shuffle(chrom, water)
    groups = nuclear.folds(chrom)
    np.testing.assert_array_equal(chrom[order], chrom)
    np.testing.assert_array_equal(water[order], water)
    support = dict(genes=genes, chromosome=chrom, fold=groups, permutation=order, waters=water,
                   exon=retained[0] >= 4, intron=retained[1] >= 4,
                   nuclear=(pol["length"][[0, 1, 3]] > 0).any(0) | (hist["length"][0] > 0))
    predicted = np.full((len(FITTED), len(genes), len(ANCHORS)), np.nan)
    for h in range(4):
        resources()
        train, test = np.flatnonzero(groups != h), np.flatnonzero(groups == h)
        with gzip.open(files["matrix"], "rt") as source:
            later = future(source, probes, genes[train])
        estimates = []
        for r in range(3):
            print("fold", h, "rotation", r, "held", len(test), flush=True)
            pair = {k: v[r] for k, v in pairs.items()}
            pair["retained"] = retained
            estimates.append(rotation(pair, pol, hist, prefix[r], arch, train, test,
                                      singles[r, train], later[r], order))
        predicted[:, test] = np.mean(estimates, axis=0)
        del later, estimates
    if not np.isfinite(predicted).all():
        raise ValueError("Missing chromosome groups")
    exon = pairs["log2fc"][:, 0, :, 1:].mean(0)
    rna = np.stack([*(hold(values, ANCHORS) for values in predicted),
                    hold(exon, ANCHORS[:-1]), hold(direct, [60, 240, 480]),
                    np.zeros((len(CLOCKS), len(genes)))])
    return rna, support, errors


def save(path, contents):
    with path.open("xb") as f:
        np.savez_compressed(f, **contents)
    with np.load(path, allow_pickle=False) as f:
        for key, value in contents.items():
            np.testing.assert_array_equal(value, f[key])
    return digest(path)


def issue(root, privileged=None):
    """The privileged comparison runs in a distinct process after the ordinary bank is frozen."""
    out = root / "issued"
    if privileged is not None and not privileged:
        raise ValueError("Empty receipt")
    files = paths(root.parent, privileged)
    names = PRIVATE if privileged else NAMES
    packet = out / ("privileged.npz" if privileged else "forecasts.npz")
    receipt = out / ("privileged.json" if privileged else "issued.json")
    ordinary_files = [out / name for name in ("issued.json", "forecasts.npz", "support.npz")]
    sys.addaudithook(guard([*files.values(), *ordinary_files, packet, receipt, *(REPO / k for k in CODE)]))
    inputs, code = authenticate(files)
    with np.load(files["axis"]) as axis:
        genes, chrom = axis["genes"], axis["chromosome"]
    if genes.shape != (19301,) or len(set(genes)) != len(genes) or chrom.shape != genes.shape:
        raise ValueError("Invalid roster")
    probes = mapping(files)
    record = dict(study=720, plan=PLAN, code=code, inputs=inputs, methods=names, minutes=CLOCKS,
                  axis=inputs["axis"], files={})
    if privileged:
        if digest(ordinary_files[0]) != privileged:
            raise ValueError("The ordinary release must be pinned first")
        earlier = json.loads(ordinary_files[0].read_bytes())
        if (earlier["code"] != code or earlier["methods"] != list(NAMES)
                or earlier["files"] != {path.name: digest(path) for path in ordinary_files[1:]}):
            raise ValueError("Ordinary release changed")
        record["ordinary"] = privileged
        with gzip.open(files["matrix"], "rt") as source:
            owner, all_times = probe_values(source, probes, genes, range(len(HOURS)))
        mean = all_times.mean(2)
        direct = collapse(owner, len(genes), mean[:, 1:] - mean[:, :1])
        rna = hold(direct, 60 * np.asarray(HOURS[1:]))[None]
    else:
        if out.exists():
            raise FileExistsError(out)
        rna, support, errors = ordinary(files, genes, chrom, probes)
        record.update(nominee=NAMES[0], wide=inputs["wide"], source=inputs["nuclear"],
                      architecture=inputs["architecture"], input_errors=errors,
                      coverage={k: int(v.sum()) for k, v in support.items() if v.dtype == bool})
    if (rna.shape != (len(names), len(CLOCKS), len(genes)) or not np.isfinite(rna).all()
            or rna[:, 0].any() or authenticate(files) != (inputs, code)):
        raise ValueError("Forecast or source validation failed")
    if not privileged:
        out.mkdir()
        record["files"]["support.npz"] = save(out / "support.npz", support)
    record["files"][packet.name] = save(packet, dict(genes=genes, minutes=np.asarray(CLOCKS),
                                                     names=np.asarray(names), rna=rna))
    record["shape"] = rna.shape
    with receipt.open("x") as f:
        print(json.dumps(record, indent=2, allow_nan=False), file=f)
    print("Issued", digest(receipt), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--privileged", metavar="ORDINARY_SHA256")
    args = parser.parse_args()
    issue(args.root.resolve(), args.privileged)
