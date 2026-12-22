"""Study 654. Transfer apparent protein turnover times to the 622 gene axis."""
from collections import defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path
import statistics
import sys
import warnings

import numpy as np
from scipy.stats import spearmanr


SITES = ("dalian", "munich", "madrid", "dundee")
ATLAS = "76e14ddd6fca9a825ed1c05b23a8cd18686de99632b64228cc871156573efd62"
ARCHIVE = "849ae21aff990fa5c589e2d95769337807ab26d97901a162f7c067caf8493118"
ORIGINALS = "959f69f963a5fbfc6bb2f07754e87c1cfc1f3d5e46f4ee1b276bea1d58024834"
PLAN = "2920b59ccedc66bcac53d3a0f60763e8176bd4397a04707f4e114bbd48924e5d"
REPO = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified(path, pin):
    if digest(path) != pin:
        raise ValueError(f"Hash mismatch for {path.name}")
    return path


def sources(base):
    """Authenticate all inputs before decoding any measurement arrays."""
    atlas = base / "2026-12-18-systems-atlas/issued"
    inventory = base / "2026-12-08-repeat-protein-16h-transfer/atlas.json"
    previous = REPO / "results/repeat_turnover_reliability.json"
    study = json.loads(verified(atlas / "issued.json", ATLAS).read_bytes())
    original = json.loads(verified(previous, ORIGINALS).read_bytes())["sites"]
    archive = json.loads(verified(inventory, ARCHIVE).read_bytes())["sources"]
    meta = verified(atlas / "metadata.npz", study["files"]["metadata.npz"])
    paths = {}
    for site in SITES:
        for role in ["local", "truth"]:
            name = f"{site}_{role}.npz"
            [(path, pin)] = [(Path(p), h) for p, h in archive.items() if Path(p).name == name]
            if pin != original[site]["originals"][name]:
                raise ValueError("Source inventories disagree")
            paths[name] = verified(base / path.parent.name / name, pin)
    return meta, paths


def row_median(x):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
        return np.nanmedian(x, axis=1)


def fractions(axis, local, truth):
    ids, role, symbols = (local[k] for k in ("ids", "anchor", "gene"))
    a, b = local["late_cal"], truth["late"]
    if (len(set(ids)) != len(ids) or not np.array_equal(ids, truth["ids"])
            or a.shape != b.shape or a.ndim != 2 or a.shape[0] != len(ids)
            or symbols.shape != ids.shape or role.shape != ids.shape or role.dtype != bool):
        raise ValueError("Unexpected rows or identities")
    if not np.array_equal(local.get("physical"), truth.get("physical")):
        raise ValueError("Physical order differs")
    if not (np.isnan(a[~role]).all() and np.isnan(b[role]).all()):
        raise ValueError("Late measurement appears outside its archive partition")
    late = np.where(role[:, None], a, b)
    if np.any((late < 0) | (late > 1)):
        raise ValueError("Invalid old fraction")

    positions = {g:i for i,g in enumerate(axis)}
    grouped = defaultdict(list)
    for i, symbol in enumerate(symbols):
        if symbol.strip() in positions:
            grouped[positions[symbol.strip()]].append(i)
    output = np.full(len(axis), np.nan)
    count = np.zeros(len(axis), np.int16)
    duplicates = 0
    for j, rows in grouped.items():
        if len(set(role[rows])) != 1:
            raise ValueError("Same gene across archive roles")
        # NaNs compare unequal in np.unique(axis=0). Use a sentinel outside [0,1].
        unique = np.unique(np.nan_to_num(late[rows], nan=-1.), axis=0)
        duplicates += len(rows) - len(unique)
        unique[unique < 0] = np.nan
        available = np.isfinite(unique).any(0)
        count[j] = available.sum()
        if count[j]:
            output[j] = np.median(np.nanmedian(unique[:, available], axis=0))
    info = dict(rows=len(ids), unmatched_rows=len(ids)-sum(map(len, grouped.values())),
                matched_symbols=len(grouped), duplicate_vectors=duplicates,
                observed=int(np.isfinite(output).sum()),
                endpoints=int(np.isin(output, [0.,1.]).sum()))
    return output, count, info


def time_min(old24):
    valid = (old24 > 0) & (old24 < 1)
    times = np.full(old24.shape, np.nan)
    times[valid] = -1440. / np.log2(old24[valid])
    return times


def project(raw, native):
    x, y = np.log2(raw), np.log2(native)
    shared = np.flatnonzero(np.isfinite(x) & np.isfinite(y))
    info = dict(overlap=len(shared))
    abstain = np.full_like(x, np.nan)
    if len(shared) < 20:
        return abstain, abstain.copy(), info
    ordered = shared[np.argsort(x[shared], kind="stable")]
    bins = np.array([(np.median(x[idx]), np.median(y[idx]))
                     for idx in np.array_split(ordered, 10)])
    slopes = [(v-b)/(u-a) for (a,b), (u,v) in combinations(bins, 2) if u != a]
    if not slopes or np.median(slopes) <= 0:
        return abstain, abstain.copy(), info
    slope = float(np.median(slopes))
    low, high = np.quantile(y[shared], [.01,.99])
    intercept = np.median(y[shared] - slope*x[shared])
    shift = np.median(y[shared] - x[shared])
    info.update(slope=slope, intercept=float(intercept), shift=float(shift),
                low=float(low), high=float(high))
    return (np.exp2(np.clip(intercept+slope*x, low, high)),
            np.exp2(np.clip(shift+x, low, high)), info)


def pool(old24, site_min, columns=(0,1,2)):
    """Keep the first eligible vote for each exact fraction coincidence."""
    keep = np.zeros((len(old24), 3), bool)
    for j in columns:
        repeated = ((old24[:,:3] == old24[:,j,None]) & keep).any(axis=1)
        keep[:,j] = np.isfinite(site_min[:,j]) & ~repeated
    votes = np.where(keep, site_min[:,:3], np.nan)
    combined = np.exp2(row_median(np.log2(votes)))
    # Retain exact one-source projections, avoiding round-trip noise.
    one = keep.sum(axis=1) == 1
    combined[one] = np.nansum(votes[one], axis=1)
    return combined, keep


def fallback(primary, extra):
    return np.where(np.isfinite(primary), primary, extra)


def combine(old24, site_min, native, modeled):
    external, keep = pool(old24, site_min)
    count = keep.sum(1)
    primary = fallback(native, external)
    strata = keep @ np.array([1,2,4]) + 8*modeled
    shuffled = primary.copy()
    rng = np.random.default_rng(654)
    for group in np.unique(strata):
        rows = np.flatnonzero((strata == group) & ~np.isfinite(native) & np.isfinite(external))
        shuffled[rows] = rng.permutation(primary[rows])
    sensitivity = np.column_stack([fallback(native, pool(old24, site_min,
                                    [k for k in range(3) if k != j])[0]) for j in range(3)])
    return dict(external_min=external, source_count=count, used=keep,
                protein_half_min=primary, protein_shuffle_min=shuffled,
                with_dundee_min=fallback(primary, site_min[:,3]),
                two_min=fallback(native, np.where(count >= 2, external, np.nan)),
                without_min=sensitivity)


def fit_all(raw, native):
    calibrated, shifted, parameters = zip(*(project(x,native) for x in raw.T))
    return np.column_stack(calibrated), np.column_stack(shifted), dict(zip(SITES, parameters))


def crossfit(old24, native, chromosome):
    raw = time_min(old24)
    estimates = {}
    for group in np.unique(chromosome[np.isfinite(native)]):
        held = chromosome == group
        test = held & np.isfinite(native)
        train = np.where(held, np.nan, native)
        site, shift, _ = fit_all(raw, train)
        rows = dict(combined=pool(old24[test], site[test])[0],
                    unit=pool(old24[test], shift[test])[0],
                    raw=pool(old24[test], raw[test])[0],
                    median=np.full(test.sum(), np.exp2(np.nanmedian(np.log2(train)))))
        for j, name in enumerate(SITES):
            rows[name], rows[name+"_unit"], rows[name+"_raw"] = site[test,j], shift[test,j], raw[test,j]
        for name, pred in rows.items():
            estimates.setdefault(name, np.full(len(native), np.nan))[test] = pred
    return estimates


def performance(native, estimate, median, chromosome):
    truth = np.log2(native)
    residual = np.log2(estimate) - truth
    absolute = np.abs(residual)
    baseline = np.abs(np.log2(median) - truth)
    gain = baseline - absolute
    omitted = [float(gain[chromosome != c].mean()) for c in np.unique(chromosome)
               if np.any(chromosome != c)]
    rho = None
    if np.ptp(native) and np.ptp(estimate):
        rho = float(spearmanr(native, estimate).statistic)
    return dict(n=len(native), mae=float(absolute.mean()), medae=float(np.median(absolute)),
                bias=float(residual.mean()), within_two=float(np.mean(absolute <= 1)),
                spearman=rho, median_mae=float(baseline.mean()),
                day_mae=float(np.abs(np.log2(1440) - truth).mean()),
                gain_vs_median=float(gain.mean()), omission_min=min(omitted, default=None),
                omission_max=max(omitted, default=None))


def fidelity(native, cross, chrom, bank, modeled):
    summary = {}
    for name in (*SITES, "combined"):
        passed = np.isfinite(native) & np.isfinite(cross[name])
        panels = {name:passed}
        if name == "combined":
            panels.update(modeled=passed & modeled, outside=passed & ~modeled)
            for i in [1,2,3]:
                panels[f"support_{i}"] = passed & (bank["source_count"] == i)
        for label, rows in panels.items():
            summary[label] = {}
            for method in ["calibrated","unit","raw"]:
                key = name if method == "calibrated" else (method if name == "combined" else name+"_"+method)
                if rows.any():
                    summary[label][method] = performance(native[rows],cross[key][rows],
                                                         cross["median"][rows],chrom[rows])
    return summary


def recheck(axis, local, truth, fractions24, counts):
    """Literal set and physical-sample reduction with separately reconstructed rows."""
    by_gene = defaultdict(set)
    for symbol, row in zip(local["gene"], np.fmax(local["late_cal"], truth["late"])):
        by_gene[symbol.strip()].add(tuple(None if np.isnan(v) else v for v in row))
    for j,g in enumerate(axis):
        samples = []
        for sample in zip(*by_gene.get(g, ())):
            observed = [value for value in sample if value is not None]
            if observed:
                samples.append(statistics.median(observed))
        if (counts[j] != len(samples) or
            (fractions24[j] != statistics.median(samples) if samples else not np.isnan(fractions24[j]))):
            raise AssertionError("Physical aggregation changed")


def audit_map(raw, native, expected):
    """Independently fit the log map using a sorted list and explicit bin sizes."""
    pairs = sorted(((np.log2(t), np.log2(measured)) for t, measured in zip(raw, native)
                    if np.isfinite(t) and np.isfinite(measured)), key=lambda pair: pair[0])
    if len(pairs) < 20:
        if np.isfinite(expected).any():
            raise AssertionError("Insufficient calibration")
        return 0.
    q, remainder = divmod(len(pairs), 10)
    bins = []
    pos = 0
    for i in range(10):
        end = pos + q + int(i < remainder)
        bins.append(tuple(map(statistics.median, zip(*pairs[pos:end]))))
        pos = end
    slopes = [(b[1]-a[1])/(b[0]-a[0]) for a in bins for b in bins if b[0] > a[0]]
    if not slopes or statistics.median(slopes) <= 0:
        if np.isfinite(expected).any():
            raise AssertionError("Missing or negative slope")
        return 0.
    slope = statistics.median(slopes)
    bias = statistics.median([y - slope*x for x, y in pairs])
    lo, hi = np.percentile([y for _, y in pairs], [1,99])
    checked = np.clip(np.log2(raw)*slope + bias, lo, hi)
    np.testing.assert_allclose(checked, np.log2(expected), atol=1e-10, rtol=0.)
    return float(np.nanmax(np.abs(checked-np.log2(expected))))


def save_json(path, record):
    with path.open("x") as f:
        json.dump(record, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def issue(base, destination):
    verified(REPO / "docs/systems_protein_clocks_plan.md", PLAN)
    meta, inputs = sources(base)
    with np.load(meta, allow_pickle=False) as archive:
        genes, chrom, modeled, native = (archive[k] for k in
            ["genes","chromosome","modeled","protein_half_min"])
    if (len(genes) != 19301 or len(set(genes)) != len(genes) or modeled.sum() != 6486
            or np.isfinite(native).sum() != 4371 or np.any(native <= 0) or np.any(np.isinf(native))):
        raise ValueError("Unexpected 622 roster or clocks")

    old24 = np.full((len(genes), 4), np.nan)
    physical = np.zeros_like(old24, dtype=np.int16)
    recorded = {}
    for j, site in enumerate(SITES):
        with (np.load(inputs[f"{site}_local.npz"]) as local,
              np.load(inputs[f"{site}_truth.npz"]) as truth):
            old24[:,j], physical[:,j], recorded[site] = fractions(genes, local, truth)
            recheck(genes, local, truth, old24[:,j], physical[:,j])
    raw = time_min(old24)
    site_min, shifted, parameters = fit_all(raw, native)
    fit_gap = max(audit_map(raw[:,j],native,site_min[:,j]) for j in range(4))
    inverse_gap = float(np.nanmax(np.abs(old24 - np.exp2(-1440./raw))))
    if inverse_gap > 1e-12:
        raise AssertionError("Could not recover measured fractions")
    bank = combine(old24, site_min, native, modeled)
    primary = bank["protein_half_min"]
    external = bank["external_min"]
    available = np.isfinite(native)
    added = ~available & np.isfinite(primary)
    bank["unit_min"] = fallback(native, pool(old24, shifted)[0])
    for key in ["protein_half_min", "protein_shuffle_min", "with_dundee_min", "unit_min", "two_min"]:
        v = bank[key]
        if v[available].tobytes() != native[available].tobytes() or np.isinf(v).any() or np.any(v <= 0):
            raise AssertionError("Native clock changed or invalid time")
    np.testing.assert_array_equal(np.isfinite(primary), available | np.isfinite(external))
    np.testing.assert_equal(np.sort(primary), np.sort(bank["protein_shuffle_min"]))
    exact = {f"{SITES[i]}/{SITES[j]}":int(np.sum(old24[:,i] == old24[:,j]))
             for i, j in combinations(range(4), 2)}
    cross = crossfit(old24, native, chrom)
    quality = fidelity(native, cross, chrom, bank, modeled)
    coverage = {}
    for label, rows in [("all", np.ones(len(genes),bool)), ("modeled", modeled), ("outside", ~modeled)]:
        summary = {k:int(np.isfinite(bank[k][rows]).sum()) for k in
                   ["protein_half_min","external_min","with_dundee_min","two_min"]}
        summary.update(axis=int(rows.sum()), native=int(available[rows].sum()),
                       added=int(added[rows].sum()),
                       additions_by_support=[int(np.sum(rows & added & (bank["source_count"] == i)))
                                             for i in (1,2,3)],
                       additions_by_site=[int(np.sum(rows & added & used)) for used in bank["used"].T],
                       shuffled_changes=int(np.sum(rows & added & (primary != bank["protein_shuffle_min"]))),
                       without=np.isfinite(bank["without_min"][rows]).sum(0).tolist())
        coverage[label] = summary
    audit = dict(measurements=recorded, parameters=parameters, coincident_fractions=exact,
                 coverage=coverage, calibration_max_log_error=fit_gap, old24_max_error=inverse_gap,
                 fidelity=quality)
    destination.mkdir(exist_ok=False)
    priors = dict(genes=genes, chromosome=chrom, modeled=modeled, native_min=native,
                  old24=old24, physical_count=physical, sites=np.array(SITES),
                  raw_min=raw, site_min=site_min, **bank)
    for key, arrays in [("priors",priors), ("held_chromosomes",cross)]:
        np.savez_compressed(destination / (key+".npz"), **arrays)
    save_json(destination / "audit.json", audit)
    issued = dict(study=654, atlas=ATLAS, archive=ARCHIVE, originals=ORIGINALS, plan=PLAN,
                  code=digest(Path(__file__)), inputs={k:digest(v) for k,v in inputs.items()},
                  metadata=digest(meta), sites=SITES, coverage=coverage,
                  arrays={k:list(v.shape) for k,v in priors.items()},
                  files={f.name:digest(f) for f in destination.iterdir()})
    save_json(destination / "issued.json", issued)
    print(json.dumps(dict(output=digest(destination / "issued.json"), coverage=coverage,
                          calibration=parameters, combined=quality["combined"]),indent=2))


if __name__ == "__main__":
    issue(Path(sys.argv[1]), Path(sys.argv[2]))
