"""Study 715. Fixed supervised controls for three historical RNA-to-protein folds."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from scripts import systems_protein_transfer_inputs as views
from scripts.systems_protein_transfer_inputs import digest, require


PLAN = "624e0e6a6d45ba793226ca4587b3507e40cddc8d06a8024dbc2da114b7c18a77"
PIN = "c444526c3b183a4cb3f79b3237479adca0aeadb3aba910076cce03bb0189c9fd"
API = "4daa1b62fcf06a411fe81acb21e9564581f9c4e312c8dbd80fb6e9ee4c6582c8"
AXIS = "28777b64dd5454773ccc3651b1fc44b2f63d4731ed3c008c032c06678e598264"
RESOURCES = {
    "architecture": ("architecture.npz", "1e921e3f69e4e3dd9ffb27e7ba87add21f6e9d7a7341002b75b78caba486350b"),
    "protein-clocks": ("priors.npz", "7e825413523fcf6421b79fd88fb86baf675e221bb1fb90b90c191dcddf97c515"),
    "polysomes": ("diagnostics.npz", "1215a3340ca77e73bed1cbeb6a835f33378cb0d95977526af5fd171eb4c78669"),
}
ARCH = ("mrna_nt", "cds_nt", "utr5_nt", "utr3_nt", "exon_n", "genomic_span_nt", "intron_nt",
        "max_intron_nt", "gc", "gc_cds", "gc_utr5", "gc_utr3", "gc3", "leader_entropy",
        "leader_aug_n", "leader_gc30")
COMPACT = ("assembly", "asm_free", "asm_recent", "asm_no_context", "reliability", "conservative",
           "responsive", "matched_ref", "shared_1000", "posterior_1000", "renewal", "translation",
           "translation_uniform", "rates", "rates_stock", "rates_rna_mass_0250")
NAMES = tuple("ctl_" + name for name in (
    "median", "rna_huber", "rna_spline", "rna_boost", "bank_ridge", "bank_huber", "bank_convex",
    "bank_split", "compact_boost", "compact_trees", "bio_huber", "bio_boost", "bio_square",
    "bio_trees", "bio_split", "bio_residual", "bio_precision", "gene_mean", "gene_similarity",
    "pair_boost", "pair_residual", "bio_transport"))
ITERATIONS, TREES = 96, 128


def annotations(genes, arch, clocks, auxiliary):
    """Fixed reference annotations, without any assay-based selection or imputation."""
    require(np.array_equal(arch["genes"], genes) and np.array_equal(clocks["genes"], genes)
            and tuple(arch["names"]) == ARCH, "Different transcript or clock axis")
    matrix = arch["features"].copy()
    log_cols = [*range(8), 14]
    matrix[:, log_cols] = np.log2(1 + matrix[:, log_cols])
    absent = np.isnan(matrix)
    matrix = np.where(absent, np.nanmedian(matrix, axis=0), matrix)
    clock = clocks["protein_half_min"]
    native = np.isfinite(clocks["native_min"])
    require(np.array_equal(clock[native], clocks["native_min"][native]), "Native clocks changed")
    scaled = np.log2(np.where(np.isfinite(clock), clock, 1440.) / 1440.)
    bio = np.column_stack((matrix, absent, scaled, native, np.isfinite(clock),
                           np.log2(auxiliary["loading"]), np.log2(auxiliary["lengths"]),
                           auxiliary["known_length"]))
    require(bio.shape == (len(genes), 38) and np.isfinite(bio).all(), "Incomplete reference")
    return bio


def features(packet, bio):
    valid, raw = packet["valid"], packet["rna"]
    require(np.array_equal(valid, np.isfinite(raw)) and valid.any(), "Wrong RNA validity")
    c = np.where(valid, raw - np.median(raw[valid]), 0.)
    z = np.clip(c/max(.05, 1.4826*np.median(np.abs(c[valid]))), -8., 8.)
    rna = np.column_stack((np.where(valid, raw, 0.), c, z, abs(c), abs(z), np.sign(c)*np.log2(1+abs(c))))
    bank = packet["predictions"].T
    names = packet["names"].tolist()
    compact = np.column_stack((rna, bank[:, [names.index(k) for k in COMPACT]]))
    return dict(valid=valid, rna=rna, bank=bank, base=bank[:, names.index("reliability")],
                compact=compact, annotated=np.column_stack((compact, bio)),
                spline=np.column_stack((rna, np.maximum(c[:, None]-[-1., -.25, 0., .25, 1.], 0.))),
                **{k: packet[k] for k in views.TRAIN if k in packet})


def balance(weights):
    """Equal training program mass, unit mean weight over training rows."""
    return np.concatenate([w/w.sum() for w in weights]) * (sum(map(len, weights))/len(weights))


def ridge(x, y, w, query, penalty, *, robust=False):
    """Standardize only once and reweight around the previous fit with a fixed Huber scale."""
    mean = np.average(x, axis=0, weights=w)
    sd = np.maximum(.001, np.sqrt(np.average((x-mean)**2, axis=0, weights=w)))

    def design(values):
        return np.column_stack((np.ones(len(values)), np.clip((values-mean)/sd, -8., 8.)))

    train = design(x)
    regularizer = np.diag([0.] + [penalty]*x.shape[1])
    weight = w
    for step in range(13 if robust else 1):
        xt = train.T * weight
        beta = np.linalg.solve(xt @ train + regularizer, xt @ y)
        if robust and step < 12:
            weight = w * (.12 / np.maximum(.12, abs(y-train @ beta)))
    return design(query) @ beta


def simplex(x, y, weights):
    """Accelerated projection. The linear supporting plane certifies suboptimality."""
    w = weights/weights.sum()
    gram = x.T @ (w[:, None]*x) + .0005*np.eye(x.shape[1])
    rhs = x.T @ (w*y)
    inverse = 1./np.linalg.eigvalsh(gram)[-1]
    index = np.arange(1, x.shape[1]+1)
    estimate = trial = np.full(x.shape[1], 1./x.shape[1])
    for step in range(20000):
        raw = trial - inverse*(gram @ trial - rhs)
        ordered = np.sort(raw)[::-1]
        cut = (np.cumsum(ordered)-1.)/index
        updated = np.maximum(0., raw-cut[np.flatnonzero(ordered > cut)[-1]])
        updated /= updated.sum()
        gradient = 2.*(gram @ updated - rhs)
        gap = float(updated @ gradient - gradient.min())
        if gap <= 1e-8:
            return updated, max(0., gap)
        trial = updated + step/(step+3.)*(updated-estimate)
        estimate = updated
    raise ArithmeticError("Simplex minimum not certified")


def _tree(x, y, weights, query, kind="absolute_error"):
    if kind == "extra":
        estimator = ExtraTreesRegressor(n_estimators=TREES, max_features=.65, min_samples_leaf=40,
                                        bootstrap=False, random_state=715, n_jobs=1)
    else:
        estimator = HistGradientBoostingRegressor(loss=kind, max_iter=ITERATIONS, learning_rate=.06,
                      max_leaf_nodes=10, max_bins=100, min_samples_leaf=100, l2_regularization=2.,
                      early_stopping=False, random_state=715)
    return estimator.fit(x, y, sample_weight=weights).predict(query)


def gene_predictions(query, donors):
    """Transfer only other studies' observed same-gene responses."""
    total = np.zeros(len(query["base"]))
    count, residual, mass = (total.copy() for _ in range(3))
    for donor in donors:
        mask = donor["mask"]
        diff = (donor["rna"][mask, 1:3]-query["rna"][mask, 1:3])/[.5, 1.5]
        w = np.exp(-.5*(diff**2).sum(axis=1))
        count[mask] += 1
        total[mask] += np.clip(donor["y"][mask], -1., 1.)
        mass[mask] += w
        residual[mask] += w*np.clip(donor["y"][mask]-donor["base"][mask], -1., 1.)
    return total/np.maximum(count, 1), query["base"]+residual/(1+mass)


def pair_features(destination, source):
    """Only the fixed other source contributes observed protein features."""
    mask = source["mask"]
    c, z = source["rna"][:, 1:3].T
    pair = np.column_stack((mask, c, z, source["y"], source["base"], source["y"]-source["base"],
                            abs(c-destination["rna"][:, 1]), abs(z-destination["rna"][:, 2])))
    pair[~mask] = 0.
    return np.column_stack((destination["annotated"], pair))


def _frequency(reference):
    bins = np.searchsorted([-2,-1,-.5,-.25,-.1,0.,.1,.25,.5,1,2], reference["rna"][:, 1], side="right")
    counts = np.bincount(bins[reference["valid"]], minlength=12)+1
    return bins, counts/counts.sum()


def forecasts(target, training, bio):
    """Target has RNA information only. No estimator can index held protein quantities."""
    require(set(target) == set(views.INPUT) and len(training) == 2 and set(training) <= set(views.SITES),
            "Wrong held or source fields")
    donors = []
    for site in views.SITES:
        if site not in training:
            continue
        donor = training[site]
        require(set(donor) == set(views.INPUT) | set(views.TRAIN) and
                all(np.array_equal(donor[k], target[k]) for k in ("genes","names","chromosome","minutes"))
                and np.array_equal(np.isfinite(donor["y"]), donor["mask"])
                and not (donor["mask"] & ~donor["valid"]).any(), "Misaligned programs")
        donors.append(features(donor, bio))
    query = features(target, bio)

    def pooled(key):
        return np.concatenate([d[key][d["mask"]] for d in donors])

    def single(d, key):
        return d[key][d["mask"]]

    y, residual = pooled("y"), pooled("y")-pooled("base")
    sizes = [np.ones(d["mask"].sum()) for d in donors]
    weights = balance(sizes)
    rna, bank, compact, annotated = (pooled(k) for k in ("rna", "bank", "compact", "annotated"))
    result = {}
    result["median"] = np.full(len(bio), np.mean([np.median(single(d, "y")) for d in donors]))
    result["rna_huber"] = ridge(rna[:, 1:2], y, weights, query["rna"][:, 1:2], 8., robust=True)
    result["rna_spline"] = ridge(pooled("spline"), y, weights, query["spline"], 64., robust=True)
    result["rna_boost"] = _tree(rna, y, weights, query["rna"])
    result["bank_ridge"] = ridge(bank, y, weights, query["bank"], 1024.)
    result["bank_huber"] = ridge(bank, y, weights, query["bank"], 1024., robust=True)
    coeff, gap = simplex(bank, y, weights)
    result["bank_convex"] = query["bank"] @ coeff
    result["bank_split"] = np.mean([ridge(single(d, "bank"), single(d, "y"), w,
                                    query["bank"], 1024., robust=True)
                                    for d, w in zip(donors, sizes, strict=True)], axis=0)
    result["compact_boost"] = _tree(compact, y, weights, query["compact"])
    result["compact_trees"] = _tree(compact, y, weights, query["compact"], "extra")

    def interaction(x):
        return np.column_stack((x, x[:, -bio.shape[1]:]*np.clip(x[:, 1:2], -3., 3.)))

    full = query["annotated"]
    result["bio_huber"] = ridge(interaction(annotated), y, weights, interaction(full), 512., robust=True)
    result["bio_boost"] = _tree(annotated, y, weights, full)
    result["bio_square"] = _tree(annotated, y, weights, full, "squared_error")
    result["bio_trees"] = _tree(annotated, y, weights, full, "extra")
    result["bio_split"] = np.mean([_tree(single(d, "annotated"), single(d, "y"), w, full)
                                   for d, w in zip(donors, sizes, strict=True)], axis=0)
    result["bio_residual"] = query["base"] + _tree(annotated, residual, weights, full)
    precision, transport = [], []
    _, target_freq = _frequency(query)
    for donor in donors:
        replicate = single(donor, "replicates")
        variance = np.var(replicate, axis=1, ddof=1)/3 if replicate.shape[1] == 3 else np.zeros(len(replicate))
        precision.append(1./(1.+variance/.01))
        bins, freq = _frequency(donor)
        transport.append(np.clip((target_freq/freq)[bins[donor["mask"]]], .25, 4.))
    result["bio_precision"] = _tree(annotated, y, balance(precision), full)
    result["gene_mean"], result["gene_similarity"] = gene_predictions(query, donors)
    direct, offset = [], []
    for source, dest in (donors, donors[::-1]):
        observed = pair_features(dest, source)[dest["mask"]]
        test = pair_features(query, source)
        truth = single(dest, "y")
        direct.append(_tree(observed, truth, np.ones(len(truth)), test))
        offset.append(_tree(observed, truth-single(dest, "base"), np.ones(len(truth)), test))
    result["pair_boost"] = np.mean(direct, axis=0)
    result["pair_residual"] = query["base"] + np.mean(offset, axis=0)
    result["bio_transport"] = _tree(annotated, y, balance(transport), full)
    require(tuple("ctl_"+s for s in result) == NAMES, "Method order drift")
    values = np.stack(list(result.values()))
    require(np.isfinite(values).all(), "Invalid forecast")
    values[:, ~target["valid"]] = 0.
    return values, dict(gap=gap, convex_weights=coeff.tolist())

def guard(root, allowed, opened, destination=()):
    """Track actual external files opened. Forbid all undeclared studies and connections."""
    analysis = root.parent.resolve()
    def audit(event, args):
        if event == "socket.connect":
            raise PermissionError("Offline only")
        if event == "open" and isinstance(args[0], (bytes, str)):
            path = Path(os.fsdecode(args[0])).resolve()
            if analysis in path.parents or path.suffix.lower() in (".npz", ".xlsx", ".raw", ".h5ad"):
                if path in allowed:
                    opened.add(path)
                elif path not in destination:
                    raise PermissionError("Outside permitted fold: "+str(path))
    return audit


def _write(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def identity(root):
    require(digest(root/"plan.md") == PLAN and digest(Path(views.__file__)) == API, "Source drift")
    return dict(plan=PLAN, api=API, inputs=PIN, code=digest(Path(__file__)), names=list(NAMES),
                annotations=RESOURCES, numpy=np.__version__, sklearn=sklearn.__version__)


def paths(root, site):
    base = root.parent
    source = base/"2026-12-18-systems-protein-transfer-inputs"
    allowed = views.permitted_paths(source, site)
    allowed.update({root/"plan.md", root/"freeze.json"})
    for key, (name, _) in RESOURCES.items():
        folder = base/("2026-12-18-systems-"+key)/"issued"
        allowed.update({folder/name, folder/"issued.json"})
    return source, allowed


def load_annotations(root, genes):
    arrays = {}
    for key, (name, pin) in RESOURCES.items():
        folder = root.parent/("2026-12-18-systems-"+key)/"issued"
        meta = views._json(folder/"issued.json", pin)
        path = views._verify(folder/name, meta["files"][name])
        if key == "polysomes":
            require(meta["inputs"]["axis"] == AXIS and meta["genes"] == len(genes), "Different axis")
        if key == "architecture":
            require(meta["inputs"]["metadata.npz"] == AXIS, "Different axis")
        with np.load(path, allow_pickle=False) as f:
            fields = {"architecture": ("genes", "features", "names"),
                      "protein-clocks": ("genes", "native_min", "protein_half_min"),
                      "polysomes": ("lengths", "known_length", "loading")}
            arrays[key] = {k: f[k] for k in fields[key]}
    return annotations(genes, arrays["architecture"], arrays["protein-clocks"], arrays["polysomes"])


def issue(root, site, pin):
    source, allowed = paths(root, site)
    folder = root/"issued"
    target, receipt = folder/(site+".npz"), folder/(site+".json")
    require(site in views.SITES and not target.exists() and not receipt.exists(), "Duplicate or unknown fold")
    opened = set()
    programs = {Path(__file__).resolve(), Path(views.__file__).resolve()}
    sys.addaudithook(guard(root, allowed, opened, {target, receipt} | programs))
    require(views._json(root/"freeze.json", pin) == json.loads(json.dumps(identity(root))), "Lock drift")
    query, training = views.training_view(source, site, PIN)
    bio = load_annotations(root, query["genes"])
    require(opened == allowed, "Unexpected input inventory")
    with threadpool_limits(limits=1):
        estimates, fit = forecasts(query, training, bio)
    packet = {k: query[k] for k in ("genes", "chromosome", "minutes", "valid")}
    packet.update(predictions=estimates, names=np.array(NAMES))
    record = dict(held=site, training=list(training), lock=pin, fit=fit, sha256=views._save(target,packet),
                  opened=sorted(str(p.relative_to(root.parent)) for p in opened))
    _write(receipt, record)
    print(site, "certificate", fit["gap"], record["sha256"], flush=True)


def seal(root, pin):
    """Assemble only the issued predictions and forecast receipts, with no protein labels."""
    frozen = views._json(root/"freeze.json", pin)
    require(frozen == json.loads(json.dumps(identity(root))), "Different locked sources")
    folder = root/"issued"
    files, programs = {}, {}
    for site in views.SITES:
        receipt = folder/(site+".json")
        meta = json.loads(receipt.read_bytes())
        require(meta["held"] == site and set(meta["training"]) == set(views.SITES)-{site}
                and meta["lock"] == pin and meta["fit"]["gap"] <= 1e-8, "Unexpected fit")
        filename = site+".npz"
        views._verify(folder/filename, meta["sha256"])
        files[filename] = meta["sha256"]
        programs[site] = digest(receipt)
    _write(folder/"issued.json", dict(**frozen, study=715, freeze=pin, files=files, programs=programs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("step", choices=("freeze", "seal", *views.SITES))
    parser.add_argument("--pin")
    args = parser.parse_args()
    root = args.folder.resolve()
    if args.step == "freeze":
        (root/"issued").mkdir()
        _write(root/"freeze.json", identity(root))
        print(digest(root/"freeze.json"))
    elif args.step == "seal":
        seal(root, args.pin)
        print(digest(root/"issued"/"issued.json"))
    else:
        issue(root, args.step, args.pin)
