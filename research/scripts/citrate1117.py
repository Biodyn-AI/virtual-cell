"""Private 1117 culture comparison. Output aggregates and hashes only."""
from collections import Counter
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import nnls

from scripts import precision1094 as native
from scripts import transfer1084 as previous


# Fragment formulas and natural isotope frequencies are documented in the plan.
FREQUENCIES = ((.9893, .0107), (.999885, .000115),
               (.99757, .00038, .00205), (.92223, .04685, .03092))
STUDIES = {
    "ST002586": ("McGill", "AN004258", "intensity", 2, 4),
    "ST002587": ("McGill", "AN004259", "intensity", 4, 4),
    "ST001025": ("Mayo", "AN001682", "Enrichment", 4, 3),
    "ST002859": ("UCLA", "AN004689", "abundance", 2, 3),
    "ST002860": ("UCLA", "AN004690", "abundance", 2, 6),
}


def envelope(n, formula):
    """Column k accounts for k tracer carbons and natural shifts on other atoms."""
    matrix = np.zeros((n + 1, n + 1))
    for k in range(n + 1):
        mass = np.eye(n + 1)[k]
        for count, shifts in zip((formula[0] - k, *formula[1:]), FREQUENCIES, strict=True):
            for _ in range(count):
                mass = np.convolve(mass, shifts)[:n + 1]
        matrix[:, k] = mass
    return matrix


INSTRUMENT = (envelope(3, (11, 25, 3, 2)), envelope(4, (18, 39, 5, 3)),
              envelope(6, (20, 39, 6, 3)))


def deconvolve(matrix, signal):
    profile, _ = nnls(matrix, signal)
    return profile / profile.sum()


def mechanism(query, factor, instrument, simple=False):
    """Solve for the shared dilution from the supplied measured M+0.

    Clipping to the observed channel window changes the total after convolution.
    Bisection therefore matches the normalized observed mass in that window.
    """
    a, b, m = query[:, :4].copy(), query[:, 4:9].copy(), query[:, 9]
    ra, rb, rc = INSTRUMENT
    active = ((m >= 1 - rc[0, 0] / rc[:, 0].sum()) & instrument
              & (a[:, 1] * ra[0, 0] > .75 * ra[1, 0] * a[:, 0])
              & (b[:, 1] * rb[0, 0] > .75 * rb[1, 0] * b[:, 0]))
    for i in np.flatnonzero(active):
        a[i] = deconvolve(ra, a[i])
        b[i] = deconvolve(rb, b[i])
    first = previous.precursor(a)[:, 1:]
    second = b[:, 1:] * factor
    empty = (first.sum(1) + second.sum(1)) < 1e-12
    if simple:
        empty[:] = True
    second[empty] = 0.
    first[empty] = (0., 1.)
    u, v = first.sum(1), second.sum(1)

    def signal(scale):
        p = np.column_stack([np.maximum(0., 1 - scale * u), first * scale[:, None]])
        q = np.column_stack([np.maximum(0., 1 - scale * v), second * scale[:, None]])
        raw = np.zeros((len(query), 7))
        for k in range(3):
            raw[:, k:k + 5] += p[:, [k]] * q
        raw[active] = raw[active] @ rc.T
        return raw / raw.sum(1, keepdims=True)

    lo, hi = np.zeros(len(query)), 1 / np.maximum(u, v)
    for _ in range(52):
        mid = (lo + hi) / 2
        under = signal(mid)[:, 0] > 1 - m
        lo, hi = np.where(under, mid, lo), np.where(under, hi, mid)
    return signal(hi)[:, 1:], active


def names(study):
    program = STUDIES[study][0]
    if program == "McGill":
        return ["Lactic (261_233)", "Lactic M+1", "Lactic M+2", "Lactic M+3",
                "Malic (419_287)", "Malic M+1", "Malic m+2", "Malic m+3", "Malic m+4",
                "Citric (459_431)", "Citric m+1 (460_432)", "Citric m+2 (461_433)",
                "Citric m+3 (462_434)", "Citric m+4 (463_435)", "Citric m+5 (464_436)",
                "Citric m+6 (465_ 437)"]
    if program == "Mayo":
        return [met + (" M+" + str(i) if i else " M0")
                for met, size in [("Lactate", 4), ("Malate", 5), ("Citrate", 7)]
                for i in range(size)]
    return [f"{met}(M{i})" for met, size in [("Lactate261", 4), ("Malate", 5), ("Citrate459", 7)]
            for i in range(size)]


def group(study, factors):
    if study == "ST001025":
        words = factors["Grouping"].split()
        if factors["Sample type"] == "Cells" and words[-1] == "GLC":
            if words[0] not in ("IV", "XVII") or words[1] not in ("12h", "24h"):
                raise ValueError("Unexpected line or time")
            return words[0], words[1]
    elif STUDIES[study][0] == "UCLA" or "C13 Glucose 30min" in factors["Treatment"]:
        return study, factors["Treatment"]
    return None


def read(study, reserve, pin):
    program, analysis, unit, count, repeats = STUDIES[study]
    path = reserve / "citrate" / study / (analysis + ".mwtab")
    if previous.digest(path) != pin:
        raise ValueError("Native archive changed")
    obj, = json.loads(path.read_bytes(), object_pairs_hook=native.unique_object)
    meta = obj["METABOLOMICS WORKBENCH"]
    if (meta["STUDY_ID"], meta["ANALYSIS_ID"], meta["VERSION"]) != (study, analysis, "1"):
        raise ValueError("Changed analysis")
    table = obj["MS_METABOLITE_DATA"]
    factors = obj["SUBJECT_SAMPLE_FACTORS"]
    roster = {r["Sample ID"]: group(study, r["Factors"]) for r in factors}
    selected = {k: v for k, v in roster.items() if v}
    groups = Counter(selected.values())
    if (table["Units"] != unit or len(roster) != len(factors)
            or len(groups) != count or set(groups.values()) != {repeats}):
        raise ValueError("Unexpected units, roster or replicate structure")
    extra = {"McGill": [], "Mayo": ["Lactate M+4", "Malate M+5", "Citrate M+7"],
             "UCLA": ["Malate(M5)", "Citrate459(M7)"]}[program]
    keys = names(study) + extra
    cells = [r for r in table["Data"] if r["Metabolite"] in keys]
    if Counter(r["Metabolite"] for r in cells) != Counter(keys):
        raise ValueError("Missing or repeated channel")
    if any(set(r) != set(roster) | {"Metabolite"} for r in cells):
        raise ValueError("Changed sample columns")
    channels = {r["Metabolite"]: r for r in cells}
    blocks = {}
    for block in sorted({v[0] for v in selected.values()}):
        ids = [sample for sample, tag in selected.items() if tag[0] == block]
        raw = np.array([[number(channels[k][s]) for k in keys] for s in ids])
        blocks[block] = raw, np.array([selected[s][1] for s in ids])
    return blocks


def number(value):
    if value is None or str(value).strip().lower() in ("", "na", "n/a", "nan", "-", "null"):
        return np.nan
    return float(value)


def study_weights(groups):
    counts = Counter(groups)
    return np.array([1 / (len(counts) * counts[k]) for k in groups])


def source_fit(folder):
    precision = folder / "2026-12-22-precision-1094"
    source = folder / "2026-12-22-expansion-1079"
    original = native.frozen_fit(precision, json.loads(Path("results/transfer1084_freeze.json").read_text()))
    sources = []
    for sid, (lab, *_) in previous.STUDIES.items():
        _, measurements, groups, _ = native.read_tables(precision, source, sid)
        keep, x, y = previous.profiles(measurements)
        sources.append((x, y, study_weights(groups[keep]) / 4, lab))
    x, y, weights = [np.concatenate(v) for v in list(zip(*sources))[:3]]
    if len(x) != 38:
        raise ValueError("Source coverage changed")
    cultured = previous.train(x, y, weights)
    factors = [2. ** (i / 8) for i in sorted(range(-24, 25), key=abs)]
    error = np.stack([np.abs(mechanism(x, r, False)[0] - y).sum(1) / 2 for r in factors])
    params = dict(ratio=factors[np.argmin(error @ weights)], rows=len(x),
                  training_digest=digest_arrays([x, y, weights]), leave_program_out={})
    # Two development transfers diagnose how stable this single parameter is.
    for lab in ("Kentucky", "Wistar"):
        test = np.concatenate([np.full(len(a), name == lab) for a, _, _, name in sources])
        fitted = np.argmin(error @ (weights * ~test))
        losses = error @ (weights * test * 2)
        params["leave_program_out"][lab] = dict(ratio=factors[fitted], loss=losses[fitted],
                                                unmodified=losses[0])
    return original, cultured, params


def digest_arrays(arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.asarray(a, dtype="<f8").tobytes())
    return h.hexdigest()


def predict(fit, x, mcgill):
    old, cultured, params = fit
    ratio = params["ratio"]
    nominee, active = mechanism(x, ratio, mcgill)
    bank = {"new": nominee, **previous.apply(old, x)}
    bank.update({"culture_" + k: v for k, v in previous.apply(cultured, x).items()
                 if k not in ("uniform", "plain", "constrained")})
    # With correction disabled these are aliases of the nominee, the
    # constrained comparator and the mass-only comparator, respectively.
    if mcgill:
        bank["no_instrument"] = mechanism(x, ratio, False)[0]
        bank["no_fit"] = mechanism(x, 1., mcgill)[0]
        bank["mass_and_instrument"] = mechanism(x, 1., mcgill, True)[0]
    bank["mass_only"] = x[:, [-1]] * np.array([0., 1., 0., 0., 0., 0.])
    for prediction in bank.values():
        np.testing.assert_allclose(prediction.sum(1), x[:, -1], rtol=0., atol=1e-11)
        if not np.all(np.isfinite(prediction) & (prediction >= -1e-12)):
            raise ValueError("Invalid prediction")
    return bank, int(active.sum())


def compare(bank, labels, groups):
    forecasts = dict(bank)
    for a, b in combinations(list(bank)[1:], 2):
        for j in range(1, 10):
            forecasts[f"{a}:{j}/10:{b}"] = (j * bank[a] + (10 - j) * bank[b]) / 10
    loss = np.stack([abs(pred - labels).sum(1) / 2 for pred in forecasts.values()], axis=1)
    return list(forecasts), np.stack([loss[groups == g].mean(0) for g in np.unique(groups)])


def summary(blocks, methods):
    def score(collection):
        row = np.mean([loss.mean(0) for loss in collection.values()], axis=0)
        best = 1 + np.argmin(row[1:])
        gain = 1 - row[0] / row[best] if row[best] else (0. if row[0] == 0 else None)
        return row, methods[best], gain
    means, best, gain = score(blocks)
    omitted = [score({**blocks, key: np.delete(a, i, 0)})[2] for key, a in blocks.items()
               if len(a) > 1 for i in range(len(a))]
    single = {k: score({k: v})[2] for k, v in blocks.items()}
    keys = [k for k in methods if ":" not in k or k == best]
    return dict(mean={k: means[methods.index(k)] for k in keys}, best=best, gain=gain,
                by_block_gain=single, omissions=len(omitted), min_gain=min(omitted, default=None),
                max_gain=max(omitted, default=None),
                passes=bool(gain is not None and gain >= .01 and omitted and min(omitted) > 0
                            and min(single.values()) > 0))


def screen(raw):
    values = raw[:, :16]
    missing = ~np.isfinite(values).all(1)
    negative = (values < 0).any(1) & ~missing
    valid, x, y = native.audit.decode(values)
    mask, inputs, labels = previous.profiles(values)
    np.testing.assert_array_equal(mask, valid)
    np.testing.assert_allclose(x, inputs, atol=1e-14)
    np.testing.assert_allclose(y, labels, atol=1e-14)
    return valid, x, y, dict(total=len(raw), complete=int(valid.sum()), missing=int(missing.sum()),
                             negative=int(negative.sum()), no_positive=int((~(missing | negative | valid)).sum()))


def overflow(raw):
    info = {}
    extras = raw[:, 16:]
    families = [("lactate", 0, 4), ("malate", 4, 9), ("citrate", 9, 16)]
    for i, (name, start, end) in enumerate(families[len(families) - extras.shape[1]:]):
        v = extras[:, i]
        ok = np.isfinite(v) & (v >= 0)
        proportion = v[ok] / (raw[ok, start:end].sum(1) + v[ok])
        info[name] = dict(valid=int(ok.sum()), positive=int((v[ok] > 0).sum()),
                          max_outside_share=float(proportion.max()) if len(proportion) else None)
    if extras.shape[1] == 2:
        info["lactate"] = "Excluded mismatched Lactate262 M4 code"
    return info


def fitted_digest(fit):
    features, kernels, linear, trees, truth, center = fit
    arrays = [features, *kernels.values(), linear, truth, center]
    for tree in trees.estimators_:
        for name in ("children_left", "children_right", "feature", "threshold", "value"):
            arrays.append(getattr(tree.tree_, name))
    return digest_arrays(arrays)


def sealed(folder, name, packet, create):
    path = folder / (name + ".json")
    payload = json.dumps(packet, indent=2, allow_nan=False) + "\n"
    if create and not path.exists():
        with path.open("x") as stream:
            stream.write(payload)
    if path.read_text() != payload:
        raise ValueError(f"{name} receipt mismatch")
    return previous.digest(path)


def run(folder, mode):
    if mode not in ("freeze", "issue", "score"):
        raise ValueError("Expected freeze, issue or score")
    base = folder.parents[1]
    reserve = base / "2026-12-22-validation-1106"
    catalog = json.loads(Path("results/validation1106_sources.json").read_text())["citrate"]["studies"]
    pins = {k: next(r["sha256"] for r in catalog[k]["files"] if r["file"] == v[1] + ".mwtab")
            for k, v in STUDIES.items()}
    fit = source_fit(base)
    code = [Path(p) for p in ( __file__, "scripts/transfer1084.py", "scripts/citrate1080.py",
                              "scripts/precision1094.py", "scripts/transfer1084_review.py",
                              "docs/citrate1117_plan.md", "results/validation1106_sources.json")]
    freeze = dict(code={p.name: previous.digest(p) for p in code}, source=fit[2], targets=pins,
                  culture_estimator=fitted_digest(fit[1]), tissue_estimator=fitted_digest(fit[0]))
    frozen = sealed(folder, "freeze", freeze, mode == "freeze")
    if mode == "freeze":
        return freeze

    issued = dict(freeze=frozen, studies={})
    held = {}
    for study, (program, *_) in STUDIES.items():
        for key, (raw, groups) in read(study, reserve, pins[study]).items():
            valid, x, y, diagnostic = screen(raw)
            kept = groups[valid]
            diagnostic.update(groups=len(set(groups)), kept_groups=len(set(kept)),
                              eligible=bool(valid.mean() >= .5 and len(set(kept)) >= 2))
            if len(x):
                bank, active = predict(fit, x, program == "McGill")
                held.setdefault(program, {})[key] = (bank, y, kept, raw[valid])
                diagnostic.update(active=active, inputs=digest_arrays([x]),
                                  forecasts={method: digest_arrays([values]) for method, values in bank.items()})
            issued["studies"][key] = diagnostic
    lock = sealed(folder, "issued", issued, mode == "issue")
    if mode == "issue":
        return issued

    scores = dict(issued=lock, programs={}, overflow={})
    for program, enrolled in {"McGill": ["ST002586", "ST002587"], "Mayo": ["IV", "XVII"],
                              "UCLA": ["ST002859", "ST002860"]}.items():
        blocks = {}
        for key, (bank, y, strata, raw) in held.get(program, {}).items():
            keys, blocks[key] = compare(bank, y, strata)
            scores["overflow"][key] = overflow(raw)
        allowed = all(issued["studies"][key]["eligible"] for key in enrolled)
        summary_record = dict(eligible=allowed)
        if blocks:
            summary_record.update(controls=len(keys) - 1, overall=summary(blocks, keys),
                                  per_block={k: summary({k: v}, keys) for k, v in blocks.items()})
        summary_record["qualified_gain"] = allowed and summary_record["overall"]["passes"]
        scores["programs"][program] = summary_record
    sealed(folder, "scores", scores, True)
    return scores


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1]), sys.argv[2]), indent=2, allow_nan=False))
