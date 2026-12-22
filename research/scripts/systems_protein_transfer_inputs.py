"""Study 712. Authenticated, physically separable views of three 24 h historical programs."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import sys

import numpy as np


PLAN = "95f846154ddb772b4dab44bbd29bda852310183905b067b221f1bf18b9713606"
PREPARED = "91c22c3711444ac301b1f4f62a0fa64985ec47c7f22853c66b616bbe26ca68a7"
ASSESSMENT = "df031eb85351267ec5088d2c6448a6d9b9d45c89652009b0fcd75ab37c3f1ce9"
MANIFEST = "86eb11e7686c2f1ae67e8789809ed5b31bde162f2d2190010a65304a70ed78d3"
LOCK = "f75dd78be83543ebdbfe03f1fafc091bc0152684e95b916bc701d67e021accaf"
SITES = ("Boston", "EMBL", "Turku")
N, M = 19301, 209
INPUT = ("genes", "chromosome", "minutes", "rna", "valid", "names", "predictions")
TRAIN = ("mask", "y", "replicates")


def require(ok, text):
    if not ok:
        raise ValueError(text)


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def _verify(path, pin):
    require(not path.is_symlink() and digest(path) == pin, "Changed file " + str(path))
    return path


def _json(path, pin):
    return json.loads(_verify(path, pin).read_bytes())


def _read(path, pin):
    with np.load(_verify(path, pin), allow_pickle=False) as f:
        return dict(f)


def _save(path, packet):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        np.savez_compressed(f, **packet)
    return digest(path)


def _write(path, record):
    with path.open("x") as f:
        json.dump(record, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    print(path.name, digest(path), flush=True)


def _check_input(packet):
    require(set(packet) == set(INPUT), "Unexpected RNA view fields")
    genes, chrom, clock, rna, valid, names, p = (packet[key] for key in INPUT)
    require(genes.shape == chrom.shape == valid.shape == rna.shape == (N,)
            and np.array_equal(genes, np.unique(genes)) and np.array_equal(clock, [1440])
            and valid.dtype == bool and rna.dtype == np.float64 and not np.isinf(rna).any()
            and np.array_equal(valid, np.isfinite(rna)), "Changed RNA, clock or identities")
    require(names.shape == (M,) and names[0] == "assembly" and len(set(names)) == M
            and p.shape == (M, N) and p.dtype == np.float64 and np.isfinite(p).all()
            and not p[:, ~valid].any() and not p[names.tolist().index("zero")].any()
            and np.array_equal(p[names.tolist().index("raw_1000")], np.nan_to_num(rna)),
            "Invalid estimate or RNA alignment")


def _check_training(site, record):
    mask, y, replicates = (record[k] for k in TRAIN)
    require(mask.shape == y.shape == (N,) and mask.dtype == bool and mask.any()
            and replicates.shape == (N, 1 if site == "EMBL" else 3)
            and np.isfinite(y[mask]).all() and np.isnan(y[~mask]).all()
            and np.isfinite(replicates[mask]).all() and np.isnan(replicates[~mask]).all()
            and np.allclose(replicates[mask].mean(axis=1), y[mask], atol=1e-12, rtol=0.),
            "Wrong historical protein mask or scale")


def _index(root, pin):
    doc = _json(Path(root)/"issued.json", pin)
    require(doc["study"] == 712 and doc["plan"] == PLAN and doc["code"] == digest(Path(__file__))
            and all(set(doc[key]) == set(SITES) for key in ("inputs", "folds", "score_only")),
            "Changed study 712 inputs")
    return doc


def permitted_paths(root, held):
    """Files to make available to a fresh prediction worker, excluding all score packets."""
    require(held in SITES, "Unknown held site")
    root = Path(root).resolve()
    files = {root/"issued.json"} | {root/"inputs"/(site+".npz") for site in SITES}
    return files | {root/"folds"/held/(site+".npz") for site in SITES if site != held}


def rna_views(root, pin):
    """No labels or protein coverage. Inputs remain on the full HGNC axis."""
    doc = _index(root, pin)
    packets = {}
    for site in SITES:
        packet = _read(Path(root)/"inputs"/(site+".npz"), doc["inputs"][site])
        _check_input(packet)
        if packets:
            require(all(np.array_equal(packet[k], packets[SITES[0]][k])
                        for k in ("genes", "chromosome", "names")), "Misaligned programs")
        packets[site] = packet
    return packets


def training_view(root, held, pin):
    """Return one response-free target and a dictionary for the two permitted training labs."""
    allowed = permitted_paths(root, held)
    doc = _index(root, pin)
    train = rna_views(root, pin)
    target = train.pop(held)
    require(set(doc["folds"][held]) == set(train), "Changed donor programs")
    for site, packet in train.items():
        path = Path(root)/"folds"/held/(site+".npz")
        require(path.resolve() in allowed, "Outside authorized training folder")
        record = _read(path, doc["folds"][held][site])
        require(set(record) == set(TRAIN) and not (record["mask"] & ~packet["valid"]).any(),
                "Invalid training information")
        _check_training(site, record)
        packet.update(record)
    return target, train


def load_answers(root, site, pin):
    """Private evaluation only. Never call in a prediction worker."""
    require(site in SITES, "Unknown program")
    doc = _index(root, pin)
    record = _read(Path(root)/"score_only"/(site+".npz"), doc["score_only"][site])
    _check_training(site, record)
    require(record["omissions"].shape == (N, 0 if site == "EMBL" else 3), "Unexpected omissions")
    return record


def _outcomes(site, source, panels):
    """Derive three within-plex or paired differences using archived means and omissions only."""
    excluded = [] if site == "EMBL" else ["omit1", "omit2", "omit3"]
    require(site in SITES and set(panels) == {"primary", *excluded}, "Wrong sensitivity set")
    y, mask = panels["primary"]
    require(all(np.array_equal(take, mask) and np.isfinite(values[mask]).all()
                for values, take in panels.values()) and not (mask & ~source["valid"]).any(),
            "Invalid assay intersection")
    y = np.where(mask, y, np.nan)
    omissions = np.full((len(y), len(excluded)), np.nan)
    for k, label in enumerate(excluded):
        omissions[mask, k] = panels[label][0][mask]
    replicates = 3*y[:, None] - 2*omissions if excluded else y[:, None].copy()
    answer = dict(mask=mask, y=y, omissions=omissions, replicates=replicates,
                  **{k: source[k] for k in ("genes", "chromosome", "minutes")})
    _check_training(site, answer)
    for k in range(len(excluded)):
        remaining = np.delete(replicates[mask], k, axis=1)
        require(np.allclose(remaining.mean(axis=1), omissions[mask, k], atol=1e-12, rtol=0.),
                "Inconsistent omission algebra")
    return answer


def _maes(predictions, y, mask, definitions, chunk=32):
    """Direct equal-gene MAEs. This check is independent of historical chromosome aggregation."""
    p = predictions[:, mask]
    actual = y[mask]
    errors = np.empty(len(definitions))
    for start in range(0, len(definitions), chunk):
        a, b, weight = np.asarray(definitions[start:start+chunk]).T
        w = weight[:, None]
        mixture = p[a.astype(int)]*w + p[b.astype(int)]*(1.-w)
        errors[start:start+len(a)] = np.abs(mixture-actual).mean(axis=1)
    return errors


def _extract_rna(root, previous, old):
    """Run before the private conversion, with historical scoring directories blocked."""
    registered = _json(previous/"fields"/"prepared.json", PREPARED)
    require(registered["code"] == old.code() and registered["plan"] == old.PLAN
            and registered["lock"] == old.LOCK == LOCK and set(registered["programs"]) == set(SITES),
            "Different historical program")
    field = _json(previous/"fields"/"roster.json", registered["roster"])
    inputs = {}
    for site in SITES:
        old.resources()
        labels, p, chrom, pins = old.forecast(root.parent, site)
        require(pins == registered["programs"][site] and labels == field["labels"], "Changed bank")
        suffix = "turku" if site == "Turku" else "tgfb-reference"
        source = root.parent/("2026-12-18-systems-"+suffix)/"inputs"
        rna = _read(source/(site+".npz"), pins["response"])
        require(set(rna) == {"genes","minutes","log2fc","valid"}, "Unexpected RNA covariates")
        packet = dict(genes=rna["genes"], minutes=rna["minutes"], names=np.array(labels),
                      chromosome=chrom, predictions=p, rna=rna["log2fc"][:, 0], valid=rna["valid"][:, 0])
        _check_input(packet)
        inputs[site] = _save(root/"inputs"/(site+".npz"), packet)
        print(site, "RNA", int(packet["valid"].sum()), "forecasts", len(labels), flush=True)
    _write(root/"inputs"/"issued.json", dict(study=712, plan=PLAN, code=digest(Path(__file__)),
                                             prepared=PREPARED, lock=LOCK, inputs=inputs))


def _reference(root, previous, old, rna_pin):
    """Private conversion only. The inherited 695 reader can access more than one historical assay."""
    issued = _json(root/"inputs"/"issued.json", rna_pin)
    require(issued["code"] == digest(Path(__file__)) and issued["plan"] == PLAN
            and issued["prepared"] == PREPARED and issued["lock"] == LOCK, "Inconsistent RNA stage")
    archive = _json(previous/"assessment.json", ASSESSMENT)
    require(archive["prepared"] == PREPARED and archive["joint"] == LOCK, "Wrong 695 assessment")
    lines = _verify(previous/"SHA256SUMS", MANIFEST).read_text().splitlines()
    files = {name: pin for pin, name in (line.split(maxsplit=1) for line in lines)}
    score, audit = {}, {}
    for site in SITES:
        old.resources()
        view = _read(root/"inputs"/(site+".npz"), issued["inputs"][site])
        _check_input(view)
        field, p, chrom, panels, _ = old.inputs(previous, PREPARED, site)
        require(np.array_equal(p, view["predictions"]) and np.array_equal(chrom, view["chromosome"])
                and np.array_equal(field["labels"], view["names"]), "Changed historical forecasts")
        record = _outcomes(site, view, panels)
        score[site] = _save(root/"score_only"/(site+".npz"), record)
        take = record["mask"]
        groups, counts = np.unique(chrom[take], return_counts=True)
        audit[site] = {}
        for label, (values, _) in panels.items():
            stem = "assessed/"+site+"/"+label
            meta = _json(previous/(stem+".json"), files[stem+".json"])
            mask_hash = sha256(take).hexdigest()
            require(mask_hash == meta["mask_sha256"] and meta["prepared"] == PREPARED
                    and int(take.sum()) == archive["panels"][site][label]["n"], "Changed panel")
            size = 65417 if label == "primary" else M
            with np.load(_verify(previous/(stem+".npz"), files[stem+".npz"])) as saved:
                require(np.array_equal(groups, saved["chromosomes"])
                        and np.array_equal(counts, saved["counts"]), "Changed chromosome totals")
                historical = saved["mae"][:size]
            errors = _maes(p, values, take, field["definitions"][:size])
            gap = float(np.max(np.abs(historical-errors)))
            require(gap < 2e-13, "Changed historical error")
            audit[site][label] = dict(genes=int(take.sum()), compared=size, mask=mask_hash, max_gap=gap)
            print(site, label, size, gap, flush=True)
        del field, p, view, record
    _write(root/"score_only"/"replay.json", dict(assessment=ASSESSMENT, manifest=MANIFEST, panels=audit))
    folds = {name: {} for name in SITES}
    for site in SITES:
        answer = _read(root/"score_only"/(site+".npz"), score[site])
        for held in SITES:
            if site != held:
                folds[held][site] = _save(root/"folds"/held/(site+".npz"),
                                          {k: answer[k] for k in TRAIN})
    _write(root/"issued.json", dict(**issued, rna_pin=rna_pin, folds=folds, score_only=score))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["rna", "private"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--rna-pin")
    args = parser.parse_args()
    from scripts import systems_assembly_score as old
    require(bool(args.rna_pin) == (args.step == "private"), "Supply the input pin only for conversion")
    sys.addaudithook(old.protect(args.step == "private"))
    root = args.folder.resolve()
    previous = root.parent/"2026-12-18-systems-assembly-test"
    _verify(root/"plan.md", PLAN)
    _verify(previous/"plan.md", old.PLAN)
    if args.step == "rna":
        _extract_rna(root, previous, old)
    else:
        _reference(root, previous, old, args.rna_pin)


if __name__ == "__main__":
    main()
