"""Study 846. Offline GEO brief metadata and platform annotations only."""
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re

from scripts import systems_oxygen_roster as roster


ROOT = roster.serum.BASE / "2026-12-19-systems-egf-eligibility"
PLAN = "376c53cd527ea5a48fe4fb20ec98a29bcce918da5fa7a5722bd16d4dc32014c8"
MANIFEST = "4f2f1a8b20ac9127a00988500fd338b1fe41c442c51c806569a695748f693e63"
SITES = {"Cleveland": ("GSE73914", "GPL10558", 12), "Maryland": ("GSE32975", "GPL570", 58)}
AFFY_STANDARD = re.compile(r"[0-9]+_at")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def records(text, kind):
    """Only accept brief SOFT dictionaries. Repeated characteristics are expected."""
    rows = {}
    for line in text.splitlines():
        key, separator, value = line.partition(" = ")
        require(separator and value, "Malformed brief metadata")
        if key == "^" + kind.upper():
            require(value not in rows, "Duplicate record")
            rows[value] = defaultdict(list)
            row = rows[value]
        else:
            prefix = "!" + kind + "_"
            require(rows and key.startswith(prefix), "Unexpected record type")
            row[key[len(prefix):]].append(value)
    require(rows and all(fields["geo_accession"] == [key] for key, fields in rows.items()),
            "Accession conflict")
    return rows


def one(fields, name):
    require(len(fields.get(name, [])) == 1, "Missing or repeated " + name)
    return fields[name][0]


def classify(site, fields):
    pairs = [part.split(": ", 1) for part in fields["characteristics_ch1"]]
    labels = dict(pairs)
    require(len(labels) == len(pairs), "Duplicate characteristic")
    title = one(fields, "title")
    source = one(fields, "source_name_ch1")
    processing = one(fields, "data_processing")
    if site == "Cleveland":
        treatment = labels["treated with"]
        if labels["genotype/variation"] != "wildtype" or treatment not in ("100 ng/mL EGF 4 h", "none (untreated)"):
            return None
        active = treatment.startswith("100")
        arm = "EGF" if active else "UT"
        batch = ""
        match = re.fullmatch(f"WT_{arm}_(rep[12])", title)
        protocol = one(fields, "treatment_protocol_ch1")
        require("HMEC" in labels["cell type"] and source == f"HMEC_WT_{arm}"
                and "immortalized with human telomerase reverse transcriptase" in one(fields, "growth_protocol_ch1")
                and all(term in protocol for term in ("overnight", "with or without 100 ng/mL EGF", "4 h"))
                and "GenomeStudio" in processing and "quantile normalisation" in processing, "HMEC protocol")
    else:
        require(site == "Maryland", "Unregistered program")
        if (labels["forced expression"], labels["media"], labels["treatment"], labels["treatment time"]) != (
                "mock", "none", "none", "4") or labels["media stimulation"] not in ("none", "EGF"):
            return None
        arm = labels["media stimulation"]
        active = arm == "EGF"
        batch = labels["batch"]
        match = re.fullmatch(f"(?:CH_)?HaCaTvector_{arm}_none_4hr_(rep[123])", title)
        require(labels["cell line"] == "HaCaT" and batch
                and source == "HaCaT cell line with mock forced over expression, grown in none, "
                              f"stimulated with {arm}, treated with none"
                and all(term in processing for term in ("fRMA", "date", "limma")), "HaCaT protocol")
    require(match, "Title conflict")
    return ("EGF" if active else "unstimulated", batch, match[1])


def check_roster(selected, expected):
    require(selected == expected, "Unexpected selection")
    arms = defaultdict(Counter)
    counts = Counter()
    for arm, batch, _ in selected.values():
        arms[batch][arm] += 1
        counts[arm] += 1
    require(counts["EGF"] >= 2 and counts["unstimulated"] >= 2 and
            all(set(group) == {"EGF", "unstimulated"} for group in arms.values()), "Missing arm or batch")
    return dict(arms)


def probe_map(platform, lines, ref):
    """Each Entrez key must own exactly one coding locus. Symbol agreement can only veto."""
    prefixes = {"GPL10558": r"ILMN_[0-9]+", "GPL570": r"[0-9]+_(?:[afgirs]_)?at"}
    allowed = re.compile(prefixes[platform])
    stream = (line.rstrip("\r\n") for line in lines)
    header = []
    for line in stream:
        if line == "!platform_table_begin":
            break
        header.append(line)
    require([s for s in header if s.startswith("!Annotation_platform = ")] == [f"!Annotation_platform = {platform}"]
            and [s for s in header if s.startswith("!Annotation_platform_organism = ")] ==
            ["!Annotation_platform_organism = Homo sapiens"], "Platform identity")
    fields = next(stream, "").split("\t")
    require(len(set(fields)) == len(fields) and {"ID", "Gene symbol", "Gene ID"} <= set(fields),
            "Platform fields")
    columns = [fields.index(name) for name in ("ID", "Gene symbol", "Gene ID")]
    seen, probes, reasons = set(), {}, Counter()
    for line in stream:
        if line == "!platform_table_end":
            require(seen and not any(stream), "Empty or trailing table")
            return probes, reasons
        row = line.split("\t")
        require(len(row) == len(fields), "Ragged platform row")
        key, name, number = (row[i] for i in columns)
        require(key and key not in seen, "Empty or repeated probe")
        seen.add(key)
        if not allowed.fullmatch(key):
            reasons["cross_hybridizing" if key.endswith("_x_at") else "control_or_unknown"] += 1
        elif not roster.ENTREZ.fullmatch(number) or number not in ref.entrez:
            reasons["no_unique_coding_id"] += 1
        elif not (name == ref.genes[ref.entrez[number]] or
                  (name not in roster.serum.MISSING and ref.names.get(name) == {ref.genes[ref.entrez[number]]})):
            reasons["symbol_missing_or_conflict"] += 1
        else:
            probes[key] = ref.entrez[number]
            reasons["retained"] += 1
    raise ValueError("Incomplete annotation")


def coverage(axis, ref):
    labels = sorted({str(ref.chromosome[i]) for i in axis} & roster.CHROMOSOMES)
    return {"genes": len(axis), "chromosomes": labels,
            "pass": len(axis) >= roster.MIN_GENES and len(labels) >= roster.MIN_CHROMOSOMES}


def check_sample(gsm, fields, series, platform):
    for key, value in (("series_id", series), ("platform_id", platform), ("organism_ch1", "Homo sapiens"),
                       ("channel_count", "1"), ("molecule_ch1", "total RNA")):
        require(one(fields, key) == value, key)
    require(one(fields, "status").startswith("Public on "), "Non-public sample")
    url = one(fields, "supplementary_file")
    name = url.rsplit("/", 1)[-1]
    require(url == f"ftp://ftp.ncbi.nlm.nih.gov/geo/samples/{gsm[:-3]}nnn/{gsm}/suppl/{name}"
            and name.startswith(gsm) and name.endswith(".gz"), "Unexpected raw file label")
    return name


def independence(a, b):
    for field in ("project", "institute"):
        require(a[field] != b[field], f"Shared {field}")
    for field in ("contributors", "ids", "files"):
        require(not set(a[field]).intersection(b[field]), f"Overlap in {field}")


def inspect_site(folder, site, prior, ref):
    series, platform, expected_count = SITES[site]
    meta = records((folder / f"{series}.self.txt").read_text(), "Series")[series]
    samples = records((folder / f"{series}.gsm.txt").read_text(), "Sample")
    listing = (folder / f"{series}.index.html").read_text()
    matrix = f"{series}_series_matrix.txt.gz"
    require(listing.count(f'href="{matrix}"') == 1, "Missing matrix listing")
    require(one(meta, "status").startswith("Public on ") and one(meta, "type") == "Expression profiling by array"
            and one(meta, "platform_organism") == "Homo sapiens" and one(meta, "platform_id") == platform
            and sorted(meta["sample_id"]) == sorted(samples) and len(samples) == expected_count,
            "Series provenance or count")
    ids, files, selected, arrays = [], [], {}, []
    for gsm, fields in sorted(samples.items()):
        name = check_sample(gsm, fields, series, platform)
        ids.append(gsm)
        files.append(name)
        if selection := classify(site, fields):
            selected[gsm] = selection
            arm, date, label = selection
            arrays.append(dict(gsm=gsm, title=one(fields, "title"), arm=arm, batch=date, label=label,
                               raw_file=name, rows_declared=int(one(fields, "data_row_count"))))
    require(len(set(files)) == len(files), "Repeated file")
    expected = {r["sample"]: (r["arm"], r["batch"], r["label"]) for r in prior if r["study"] == series}
    batches = check_roster(selected, expected)
    with gzip.open(folder / f"{platform}.annot.gz", "rt") as stream:
        probes, counts = probe_map(platform, stream, ref)
    contributions = Counter(probes.values())
    info = dict(series=series, platform=platform, project=one(meta, "relation").split("/")[-1],
                institute=one(meta, "contact_institute"), contributors=meta["contributor"], matrix=matrix,
                ids=ids, files=files, batches=batches, included=arrays, excluded=sorted(set(ids) - set(selected)),
                annotation_counts=counts, total_platform_ids=sum(counts.values()),
                genes_with_multiple_probes=sum(n > 1 for n in contributions.values()),
                **coverage(set(contributions), ref))
    return info, probes


def main():
    folder, out = ROOT / "metadata", ROOT / "issued"
    manifest = ROOT / "registration/metadata.sha256"
    require(digest(manifest) == MANIFEST and digest(Path("docs/repeat_systems_egf_eligibility_plan.md")) == PLAN,
            "Changed inputs")
    for line in manifest.read_text().splitlines():
        pin, name = line.split()
        require(digest(folder / name) == pin, name)
    with (folder / "roster.csv").open() as stream:
        prior = list(csv.DictReader(stream))
    ref = roster.reference()
    sites, mappings = {}, {}
    for site in SITES:
        sites[site], mappings[site] = inspect_site(folder, site, prior, ref)
    independence(sites["Cleveland"], sites["Maryland"])
    related = records((folder / "GSE71069.self.txt").read_text(), "Series")["GSE71069"]
    require(related["contributor"] == sites["Cleveland"]["contributors"]
            and one(related, "contact_institute") == sites["Cleveland"]["institute"], "Related Cleveland program")
    citation = json.loads((folder / "method_context.json").read_text())
    require(citation["hitCount"] == 1 and citation["resultList"]["result"][0]["pmcid"] == "PMC3460736",
            "Method index")
    common = set(mappings["Cleveland"].values()) & set(mappings["Maryland"].values())
    standard = common & {i for probe, i in mappings["Maryland"].items() if AFFY_STANDARD.fullmatch(probe)}
    for site, probes in mappings.items():
        sites[site]["common_probes"] = sum(i in common for i in probes.values())
        with (out / f"{site}.tsv").open("x") as stream:
            print("probe", "atlas_index", "common", "standard", sep="\t", file=stream)
            for probe, i in sorted(probes.items()):
                print(probe, i, int(i in common), int(site == "Cleveland" or bool(AFFY_STANDARD.fullmatch(probe))),
                      sep="\t", file=stream)
    with (out / "common.tsv").open("x") as stream:
        print("atlas_index", "gene", "chromosome", "also_standard", sep="\t", file=stream)
        for i in sorted(common):
            print(i, ref.genes[i], ref.chromosome[i], int(i in standard), sep="\t", file=stream)
    summary = dict(study=846, plan=PLAN, code=digest(Path(__file__)), metadata=MANIFEST,
                   acquisition_authorized=False, assay_identity_checked=False, sites=sites,
                   axis=coverage(common, ref), standard=coverage(standard, ref),
                   pins={p.name: digest(p) for p in sorted(out.glob("*.tsv"))},
                   references={p.name: pin for p, pin in roster.serum.PINS.items()})
    with (out / "issued.json").open("x") as stream:
        print(json.dumps(summary, indent=2, ensure_ascii=False), file=stream)
    print("Annotation-only primary and standard", len(common), len(standard),
          "named chromosomes", len(summary["axis"]["chromosomes"]), len(summary["standard"]["chromosomes"]))


if __name__ == "__main__":
    main()
